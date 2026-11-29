// src/kernels/dflash2_parity.cpp - the compressed-EXL3 DFlash2 drafter's arithmetic on the GPU against the
// same EXL3 CPU oracle (src/kernels/cpu/exl3.cpp), on the real checkpoint's actual shapes and rows.
//
// What is checked (and what is deliberately NOT): the 36 trellis linears through exl3_dense_gemv_multi at
// rows 1..8 against a float64 reference of the same decode (the oracle's exl3_decode_weight_hat + the two
// Hadamards and scales), the two raw-F16 projections through df2_f16_gemv against the widened weights, and
// the checkpoint-side dtype/flatten semantics the loader relies on (F16 codebook bits, the [half][tap][chan]
// conv base kernels, the BF16 norms).  This is implementation parity of THIS engine's kernels, not a quality
// claim about the quantization; the format evidence lives in tools/exl3 and the upstream probe.
//
//   dflash2_parity <drafter-dir>        (one GPU; exits 0 when every check passes)
#include "strata/artifact/safetensors.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/exl3.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::kernels::cpu::Exl3Codebook;

uint16_t f32_to_f16_bits(float x) {
    // round to nearest even, the GPU's conversion
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t absu = u & 0x7fffffffu;
    if (absu >= 0x7f800000u) return (uint16_t) (sign | 0x7c00u);
    int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e >= 0x1f) return (uint16_t) (sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = 14 - (uint32_t) e;
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return (uint16_t) (sign | h);
}

float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) u = sign;
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; --e; }
            m &= 0x3ff;
            u = sign | (e << 23) | (m << 13);
        }
    } else if (e == 0x1f) {
        u = sign | 0x7f800000u | (m << 13);
    } else {
        u = sign | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float bf16_bits_to_f32(uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }

int failures = 0;

void report(const char* what, double rel, double tol) {
    const bool ok = rel <= tol;
    if (!ok) ++failures;
    std::printf("%-52s rel rms %.3e (tol %.0e) %s\n", what, rel, tol, ok ? "ok" : "FAIL");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: dflash2_parity <drafter-dir>   (the r0b0tlab EXL3 DFlash2 directory)\n");
        return 2;
    }
    const std::string dir = argv[1];
    int dev = 0;
    if (cudaSetDevice(dev) != cudaSuccess) {
        std::fprintf(stderr, "dflash2_parity: no CUDA/HIP device\n");
        return 2;
    }
    strata::SafetensorsFile st(dir + "/model.safetensors");
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> gen(-1.0f, 1.0f);
    cudaStream_t cs = nullptr;
    cudaStreamCreate(&cs);

    // ---- 1. every EXL3 linear, GPU multirow GEMV vs the same decode in float64
    {
        const char* names[] = {"fc",
                               "layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.0.self_attn.v_proj",
                               "layers.0.self_attn.o_proj", "layers.0.mlp.gate_proj", "layers.0.mlp.up_proj",
                               "layers.0.mlp.down_proj"};
        const int rows_set[] = {1, 4, 8};
        for (const char* base : names) {
            for (int layer = 0; base[0] == 'f' ? layer < 1 : layer < 5; ++layer) {
                const std::string name = base[0] == 'f' ? std::string(base)
                                         : "layers." + std::to_string(layer) + "." + (base + std::string("layers.0.").size());
                const strata::StTensor* tr = st.find(name + ".trellis");
                const strata::StTensor* su = st.find(name + ".suh");
                const strata::StTensor* sv = st.find(name + ".svh");
                if (tr == nullptr || su == nullptr || sv == nullptr) { std::printf("missing %s\n", name.c_str()); ++failures; continue; }
                const int ki = (int) tr->shape[0], nj = (int) tr->shape[1], words = (int) tr->shape[2];
                const int k = ki * 16, n = nj * 16, bits = words / 16;
                // host copies (the trellis words as-is), device uploads
                std::vector<uint16_t> h_tr(tr->nelem());
                std::memcpy(h_tr.data(), st.data(*tr), tr->nbytes());
                uint16_t *d_tr = nullptr, *d_suh = nullptr, *d_svh = nullptr;
                float* d_x = nullptr;
                float* d_y = nullptr;
                cudaMalloc(&d_tr, tr->nbytes());
                cudaMalloc(&d_suh, su->nbytes());
                cudaMalloc(&d_svh, sv->nbytes());
                cudaMemcpy(d_tr, st.data(*tr), tr->nbytes(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_suh, st.data(*su), su->nbytes(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_svh, st.data(*sv), sv->nbytes(), cudaMemcpyHostToDevice);
                cudaMalloc(&d_x, (size_t) 8 * k * 4);
                cudaMalloc(&d_y, (size_t) 8 * n * 4);
                // decode W_hat once with the CPU oracle (fp16 values widened to double)
                std::vector<uint16_t> what((size_t) k * n);
                strata::kernels::cpu::exl3_decode_weight_hat(h_tr.data(), ki, nj, bits, Exl3Codebook::Mul1, what.data());
                std::vector<double> w_hat((size_t) k * n);
                for (size_t i = 0; i < w_hat.size(); ++i) w_hat[i] = (double) f16_bits_to_f32(what[i]);
                for (int rows : rows_set) {
                    // random fp16-image activations (the reference is exact on them; the kernel's f32 input
                    // path carries the same values)
                    std::vector<float> x((size_t) rows * k), y((size_t) rows * n), ref((size_t) rows * n);
                    for (int r = 0; r < rows; ++r)
                        for (int i = 0; i < k; ++i) x[(size_t) r * k + i] = f16_bits_to_f32(f32_to_f16_bits(gen(rng)));
                    cudaMemcpy(d_x, x.data(), (size_t) rows * k * 4, cudaMemcpyHostToDevice);
                    strata::kernels::exl3_dense_gemv_multi(2, d_x, k, d_tr, d_suh, d_svh, ki, nj, bits, 2, rows, d_y, n, cs, 0);
                    if (cudaStreamSynchronize(cs) != cudaSuccess) { std::printf("%s: kernel failed: %s\n", name.c_str(), cudaGetErrorString(cudaGetLastError())); ++failures; break; }
                    cudaMemcpy(y.data(), d_y, (size_t) rows * n * 4, cudaMemcpyDeviceToHost);
                    // reference: y = ((x . suh) H) . W_hat . (H . svh), per 128-block, double
                    std::vector<double> suh(k), svh(n);
                    for (int i = 0; i < k; ++i) suh[i] = (double) f16_bits_to_f32(((const uint16_t*) st.data(*su))[i]);
                    for (int j = 0; j < n; ++j) svh[j] = (double) f16_bits_to_f32(((const uint16_t*) st.data(*sv))[j]);
                    // reference: y = ((x . suh) H) . W_hat . (H . svh), per 128-block, double
                    std::vector<double> xr((size_t) rows * k);
                    for (int r = 0; r < rows; ++r)
                        for (int b = 0; b < k / 128; ++b)
                            for (int i = 0; i < 128; ++i) {
                                double acc = 0;
                                for (int j = 0; j < 128; ++j) acc += ((__builtin_popcount((unsigned) (i & j)) & 1) ? -1.0 : 1.0) / std::sqrt(128.0) *
                                                                             (double) x[(size_t) r * k + b * 128 + j] * suh[b * 128 + j];
                                xr[(size_t) r * k + b * 128 + i] = acc;
                            }
                    for (int r = 0; r < rows; ++r)
                        for (int j = 0; j < n; ++j) {
                            double acc = 0;
                            for (int i = 0; i < k; ++i) acc += xr[(size_t) r * k + i] * w_hat[(size_t) i * n + j];
                            ref[(size_t) r * n + j] = (float) acc;   // H_col comes first, svh after (below)
                        }
                    // the output Hadamard H per 128-block of j, then the svh scale
                    for (int r = 0; r < rows; ++r)
                        for (int b = 0; b < n / 128; ++b) {
                            double in[128];
                            for (int j = 0; j < 128; ++j) in[j] = ref[(size_t) r * n + b * 128 + j];
                            for (int j = 0; j < 128; ++j) {
                                double acc = 0;
                                for (int t = 0; t < 128; ++t) acc += ((__builtin_popcount((unsigned) (t & j)) & 1) ? -1.0 : 1.0) / std::sqrt(128.0) * in[t];
                                ref[(size_t) r * n + b * 128 + j] = (float) (acc * svh[b * 128 + j]);
                            }
                        }
                    double num = 0, den = 0;
                    for (size_t i = 0; i < y.size(); ++i) {
                        const double d = (double) y[i] - ref[i];
                        num += d * d;
                        den += (double) ref[i] * ref[i];
                    }
                    char label[128];
                    std::snprintf(label, sizeof label, "exl3 gemv %s rows %d", name.c_str(), rows);
                    report(label, std::sqrt(num / (den + 1e-30)), 2e-3);
                }
                cudaFree(d_tr); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_x); cudaFree(d_y);
            }
        }
    }

    // ---- 2. the raw F16 projections: df2_f16_gemv vs the widened weights, rows 1 and 8
    for (const char* name : {"layers.0.attention_conv.kernel_projection.weight", "layers.3.mlp_conv.kernel_projection.weight",
                             "candidate_selector.hidden_projection.weight"}) {
        const strata::StTensor* t = st.find(name);
        if (t == nullptr) { std::printf("missing %s\n", name); ++failures; continue; }
        const int64_t rows_w = t->shape[0], cols = t->shape[1];
        uint16_t* d_w = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        cudaMalloc(&d_w, t->nbytes());
        cudaMalloc(&d_x, (size_t) 8 * cols * 4);
        cudaMalloc(&d_y, (size_t) 8 * rows_w * 4);
        cudaMemcpy(d_w, st.data(*t), t->nbytes(), cudaMemcpyHostToDevice);
        const uint16_t* w = (const uint16_t*) st.data(*t);
        for (int rows : {1, 8}) {
            std::vector<float> x((size_t) rows * cols), y((size_t) rows * rows_w);
            for (auto& v : x) v = gen(rng);
            cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            strata::kernels::df2_f16_gemv(d_x, cols, d_w, d_y, rows_w, cols, (int) rows_w, rows, cs);
            cudaStreamSynchronize(cs);
            cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost);
            double num = 0, den = 0;
            for (int r = 0; r < rows; ++r)
                for (int64_t o = 0; o < rows_w; ++o) {
                    double acc = 0;
                    for (int64_t i = 0; i < cols; ++i) acc += (double) f16_bits_to_f32(w[(size_t) o * cols + i]) * x[(size_t) r * cols + i];
                    const double d = (double) y[(size_t) r * rows_w + o] - acc;
                    num += d * d;
                    den += acc * acc;
                }
            char label[128];
            std::snprintf(label, sizeof label, "f16 gemv %s rows %d", name, rows);
            report(label, std::sqrt(num / (den + 1e-30)), 2e-6);
        }
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
    }

    // ---- 3. the selector pipeline on synthetic data: top-k (rows 1/3/7, value-descending, ties to the
    // lower index, the scratch's two planes and NOTHING beyond them written) and the F16-codebook walk
    // against CPU-computed bilinear scores (an F16/BF16 mixup changes the winner - the test is built
    // so it cannot pass vacuously)
    auto gpu_ok = [&](const char* what) -> bool {   // every kernel result below is gated on a clean sync
        const cudaError_t e = cudaStreamSynchronize(cs);
        if (e != cudaSuccess) {
            std::printf("%-52s CUDA %s at %s\n", "FAIL", cudaGetErrorString(e), what);
            ++failures;
            return false;
        }
        return true;
    };
    {
        const int rows_set[] = {1, 3, 7};
        for (int rows : rows_set) {
            // logits with a known global order per row (values stride the vocabulary so every chunk partial meets)
            const int n = 4096 * strata::kernels::kDf2TopBlocks;
            std::vector<float> logits((size_t) rows * n, -1e30f);
            std::vector<int32_t> want_tok((size_t) rows * strata::kernels::kDf2TopK);
            std::vector<float> want_val((size_t) rows * strata::kernels::kDf2TopK);
            for (int r = 0; r < rows; ++r)
                for (int k = 0; k < strata::kernels::kDf2TopK; ++k) {
                    // the k-th largest of row r: spread over chunk boundaries on purpose
                    const int idx = (r * 131 + k * 6151) % n;
                    logits[(size_t) r * n + idx] = 100.0f - (float) k - (float) r * 0.01f;
                    want_tok[(size_t) r * strata::kernels::kDf2TopK + k] = idx;
                    want_val[(size_t) r * strata::kernels::kDf2TopK + k] = 100.0f - (float) k - (float) r * 0.01f;
                }
            float *d_logits = nullptr, *d_val = nullptr;
            int32_t* d_tok = nullptr;
            uint32_t* d_scratch = nullptr;
            // the EXACT two planes this row count needs (values, indices) plus the canary: nothing else
            const size_t plane_words = (size_t) rows * strata::kernels::kDf2TopBlocks * strata::kernels::kDf2TopK;
            const size_t scratch_words = plane_words * 2;
            const size_t canary_words = 64;
            cudaMalloc(&d_logits, logits.size() * 4);
            cudaMalloc(&d_val, (size_t) rows * strata::kernels::kDf2TopK * 4);
            cudaMalloc(&d_tok, (size_t) rows * strata::kernels::kDf2TopK * 4);
            cudaMalloc(&d_scratch, scratch_words * 4 + canary_words * 4);
            std::vector<uint32_t> canary(canary_words, 0xdeadbeefu);
            cudaMemcpy((uint8_t*) d_scratch + scratch_words * 4, canary.data(), canary.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_logits, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
            strata::kernels::df2_topk(d_logits, n, nullptr, rows, d_scratch, d_val, d_tok, cs);
            if (!gpu_ok("df2_topk")) { cudaFree(d_logits); cudaFree(d_val); cudaFree(d_tok); cudaFree(d_scratch); continue; }
            std::vector<float> got_val((size_t) rows * strata::kernels::kDf2TopK);
            std::vector<int32_t> got_tok(got_val.size());
            std::vector<uint32_t> got_canary(canary_words);
            bool copies = cudaMemcpy(got_val.data(), d_val, got_val.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(got_tok.data(), d_tok, got_tok.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(got_canary.data(), (uint8_t*) d_scratch + scratch_words * 4, canary.size() * 4,
                                     cudaMemcpyDeviceToHost) == cudaSuccess;
            bool ok = copies && got_canary == canary;
            for (size_t i = 0; i < got_tok.size() && ok; ++i) ok = got_tok[i] == want_tok[i] && got_val[i] == want_val[i];
            char label[64];
            std::snprintf(label, sizeof label, "df2_topk rows %d (exact-size scratch canary)", rows);
            report(label, ok ? 0.0 : 1.0, 0.0);
            cudaFree(d_logits); cudaFree(d_val); cudaFree(d_tok); cudaFree(d_scratch);
        }
        // ---- the walk, against CPU math: rank 256, F16 codebooks whose values are NOT representable
        // in bf16's bit pattern (1/3-style fractions), 3 chained rows where the row's winner depends on
        // the PREVIOUS row's pick, and the probability is the softmax over the 16 scores.  Decoding the
        // same bits as bf16 shifts every value by ~2^-40, which flips the winners - so a kernel that
        // reads the wrong 16-bit float fails here.
        {
            constexpr int kK = strata::kernels::kDf2TopK;
            const int rank = kK * kK;   // 256
            const int rows = 3;
            const int n_tok = 40;
            std::mt19937 crng(991);
            std::uniform_real_distribution<float> cgen(-1.0f, 1.0f);
            std::vector<uint16_t> pred((size_t) n_tok * rank), succ((size_t) n_tok * rank);
            std::vector<float> pred_f((size_t) n_tok * rank), succ_f((size_t) n_tok * rank);
            for (size_t i = 0; i < pred.size(); ++i) {
                pred_f[i] = cgen(crng) * 0.5f;
                pred[i] = f32_to_f16_bits(pred_f[i]);   // the correct round-to-nearest f16 (NOT the bf16 top bits)
                pred_f[i] = f16_bits_to_f32(pred[i]);   // the CPU reference uses exactly the stored value
            }
            for (size_t i = 0; i < succ.size(); ++i) {
                succ_f[i] = cgen(crng) * 0.5f;
                succ[i] = f32_to_f16_bits(succ_f[i]);
                succ_f[i] = f16_bits_to_f32(succ[i]);
            }
            // hp rows and the 16 candidates per row; unaries small so the DOT decides the winner
            std::vector<float> hp((size_t) rows * rank), unary((size_t) rows * kK);
            std::vector<int32_t> tok((size_t) rows * kK);
            for (int r = 0; r < rows; ++r) {
                for (int i = 0; i < rank; ++i) hp[(size_t) r * rank + i] = cgen(crng);
                for (int j = 0; j < kK; ++j) {
                    tok[(size_t) r * kK + j] = (r * kK + j) % n_tok;
                    unary[(size_t) r * kK + j] = 0.05f * (float) ((r + j) % 3) - 0.05f;
                }
            }
            const int32_t anchor = 7;
            // the CPU walk: score[j] = unary[j] + dot(succ[tok_j], pred[prev] * hp), argmax, prob = 1/sum(exp(s - max))
            auto cpu_walk = [&](bool as_bf16, int32_t* out_tok, float* out_prob) {
                int32_t prev = anchor;
                auto val16 = [&](uint16_t h) { return as_bf16 ? bf16_bits_to_f32(h) : f16_bits_to_f32(h); };
                for (int r = 0; r < rows; ++r) {
                    double sc[kK];
                    for (int j = 0; j < kK; ++j) {
                        const uint16_t* srow = succ.data() + (size_t) tok[(size_t) r * kK + j] * rank;
                        const uint16_t* prow = pred.data() + (size_t) prev * rank;
                        double acc = 0;
                        for (int i = 0; i < rank; ++i) acc += (double) val16(srow[i]) * ((double) val16(prow[i]) * (double) hp[(size_t) r * rank + i]);
                        sc[j] = (double) unary[(size_t) r * kK + j] + acc;
                    }
                    int bj = 0;
                    for (int j = 1; j < kK; ++j) if (sc[j] > sc[bj]) bj = j;
                    if (out_prob != nullptr) {   // the bf16 sanity pass passes null: only the winners are needed
                        double z = 0;
                        for (int j = 0; j < kK; ++j) z += std::exp(sc[j] - sc[bj]);
                        out_prob[r] = (float) (1.0 / z);
                    }
                    out_tok[r] = tok[(size_t) r * kK + bj];
                    prev = out_tok[r];
                }
            };
            std::vector<int32_t> want_tok(rows), bf_tok(rows);
            std::vector<float> want_prob(rows);
            cpu_walk(false, want_tok.data(), want_prob.data());
            cpu_walk(true, bf_tok.data(), nullptr);
            bool discriminating = want_tok != bf_tok;   // the bf16 reading picks different winners
            float *d_hp = nullptr, *d_unary = nullptr, *d_prob = nullptr;
            int32_t *d_tok = nullptr, *d_out = nullptr, *d_anchor = nullptr;
            uint16_t *d_pred = nullptr, *d_succ = nullptr;
            cudaMalloc(&d_hp, hp.size() * 4); cudaMalloc(&d_unary, unary.size() * 4);
            cudaMalloc(&d_tok, tok.size() * 4); cudaMalloc(&d_out, (size_t) rows * 4);
            cudaMalloc(&d_anchor, 4); cudaMalloc(&d_prob, (size_t) rows * 4);
            cudaMalloc(&d_pred, pred.size() * 2); cudaMalloc(&d_succ, succ.size() * 2);
            cudaMemcpy(d_hp, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_unary, unary.data(), unary.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_anchor, &anchor, 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_pred, pred.data(), pred.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_succ, succ.data(), succ.size() * 2, cudaMemcpyHostToDevice);
            strata::kernels::df2_select(d_hp, d_unary, d_tok, d_pred, d_succ, rank, rows, d_anchor, d_out, d_prob, cs);
            std::vector<int32_t> got(rows);
            std::vector<float> got_prob(rows);
            if (gpu_ok("df2_select") &&
                cudaMemcpy(got.data(), d_out, (size_t) rows * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(got_prob.data(), d_prob, (size_t) rows * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
                report("df2_select discriminating (bf16 reading flips the winner)", discriminating ? 0.0 : 1.0, 0.0);
                bool tok_ok = got == want_tok;
                report("df2_select walk picks the CPU argmax chain", tok_ok ? 0.0 : 1.0, 0.0);
                double num = 0, den = 0;
                for (int r = 0; r < rows; ++r) {
                    if (!std::isfinite((double) got_prob[(size_t) r])) { num = den = 0; num = 1; den = 0; break; }
                    const double d = (double) got_prob[(size_t) r] - (double) want_prob[(size_t) r];
                    num += d * d;
                    den += (double) want_prob[(size_t) r] * want_prob[(size_t) r];
                }
                report("df2_select softmax probabilities vs CPU", std::sqrt(num / (den + 1e-30)), 2e-3);
            }
            cudaFree(d_hp); cudaFree(d_unary); cudaFree(d_tok); cudaFree(d_out); cudaFree(d_anchor);
            cudaFree(d_prob); cudaFree(d_pred); cudaFree(d_succ);
        }
    }

    // ---- 4. checkpoint-side semantics the loader relies on
    {
        // the selector codebooks are F16 (df2_select reads __half rows), full vocabulary
        for (const char* name : {"candidate_selector.predecessor_codebook.weight", "candidate_selector.successor_codebook.weight"}) {
            const strata::StTensor* t = st.find(name);
            const bool ok = t != nullptr && t->dtype == "F16" && t->shape.size() == 2 && t->shape[1] == 256 &&
                            t->shape[0] >= 240000;
            std::printf("%-52s %s F16 [%lld, 256]\n", name, ok ? "ok" : "FAIL", t ? (long long) t->shape[0] : -1);
            if (!ok) ++failures;
        }
        // the conv base kernels: [2][2][2560] = (prepare|finish) x tap x channel, F16
        for (const char* name : {"layers.0.attention_conv.base_kernel", "layers.4.mlp_conv.base_kernel"}) {
            const strata::StTensor* t = st.find(name);
            const bool ok = t != nullptr && t->dtype == "F16" && t->shape.size() == 3 && t->shape[0] == 2 &&
                            t->shape[1] == 2 && t->shape[2] == 2560;
            std::printf("%-52s %s F16 [2][2][2560]\n", name, ok ? "ok" : "FAIL");
            if (!ok) ++failures;
        }
        // the norms are BF16 (the loader widens them exactly once)
        for (const char* name : {"hidden_norm.weight", "norm.weight", "layers.2.input_layernorm.weight"}) {
            const strata::StTensor* t = st.find(name);
            const bool ok = t != nullptr && t->dtype == "BF16" && t->shape.size() == 1 && t->shape[0] == 2560;
            std::printf("%-52s %s BF16 [2560]\n", name, ok ? "ok" : "FAIL");
            if (!ok) ++failures;
        }
        // q/k norms are BF16 [128]
        for (const char* name : {"layers.0.self_attn.q_norm.weight", "layers.0.self_attn.k_norm.weight"}) {
            const strata::StTensor* t = st.find(name);
            const bool ok = t != nullptr && t->dtype == "BF16" && t->shape.size() == 1 && t->shape[0] == 128;
            std::printf("%-52s %s BF16 [128]\n", name, ok ? "ok" : "FAIL");
            if (!ok) ++failures;
        }
        // every linear carries the mul1 marker (cb = 2 in the kernel calls)
        {
            int with_marker = 0, total = 0;
            for (const auto& [name, t] : st.tensors())
                if (name.size() > 8 && name.compare(name.size() - 8, 8, ".trellis") == 0) {
                    ++total;
                    if (st.find(name.substr(0, name.size() - 8) + ".mul1") != nullptr) ++with_marker;
                }
            std::printf("%-52s %d of %d trellises%s\n", "mul1 markers", with_marker, total,
                        with_marker == total ? " ok" : " FAIL");
            if (with_marker != total) ++failures;
        }
        // the widened-norm spot check: hidden_norm's first values, widened, are the bf16 bits shifted
        {
            const strata::StTensor* t = st.find("hidden_norm.weight");
            const uint16_t* b = (const uint16_t*) st.data(*t);
            bool ok = true;
            for (int i = 0; i < 8; ++i) {
                const float v = bf16_bits_to_f32(b[i]);
                if (!std::isfinite(v) || v == 0.0f) ok = false;
            }
            std::printf("%-52s %s\n", "hidden_norm widened values finite", ok ? "ok" : "FAIL");
            if (!ok) ++failures;
        }
    }

    cudaStreamDestroy(cs);
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
