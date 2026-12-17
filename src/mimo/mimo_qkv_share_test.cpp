#include "mimo_qkv_share.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::mimo;

namespace {

int32_t dp4a(int32_t a, int32_t b, int32_t c) {
    const uint8_t* pa = reinterpret_cast<const uint8_t*>(&a);
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&b);
    for (int i = 0; i < 4; ++i) {
        const int32_t xa = int32_t(int8_t(pa[i])), xb = int32_t(int8_t(pb[i]));
        c += xa * xb;
    }
    return c;
}

struct Q80 { float d; int8_t qs[32]; };
struct Q81 { float d; int8_t qs[32]; };

int32_t lane_int(const int8_t* qs, int k) {
    int32_t v;
    std::memcpy(&v, qs + 4 * k, 4);
    return v;
}

void multi_emulate(const std::vector<Q80>& w, const std::vector<Q81>& x, int n_in, int n_out,
                   int ncols, int rows_per_block, std::vector<float>& y) {
    const int blocks_per_row = n_in / 32, x_stride = n_in / 32;
    const int NW = 4, WARP = 32, T = 4, BPI = 32;
    y.assign(size_t(ncols) * n_out, 0.0f);
    for (int bx = 0; bx < (n_out + rows_per_block - 1) / rows_per_block; ++bx) {
        const int row0 = rows_per_block * bx;
        for (int j0 = 0; j0 < ncols; ++j0) {
            static float tpart[128][2];
            for (int tid = 0; tid < NW * WARP; ++tid) {
                float t[2] = {0.0f, 0.0f};
                const int kqs = 2 * (tid % 4);
                for (int kbx = tid / T; kbx < blocks_per_row; kbx += BPI) {
                    for (int i = 0; i < rows_per_block; ++i) {
                        if (row0 + i >= n_out) continue;
                        const Q80& wb = w[size_t(row0 + i) * blocks_per_row + kbx];
                        const Q81& xb = x[size_t(j0) * x_stride + kbx];
                        int32_t sumi = 0;
                        sumi = dp4a(lane_int(wb.qs, kqs), lane_int(xb.qs, kqs), sumi);
                        sumi = dp4a(lane_int(wb.qs, kqs + 1), lane_int(xb.qs, kqs + 1), sumi);
                        t[i] += (wb.d * xb.d) * float(sumi);
                    }
                }
                tpart[tid][0] = t[0];
                tpart[tid][1] = t[1];
            }
            for (int i = 0; i < rows_per_block; ++i) {
                if (row0 + i >= n_out) continue;
                float v[WARP];
                for (int lane = 0; lane < WARP; ++lane) {
                    v[lane] = tpart[lane][i];
                    for (int l = 1; l < NW; ++l) v[lane] += tpart[WARP * l + lane][i];
                }
                for (int off = WARP / 2; off > 0; off >>= 1) {
                    float nv[WARP];
                    for (int lane = 0; lane < WARP; ++lane) nv[lane] = v[lane] + v[lane ^ off];
                    std::memcpy(v, nv, sizeof(v));
                }
                y[size_t(j0) * n_out + row0 + i] = v[i];
            }
        }
    }
}

float rand_half_exact(std::mt19937& rng) {
    const int k = int(rng() % 1024);
    return 1.0f + float(k) / 2048.0f;
}

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++fails; }
}

}

int main() {
    for (int n_in : {1024, 2048}) {
        const int n_out = 40, ncols_max = 32;
        std::mt19937 rng(20261105u + unsigned(n_in));
        std::vector<Q80> w(size_t(n_out) * (n_in / 32));
        std::vector<Q81> x(size_t(ncols_max) * (n_in / 32));
        for (auto& b : w) { b.d = rand_half_exact(rng); for (auto& q : b.qs) q = int8_t(int(rng() % 255) - 127); }
        for (auto& b : x) { b.d = rand_half_exact(rng); for (auto& q : b.qs) q = int8_t(int(rng() % 255) - 127); }
        std::vector<float> yref;
        multi_emulate(w, x, n_in, n_out, ncols_max, 2, yref);
        for (int ncols : {2, 4, 8, 16, 32}) {
            std::vector<float> y;
            multi_emulate(w, x, n_in, n_out, ncols, 2, y);
            bool same = true;
            for (int j = 0; j < ncols && same; ++j)
                for (int r = 0; r < n_out; ++r)
                    if (std::memcmp(&y[size_t(j) * n_out + r], &yref[size_t(j) * n_out + r], 4) != 0) { same = false; break; }
            check(same, "column bits equal across NCOLS widths");
            std::printf("n_in=%4d ncols=%2d: %s\n", n_in, ncols, same ? "ok" : "DIFFER");
        }
        {
            std::vector<float> y1, y8;
            multi_emulate(w, x, n_in, n_out, 8, 1, y1);
            multi_emulate(w, x, n_in, n_out, 8, 2, y8);
            check(y1 == y8, "ROWS=1 equals ROWS=2 bitwise");
        }
    }

    for (int rows : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 511, 512, 1024, 2048})
        for (int wide : {0, 16, 32}) {
            const auto tiles = qkv_tile_plan(rows, wide);
            std::vector<int> seen(rows, 0);
            int prev = 0;
            for (const auto& t : tiles) {
                check(t.ncols >= 1, "tile ncols >= 1");
                check(!t.wide || t.ncols == wide, "wide tiles run at their exact width");
                check(t.wide || t.ncols <= 8, "non-wide tiles keep ncols <= 8");
                check(t.row0 == prev, "tiles are ordered and contiguous");
                prev = t.row0 + t.ncols;
                for (int j = 0; j < t.ncols; ++j) seen[size_t(t.row0 + j)]++;
            }
            check(prev == rows, "plan covers exactly all rows");
            for (int r : seen) check(r == 1, "each row covered exactly once");
        }

    check(qkv_bunch_eligible(4096, 1) == false, "ncols=1 (decode T=1) is not bunchable");
    for (int nc = 2; nc <= 8; ++nc) check(qkv_bunch_eligible(4096, nc), "bunch eligible at nc 2..8, n_in 4096");
    check(!qkv_bunch_eligible(4096, 9), "ncols=9 declined");
    check(!qkv_bunch_eligible(64, 4), "n_in/32 < BPI declined");
    check(!qkv_bunch_eligible(4096, 4, false), "upstream layout declined (falls back, bitwise)");
    check(!qkv_bunch_eligible(4096, 4, true, true), "gfx906 wave build declined");
    check(qkv_wide_eligible(4096, 16) && qkv_wide_eligible(4096, 32), "wide eligible at 16/32");
    check(!qkv_wide_eligible(4096, 8) && !qkv_wide_eligible(4096, 24), "wide only at exact 16/32");
    check(!qkv_wide_eligible(4096, 32, true), "wide declined under STRATA_TSUM=1");
    check(!qkv_wide_eligible(4096, 32, false, false), "wide declined under the upstream layout");
    check(!qkv_wide_eligible(4096, 32, false, true, true), "wide declined on gfx906 wave");
    check(q8_1_bytes(4096, 8) == 8 * 128 * 36, "q8_1 bytes: 36 per 32 elements per column");

    const auto tiles = qkv_tile_plan(512, 32);
    const QkvTile& first = tiles.front();
    check(first.wide && first.ncols == 32 && first.row0 == 0, "512 rows open with a 32-wide tile");
    for (int64_t n_out : {12288, 768, 1536}) {
        bool ok = true;
        for (int j = 0; j < first.ncols; ++j)
            for (int row = 0; row < 8; ++row)
                if (qkv_out_offset(first, j, row, n_out) != (int64_t(j)) * n_out + row) ok = false;
        check(ok, "output offsets hit the row-major [rows][n_out] buffers");
    }

    std::printf(fails == 0 ? "mimo_qkv_share_test: ALL OK\n" : "mimo_qkv_share_test: %d FAILURE(S)\n", fails);
    return fails == 0 ? 0 : 1;
}
