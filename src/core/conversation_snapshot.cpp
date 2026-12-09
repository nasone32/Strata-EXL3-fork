#include "strata/core/conversation_snapshot.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_manifold.hpp"
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include <cuda_runtime.h>

#include <array>
#include <cstring>
#include <limits>
#include <memory>

namespace strata::core {
namespace {
struct Layout {
    int format;
    int64_t cells, pooled_rows, page_size;
    size_t data, scales, pooled, value_data, value_scales;
    size_t mean;   // ManifoldKV block-DC: K plane then V plane, FP16 (0 without DC)
};

bool valid_extent(const QsaState& st, int64_t upto, std::string& error) {
    const int64_t page = strata::kernels::qsa_real_shapes().page_size;
    if (upto < 0 || upto > st.max_cells || upto > std::numeric_limits<int64_t>::max() - (page - 1)) {
        error = "conversation snapshot: invalid K/V extent";
        return false;
    }
    return true;
}

bool layout(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error) {
    if (!valid_extent(st, upto, error)) return false;
    if (st.kv_hybrid && (st.kv_mode == 2 || st.kv_q4 || st.kv_int8)) {   // a streamed one reads its host copy
        error = "conversation snapshot: hybrid K8V4 cannot be a ring and needs distinct format flags";
        return false;
    }
    const auto s = strata::kernels::qsa_real_shapes();
    const bool is_mf = st.kv_manifold_bits != 0;
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim > INT32_MAX || g.idx_key_dim <= 0 ||
        (is_mf && g.head_dim % strata::kernels::kManifoldDim) ||
        (st.kv_q4 && g.head_dim % 32) || (int8_keys && !st.kv_q4 && !is_mf && g.head_dim % 64)) {
        error = "conversation snapshot: invalid K/V geometry";
        return false;
    }
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const size_t per = is_mf ? (size_t) strata::kernels::kv_manifold_bytes_per_head((int) g.head_dim, st.kv_manifold_bits)
                             : st.kv_q4 ? (size_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                                        : (size_t) g.head_dim * (int8_keys ? 1 : 2);
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    const int64_t pooled = index && upto > 0 ? upto / s.idx_block + 1 : 0;
    // Format 3 identifies snapshot K8V4 only; never pass it to the block movers.  Rotated INT8 K/V (#293,
    // STRATA_KV_ROT=1) is another format too (+16): its bytes mean nothing to a state that does not rotate, so a
    // snapshot or prompt checkpoint taken with the rotation never restores into one without it, nor the reverse.
    // (Q4_0 is always rotated: nothing to tell apart; without the rotation the format is the one it always was.)
    const int rotated = st.kv_rot && !st.kv_q4 && !is_mf && !st.kv_hybrid ? 16 : 0;
    l = {(st.kv_hybrid ? 3 : qsa_kv_format(st)) + rotated, cells, pooled, s.page_size, 0, 0, 0, 0, 0, 0};
    using conversation_detail::product;
    if (!product(l.data, {(uint64_t) cells, (uint64_t) g.n_head_kv, per}) ||
        !product(l.scales, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                           int8_keys && !st.kv_q4 ? (uint64_t) (g.head_dim / 64) * 2 : 0}) ||
        !product(l.pooled, {(uint64_t) pooled, (uint64_t) g.idx_key_dim, sizeof(float)})) {
        error = "conversation snapshot: K/V byte count overflow";
        return false;
    }
    l.value_data = l.data;
    l.value_scales = l.scales;
    if (st.kv_hybrid) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   (uint64_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)})) {
            error = "conversation snapshot: hybrid V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    }
    // ManifoldKV block-DC: the mean of every block the image covers, K plane then V plane.  It is per sequence,
    // beside the paged K/V pools (never streamed with them), so it is part of the image like the indexer pool.
    l.mean = 0;
    if (is_mf && st.mf_mean_k != nullptr) {
        const int64_t blocks = (upto + strata::kernels::kManifoldBlock - 1) / strata::kernels::kManifoldBlock;
        if (!product(l.mean, {(uint64_t) blocks, (uint64_t) g.n_head_kv, (uint64_t) g.head_dim, 2u,
                              sizeof(uint16_t)})) {
            error = "conversation snapshot: block-DC mean byte count overflow";
            return false;
        }
    }
    return true;
}

std::array<void*, 5> pools(const QsaState& st, bool resident = false) {
    const bool host = st.kv_mode != 0 && !resident;
    if (st.kv_hybrid)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q4 : st.v_q4, host ? st.host.k_scale : st.k_scale,
                nullptr, st.idx_pooled};
    if (st.kv_q4 || st.kv_manifold_bits != 0)
        return {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4, nullptr, nullptr, st.idx_pooled};
    if (st.kv_int8)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q,
                host ? st.host.k_scale : st.k_scale, host ? st.host.v_scale : st.v_scale, st.idx_pooled};
    return {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool, nullptr, nullptr, st.idx_pooled};
}

bool valid(const QsaState& st, const Layout& l, int64_t upto, std::string& error) {
    if (upto < 0 || upto > st.max_cells || st.n_pages < 0 || l.cells / l.page_size > st.n_pages ||
        st.kv_mode < 0 || st.kv_mode > 2 || st.n_slots <= 0 ||
        (st.kv_mode == 0 && st.n_slots < st.n_pages) ||
        l.pooled_rows > st.idx_pooled_rows || (st.kv_mode != 0 && !st.host.present())) {
        error = "conversation snapshot: invalid K/V extent or missing authoritative host pool";
        return false;
    }
    if (st.kv_mode == 1) {
        const auto& m = st.map;
        if (m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !m.page_table || !m.slot_block ||
            !m.slot_stamp || !m.slot_ref || !m.ctl || !m.miss_block || !m.miss_slot) {
            error = "conversation snapshot: invalid streaming map";
            return false;
        }
    }
    if (st.kv_mode == 2 && (!st.page_table ||
        ((st.kv_q4 || st.kv_manifold_bits != 0) ? !st.k_q4 || !st.v_q4 : st.kv_int8 ? !st.k_q || !st.v_q || !st.k_scale || !st.v_scale
                                                    : !st.k_pool || !st.v_pool))) {
        error = "conversation snapshot: invalid draft ring";
        return false;
    }
    if (l.mean && (!st.mf_mean_k || !st.mf_mean_v)) {
        error = "conversation snapshot: missing block-DC mean buffer";
        return false;
    }
    return true;
}

bool transfer(void* dst, const void* src, size_t n, std::string& error) {
    if (!n) return true;
    if (!src || !dst) { error = "conversation snapshot: missing state buffer"; return false; }
    // Default handles both device allocations and device-mapped host pool aliases.
    const cudaError_t e = conversation_detail::copy_nonblocking(dst, src, n);
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
    return false;
}

// The two planes of a mean part live in separate device buffers (K then V in the image): copy each half on its own.
bool restore_mean(const ConversationKv& image, const QsaState& st, std::string& error) {
    const size_t bytes = image.mean.size();
    if (bytes == 0) return true;
    if (st.mf_mean_k == nullptr || st.mf_mean_v == nullptr) {
        error = "conversation snapshot: missing block-DC mean buffer";
        return false;
    }
    const size_t half = bytes / 2;
    return image.mean.visit(0, half, [&](const uint8_t* p, size_t n, size_t at) {
               return transfer(reinterpret_cast<uint8_t*>(st.mf_mean_k) + at, p, n, error);
           }) &&
           image.mean.visit(half, bytes - half, [&](const uint8_t* p, size_t n, size_t at) {
               return transfer(reinterpret_cast<uint8_t*>(st.mf_mean_v) + at - half, p, n, error);
           });
}

// The staging ring is not part of an image: after a restore its rows belong to another sequence (a tag only says a
// position, not the tokens).  Invalidating them makes the tag guard skip every stale row.
bool invalidate_ring(const QsaState& st, std::string& error) {
    if (st.mf_tail_tag == nullptr) return true;
    if (cudaMemset(st.mf_tail_tag, 0xFF, (size_t) strata::kernels::kManifoldTailSlots * sizeof(int32_t)) != cudaSuccess) {
        error = std::string("conversation snapshot: block-DC ring invalidate: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}
} // namespace

bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                   int64_t upto, bool index, size_t& bytes, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t n = buffers[i]->allocation_peak(sizes[i]);
        if (n == SIZE_MAX || !conversation_detail::add(bytes, n)) {
            error = "conversation snapshot: segmented K/V allocation overflow";
            return false;
        }
    }
    const size_t mean = image.mean.allocation_peak(l.mean);
    if (mean == SIZE_MAX || !conversation_detail::add(bytes, mean)) {
        error = "conversation snapshot: segmented block-DC mean allocation overflow";
        return false;
    }
    return true;
}

size_t conversation_kv_bytes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index) {
    size_t bytes = 0;
    std::string error;
    return conversation_kv_capture_bytes({}, st, g, upto, index, bytes, error) ? bytes : 0;
}

bool conversation_kv_save(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error,
                          int64_t unchanged_tokens, size_t* reused_bytes) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    if (unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells) {
        error = "conversation snapshot: invalid unchanged prefix";
        return false;
    }
    const int64_t whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    const auto src = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*,5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < dst.size(); ++i) {
        // Recopy the partial page and the indexer's moving spare row. Completed
        // pages/rows strictly before the first rewritten token remain identical.
        const size_t keep = i == 4 ? (index ? size_t(unchanged_tokens / strata::kernels::qsa_real_shapes().idx_block) * g.idx_key_dim * 4 : 0)
                                  : l.cells ? (sizes[i] / size_t(l.cells)) * size_t(whole_cells) : 0;
        if (keep > dst[i]->size()) { error = "conversation snapshot: missing reusable prefix"; return false; }
        dst[i]->resize(sizes[i]);
        if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                return transfer(p, src[i] ? static_cast<const uint8_t*>(src[i]) + at : nullptr, n, error);
            })) return false;
        if (reused_bytes) *reused_bytes += keep;
    }
    // The block-DC mean: K plane then V plane, straight into the image (it is small beside the K/V and always read
    // whole; the park's slot and background stage carry the paged K/V only).
    if (l.mean) {
        const size_t half = l.mean / 2;
        image.mean.resize(l.mean);   // fork ConversationBuffer has no resize_for_overwrite; the visit below rewrites every byte
        if (!image.mean.visit(0, half, [&](uint8_t* p, size_t n, size_t at) {
                return transfer(p, reinterpret_cast<const uint8_t*>(st.mf_mean_k) + at, n, error);
            }) ||
            !image.mean.visit(half, l.mean - half, [&](uint8_t* p, size_t n, size_t at) {
                return transfer(p, reinterpret_cast<const uint8_t*>(st.mf_mean_v) + at - half, n, error);
            })) return false;
    }
    return true;
}

bool conversation_kv_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (image.format != l.format || image.cells != l.cells || image.heads != g.n_head_kv ||
        image.head_dim != g.head_dim || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim) {
        error = "conversation snapshot: incompatible K/V geometry";
        return false;
    }
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i]->size() != sizes[i]) { error = "conversation snapshot: invalid K/V payload size"; return false; }
    if (image.mean.size() != 0 && image.mean.size() != l.mean) {
        error = "conversation snapshot: invalid block-DC mean payload size";   // empty: an image from before DC
        return false;
    }
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
    if (l.mean && (!st.mf_mean_k || !st.mf_mean_v)) { error = "conversation snapshot: missing target block-DC mean buffer"; return false; }
    return true;
}

bool conversation_kv_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i)
        if (!src[i]->visit(0, src[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(static_cast<uint8_t*>(dst[i]) + at, p, n, error);
            })) return false;
    if (!restore_mean(image, st, error) || !invalidate_ring(st, error)) return false;
    // VRAM slots still contain the outgoing conversation. Resolve must refill
    // them from the restored authoritative pools before any attention reads.
    if (st.mf_sink_mask != nullptr) cudaMemset(st.mf_sink_mask, 0, sizeof(uint32_t));
    if (st.kv_mode == 1) strata::kernels::kv_stream_reset(st.map, nullptr);
    if (st.kv_mode == 2 && upto > 0) {
        auto shapes = strata::kernels::qsa_real_shapes();
        shapes.n_head_kv = g.n_head_kv; shapes.head_dim = g.head_dim;
        const int64_t end = (upto + shapes.page_size - 1) / shapes.page_size;
        strata::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st),
                                        std::max<int64_t>(0, end - st.n_slots), end, st.n_slots, shapes, nullptr);
    }
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot residency restore: ") + cudaGetErrorString(status);
    return false;
}

bool conversation_kv_part_sizes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index,
                                std::array<uint64_t, 6>& sizes, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled, l.mean};
    return true;
}

bool conversation_kv_source(SessionKvSource& out, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    SessionKvSource s;
    s.format = l.format; s.cells = l.cells; s.heads = g.n_head_kv; s.head_dim = g.head_dim;
    s.page_size = l.page_size; s.pooled_rows = l.pooled_rows; s.idx_dim = g.idx_key_dim;
    s.sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled, l.mean};
    const auto src = pools(st);
    const auto sizes = s.sizes;
    const uint16_t* mean_k = st.mf_mean_k;
    const uint16_t* mean_v = st.mf_mean_v;
    auto why = std::make_shared<std::string>();
    s.read = [src, sizes, mean_k, mean_v, why](size_t part, size_t offset, void* dst, size_t n) {
        if (part >= sizes.size() || offset > sizes[part] || n > sizes[part] - offset) { *why = "K/V read out of range"; return false; }
        if (part == 5) {   // the block-DC mean: K plane then V plane
            const size_t half = sizes[5] / 2;
            size_t done = 0;
            if (offset < half) {
                const size_t c = std::min(n, half - offset);
                if (!transfer(dst, reinterpret_cast<const uint8_t*>(mean_k) + offset, c, *why)) return false;
                done = c;
            }
            if (done < n &&
                !transfer(static_cast<uint8_t*>(dst) + done, reinterpret_cast<const uint8_t*>(mean_v) + offset + done - half,
                          n - done, *why)) return false;
            return true;
        }
        return transfer(dst, src[part] ? static_cast<const uint8_t*>(src[part]) + offset : nullptr, n, *why);
    };
    s.error = [why] { return *why; };
    out = std::move(s);
    return true;
}

bool conversation_kv_finalize_means(const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error) {
    if (st.mf_mean_k == nullptr || st.mf_tail_k == nullptr || st.kv_manifold_bits == 0 || upto <= 0) return true;
    if (st.kv_mode == 2) return true;   // the drafter's ring: block-DC is never applied there (its gate bits stay 0)
    const auto s = qsa_shapes(g);
    strata::kernels::kv_manifold_flush(st.k_q4, st.v_q4, st.page_table, upto, st.kv_manifold_bits, s, nullptr,
                                      st.mf_mean_k, st.mf_mean_v, st.mf_tail_k, st.mf_tail_v, st.mf_tail_tag,
                                      st.mf_valid, &st.mf_flushed, &st.host);
    strata::kernels::kv_manifold_flush_partial(st.k_q4, st.v_q4, st.page_table, upto, st.kv_manifold_bits, s, nullptr,
                                              st.mf_mean_k, st.mf_mean_v, st.mf_tail_k, st.mf_tail_v, st.mf_tail_tag,
                                              st.mf_valid, &st.mf_flushed, &st.host);
    const auto status = cudaDeviceSynchronize();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot: block-DC flush: ") + cudaGetErrorString(status);
    return false;
}

bool conversation_kv_verify(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, uint64_t& fingerprint, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    std::array<uint8_t, 65536> buffer;
    uint64_t hash = 1469598103934665603ull;
    auto compare = [&](const void* device, const uint8_t* expected, size_t bytes, bool include_hash) {
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(buffer.size(), bytes - offset);
            if (!transfer(buffer.data(), static_cast<const uint8_t*>(device) + offset, n, error)) return false;
            if (std::memcmp(buffer.data(), expected + offset, n) != 0) {
                error = "conversation snapshot: restored K/V bytes differ";
                return false;
            }
            if (include_hash) for (size_t i = 0; i < n; ++i) { hash ^= buffer[i]; hash *= 1099511628211ull; }
            offset += n;
        }
        return true;
    };
    const std::array<const ConversationBuffer*, 5> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto authoritative = pools(st);
    for (size_t i = 0; i < saved.size(); ++i)
        if (!saved[i]->visit(0, saved[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return compare(static_cast<const uint8_t*>(authoritative[i]) + at, p, n, true);
            })) return false;
    {   // the block-DC mean: K plane then V plane
        const size_t half = image.mean.size() / 2;
        if (!image.mean.visit(0, half, [&](const uint8_t* p, size_t n, size_t at) {
                return compare(reinterpret_cast<const uint8_t*>(st.mf_mean_k) + at, p, n, true);
            }) ||
            !image.mean.visit(half, image.mean.size() - half, [&](const uint8_t* p, size_t n, size_t at) {
                return compare(reinterpret_cast<const uint8_t*>(st.mf_mean_v) + at - half, p, n, true);
            })) return false;
    }
    if (st.kv_mode == 2 && image.cells > 0) {
        const auto resident = pools(st, true);
        const int64_t end = image.cells / image.page_size;
        const int64_t begin = std::max<int64_t>(0, end - st.n_slots);
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty()) continue;
            const size_t page_bytes = saved[i]->size() / size_t(end);
            for (int64_t page = begin; page < end; ++page)
                if (!saved[i]->visit(size_t(page) * page_bytes, page_bytes,
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = size_t(page % st.n_slots) * page_bytes + at - size_t(page) * page_bytes;
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, false);
                        })) return false;
        }
    }
    fingerprint = hash;
    return true;
}

} // namespace strata::core
