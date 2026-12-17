#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strata::mimo {

struct QkvTile {
    int row0 = 0;
    int ncols = 0;
    bool wide = false;
};

inline std::vector<QkvTile> qkv_tile_plan(int rows, int wide) {
    if (rows <= 0) throw std::invalid_argument("qkv_tile_plan: rows must be positive");
    if (wide != 0 && wide != 16 && wide != 32)
        throw std::invalid_argument("qkv_tile_plan: wide must be 0, 16 or 32");
    std::vector<QkvTile> tiles;
    int r = 0;
    if (wide > 0) {
        for (; r + wide <= rows; r += wide) tiles.push_back({r, wide, true});
    }
    for (; r < rows; r += 8) {
        const int nc = rows - r < 8 ? rows - r : 8;
        tiles.push_back({r, nc, false});
    }
    return tiles;
}

inline int64_t q8_1_bytes(int n_in, int ncols) {
    return int64_t(ncols) * (n_in / 32) * 36;
}

inline bool qkv_bunch_eligible(int n_in, int ncols, bool multi_exact = true,
                               bool gfx906_wave_active = false) {
    if (ncols < 2 || ncols > 8) return false;
    if (n_in <= 0 || n_in % 32 != 0) return false;
    if (n_in / 32 < 32) return false;
    if (!multi_exact) return false;
    if (gfx906_wave_active) return false;
    return true;
}

inline bool qkv_wide_eligible(int n_in, int ncols, bool tsum_on = false, bool multi_exact = true,
                              bool gfx906_wave_active = false) {
    if (ncols != 16 && ncols != 32) return false;
    if (n_in <= 0 || n_in % 32 != 0) return false;
    if (n_in / 32 < 32) return false;
    if (tsum_on) return false;
    if (!multi_exact) return false;
    if (gfx906_wave_active) return false;
    return true;
}

inline int64_t qkv_out_offset(const QkvTile& t, int j, int row, int64_t n_out_m) {
    return (int64_t(t.row0 + j)) * n_out_m + row;
}

}
