#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdint>
#include <string>

namespace strata::core {

inline strata::kernels::QsaShapes qsa_shapes(const ModelGeometry& g) {
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.n_rot = g.n_rot;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_block = g.idx_block;
    s.idx_top_k = g.idx_top_k;
    return s;
}

class LayerView {
public:
    LayerView(const WeightTable& table, int64_t layer) : table_(&table), layer_(layer) {}

    int64_t layer() const { return layer_; }
    std::string name(const char* suffix) const;
    const WeightRef* get(const char* suffix) const { return table_->find(name(suffix)); }

private:
    const WeightTable* table_;
    int64_t layer_;
};

bool check_layer(const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err);

bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err);

}
