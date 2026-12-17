#pragma once

#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include "strata/artifact/exl3_expert_backing.hpp"
#include "strata/artifact/safetensors.hpp"

namespace strata {

struct Exl3Linear {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0;
    int frac = 0;
    int cb = 2;
    Exl3TrellisLayout layout = Exl3TrellisLayout::Native;
    int in() const { return ki * 16; }
    int out() const { return nj * 16; }
    int words() const { return 16 * bits + 8 * frac; }
};

namespace exl3_detail {

inline std::map<std::string, std::string> parse_weight_map(const std::string& json) {
    std::map<std::string, std::string> out;
    size_t p = json.find("\"weight_map\"");
    if (p == std::string::npos) throw std::runtime_error("index.json: no weight_map");
    p = json.find('{', p);
    if (p == std::string::npos) throw std::runtime_error("index.json: malformed weight_map");
    ++p;
    auto skip_ws = [&]() { while (p < json.size() && (json[p] == ' ' || json[p] == '\n' || json[p] == '\r' || json[p] == '\t')) ++p; };
    auto str = [&]() -> std::string {
        if (p >= json.size() || json[p] != '"') throw std::runtime_error("index.json: expected string");
        ++p;
        std::string s;
        while (p < json.size() && json[p] != '"') {
            if (json[p] == '\\' && p + 1 < json.size()) { ++p; }
            s.push_back(json[p++]);
        }
        ++p;
        return s;
    };
    skip_ws();
    if (json[p] == '}') return out;
    for (;;) {
        skip_ws();
        std::string key = str();
        skip_ws(); ++p;
        skip_ws();
        std::string val = str();
        out.emplace(std::move(key), std::move(val));
        skip_ws();
        if (json[p] == ',') { ++p; continue; }
        if (json[p] == '}') break;
        throw std::runtime_error("index.json: malformed weight_map entry");
    }
    return out;
}

}

class Exl3Model {
public:
    explicit Exl3Model(const std::string& dir,
                       std::shared_ptr<const Exl3ExpertBacking> expert_backing = {})
        : dir_(dir), backing_(std::move(expert_backing)) {
        std::string path = dir + "/model.safetensors.index.json";
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("exl3: cannot open " + path);
        std::ostringstream ss;
        ss << in.rdbuf();
        weight_map_ = exl3_detail::parse_weight_map(ss.str());
    }

    bool has(const std::string& base) const { return weight_map_.count(base + ".trellis") != 0; }
    bool locate(const std::string& name, std::string& path, size_t& off, size_t& bytes) const {
        if (backing_ && backing_->locate(name, path, off, bytes)) return true;
        if (backing_ && backing_->memory_only() && backing_->covers_tensor(name)) return false;
        auto it = weight_map_.find(name);
        if (it == weight_map_.end()) return false;
        const SafetensorsFile& sf = shard(it->second);
        const StTensor* t = sf.find(name);
        if (t == nullptr) return false;
        path = dir_ + "/" + it->second;
        off = sf.data_offset() + t->begin;
        bytes = t->nbytes();
        return true;
    }
    size_t tensor_count() const { return weight_map_.size(); }

    Exl3TrellisLayout expert_layout() const noexcept {
        return backing_ ? backing_->layout() : Exl3TrellisLayout::Native;
    }

    const Exl3ExpertBacking* expert_backing() const noexcept { return backing_.get(); }

    void close_shards() { shards_.clear(); }

    const StTensor* meta(const std::string& name) const {
        auto it = weight_map_.find(name);
        if (it == weight_map_.end()) return nullptr;
        return shard(it->second).find(name);
    }

    Exl3Linear linear(const std::string& base) const {
        if (backing_) {
            Exl3Linear packed;
            if (backing_->linear(base, packed)) return packed;
        }
        auto tr = tensor(base + ".trellis");
        auto suh = tensor(base + ".suh");
        auto svh = tensor(base + ".svh");
        if (tr->dtype != "I16" || tr->shape.size() != 3 ||
            tr->shape[0] <= 0 || tr->shape[1] <= 0 ||
            tr->shape[0] > std::numeric_limits<int>::max() / 16 ||
            tr->shape[1] > std::numeric_limits<int>::max() / 16 ||
            tr->shape[0] % 8 != 0 || tr->shape[1] % 8 != 0 ||
            tr->shape[2] < 16 || tr->shape[2] > 128 || tr->shape[2] % 8 != 0) {
            throw std::runtime_error("exl3: " + base +
                ": need I16 trellis [in/16,out/16,16*K], H128-aligned dimensions and K=1..8 in 0.5 steps");
        }
        if (suh->dtype != "F16" || svh->dtype != "F16" ||
            suh->shape != std::vector<int64_t>{tr->shape[0] * 16} ||
            svh->shape != std::vector<int64_t>{tr->shape[1] * 16}) {
            throw std::runtime_error("exl3: " + base + ": need F16 suh[in] and svh[out]");
        }
        if (weight_map_.count(base + ".bias")) {
            throw std::runtime_error("exl3: " + base + ": biased EXL3 linears are not supported");
        }
        Exl3Linear L;
        L.trellis = (const uint16_t*)data(*tr);
        L.suh = (const uint16_t*)data(*suh);
        L.svh = (const uint16_t*)data(*svh);
        L.ki = (int)tr->shape[0];
        L.nj = (int)tr->shape[1];
        L.bits = (int)(tr->shape[2] / 16);
        L.frac = (int)((tr->shape[2] % 16) / 8);
        L.cb = weight_map_.count(base + ".mul1") ? 2 : weight_map_.count(base + ".mcg") ? 1 : 0;
        if (L.frac != 0 && L.cb != 2)
            throw std::runtime_error("exl3: " + base + ": half-integer K " +
                std::to_string(L.bits + 0.5) + " requires the mul1 codebook");
        return L;
    }

private:
    const SafetensorsFile& shard(const std::string& name) const {
        auto it = shards_.find(name);
        if (it != shards_.end()) return *it->second;
        auto f = std::make_unique<SafetensorsFile>(dir_ + "/" + name);
        auto* raw = f.get();
        shards_.emplace(name, std::move(f));
        return *raw;
    }
    const StTensor* tensor(const std::string& name) const {
        auto it = weight_map_.find(name);
        if (it == weight_map_.end()) throw std::runtime_error("exl3: no tensor " + name);
        const StTensor* t = shard(it->second).find(name);
        if (!t) throw std::runtime_error("exl3: tensor " + name + " not in " + it->second);
        return t;
    }
    const uint8_t* data(const StTensor& t) const {
        auto it = weight_map_.find(t.name);
        return shard(it->second).data(t);
    }

    std::string dir_;
    std::shared_ptr<const Exl3ExpertBacking> backing_;
    std::map<std::string, std::string> weight_map_;
    mutable std::map<std::string, std::unique_ptr<SafetensorsFile>> shards_;
};

}
