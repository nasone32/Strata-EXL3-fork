std::map<std::string, strata::StTensor> views_;
void map_turbo(const ModelConfig& cfg) {
    auto original = std::move(wmap_);
    wmap_.clear();
    std::vector<int> layers;
    for (const auto& b : cfg.blocks) if (b.mixer) layers.push_back(b.sublayer);
    for (const auto& [key, shard] : original) {
        std::string name = key;
        auto replace = [&](const std::string& from, const std::string& to) {
            if (name.rfind(from, 0) != 0) return false;
            name.replace(0, from.size(), to);
            return true;
        };
        std::string prefix;
        if (replace("model.language_model.layers.", "")) {
            auto dot = name.find('.');
            const int layer = std::stoi(name.substr(0, dot));
            name.erase(0, dot + 1);
            int sub = layers.at(layer);
            if (name.rfind("ffn", 0) == 0 && cfg.pattern.at(sub+1) == '-') ++sub;
            prefix = "layers." + std::to_string(sub) + ".";
        } else if (replace("mtp.layers.0.", "")) {
            prefix = "mtp_layers.0.";
        } else if (!replace("model.language_model.", "") && !replace("lm_head.", "output.") &&
                   !replace("mtp.fc.", "mtp_linear.") && !replace("mtp.norm.", "mtp_norm.") &&
                   !replace("mtp.pre_fc_norm_hidden.", "mtp_norm_h.") &&
                   !replace("mtp.pre_fc_norm_embedding.", "mtp_norm_e.")) continue;
        const auto* src = shards_.at(shard)->find(key);
        if (!src) throw std::runtime_error("missing NemoChonk tensor " + key);
        auto put = [&](const std::string& suffix, strata::StTensor t) {
            t.name = prefix + suffix;

            if (t.name.ends_with(".trellis") && t.name != "embed_tokens.trellis") {
                const int words = (t.name == "output.trellis" ? 64 :
                    t.name.find(".experts.") != std::string::npos ? 48 :
                    t.name.find(".attention.") != std::string::npos ||
                    t.name.find(".routed_expert_") != std::string::npos ? 112 : 80)
                    + (cfg.turbo412 ? 16 : 0);
                if (t.dtype != "I16" || t.shape.size() != 3 || t.shape[2] != words)
                    throw std::runtime_error("NemoChonk trellis does not match config.json: " + t.name);
            }
            if (!wmap_.emplace(t.name, shard).second)
                throw std::runtime_error("duplicate NemoChonk tensor " + t.name);
            views_.emplace(t.name, t);
        };
        if (name == "mixer.conv1d.weight") {
            if (src->dtype != "BF16" || src->nbytes() != 16896*8)
                throw std::runtime_error("invalid NemoChonk convolution");
            auto t = *src;
            for (auto [part, rows] : {std::pair{"q",3072}, {"k",9216}, {"v",4608}}) {
                t.shape = {rows,4};
                t.end = t.begin + rows*8;
                put(std::string("attention.") + part + "_conv1d.weight", t);
                t.begin = t.end;
            }
            continue;
        }
        if (replace("mixer.", "")) {
            for (auto [from,to] : {std::pair{"q_proj.","wq."}, {"k_proj.","wk."}, {"v_proj.","wv."},
                    {"o_proj.","wo."}, {"o_gate_proj.","wo_gate."}, {"beta_proj.","w_beta."},
                    {"decay_proj.","w_decay."}, {"dt_bias","decay.dt_bias"}, {"A_log","decay.A_log"},
                    {"indexer_","indexer."}})
                if (replace(from,to)) break;
            name = "attention." + name;
        } else if (replace("ffn.", "")) {
            if (name.rfind("w1.",0)==0 || name.rfind("w2.",0)==0) name = "ffn.ffn." + name;
            replace("shared_w", "shared_experts.w");
        }
        for (auto p : {"attention_connection.", "ffn_connection."})
            replace(std::string(p)+"writer.retention_logit", std::string(p)+"writer.discount.retention_logit");
        put(name, *src);
    }
}
