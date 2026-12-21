bool session_reclaim = false;
uint64_t session_disk_floor = 4096ull << 20;

struct SessionPlane {
    uint8_t* ptr;
    int dev;
    size_t bytes;
};
using SessionLayer = std::array<SessionPlane, 5>;

std::vector<SessionLayer> session_layers(size_t rows, bool draft, int slot = 0) {
    auto& sl = slots_[slot];
    std::vector<SessionLayer> layers;
    const bool streamed = kv_q8 && kv_resident > 0 && kv_resident < max_ctx;
    auto add = [&](int dev, void* k, void* v, void* idx, void* hk, void* hv) {
        SessionLayer l{};
        l[0] = {static_cast<uint8_t*>(streamed ? hk : k), streamed ? -1 : dev, rows*conv_kv_row_bytes()};
        l[1] = {static_cast<uint8_t*>(streamed ? hv : v), streamed ? -1 : dev, rows*conv_kv_row_bytes()};
        l[4] = {static_cast<uint8_t*>(idx), dev, rows*conv_idx_row_bytes()};
        if (!l[0].ptr || !l[1].ptr || !l[4].ptr) throw std::runtime_error("missing session KV plane");
        layers.push_back(l);
    };
    for (auto& d : sl.dsa)
        add(d.dev, kv_q8 ? (void*)d.q8_k : d.kcache, kv_q8 ? (void*)d.q8_v : d.vcache,
            kv_q8 ? (void*)d.q8_idx : d.idx_kcache, d.gtt_k_host, d.gtt_v_host);
    if (draft)
        add(mtp.dev, kv_q8 ? (void*)sl.mtp_q8_k : sl.mtp_kcache, kv_q8 ? (void*)sl.mtp_q8_v : sl.mtp_vcache,
            kv_q8 ? (void*)sl.mtp_q8_idx : sl.mtp_idx_kcache, sl.mtp_gtt_k_host, sl.mtp_gtt_v_host);
    return layers;
}

void disk_session(bool save, const std::string& path) {
    using namespace strata::core;
    const auto start = std::chrono::steady_clock::now();
    SessionStatus status;
    bool installing = false;
    auto fail = [&](SessionError kind, std::string why) {
        for (char& c : why) if ((unsigned char)c < 32) c = ' ';
        std::printf("SERR %s %d %s\n", session_error_name(kind), int(status.published), why.c_str());
        std::fflush(stdout);
    };
    auto progress = [](uint64_t done, uint64_t total) {
        std::printf("SESSION %llu %llu\n", (unsigned long long)done, (unsigned long long)total);
        std::fflush(stdout);
    };
    auto wait = [](const char* phase, uint64_t) {
        std::printf("SWAIT %s 300\n", phase);
        std::fflush(stdout);
    };
    if (parallel_slots > 1 || path.empty() || path.find('\0') != std::string::npos)
        return fail(SessionError::invalid, "session requires a path and single-slot mode");
    auto& sl = slots_[0];
    if (save && sl.held_ids.empty()) return fail(SessionError::invalid, "nothing to save");
    try {
        wait("identity", 0);
        SessionFileIdentity id;
        std::string why;
        std::set<std::string> names{"config.json", "model.safetensors.index.json", "tekken.json"};
        for (const auto& entry : ck.weight_map()) names.insert(entry.second);
        std::vector<SessionModelFile> files;
        for (const auto& name : names) files.push_back({name, cfg.model_dir + "/" + name});
        if (!session_model_fingerprint(files, id.model, why)) return fail(SessionError::io, why);
        SavedConversation image;
        image.geometry = {cfg.dim, cfg.n_vocab, cfg.n_gdp, cfg.n_dsa, cfg.kv_heads, cfg.head_dim,
                          cfg.idx_dim, cfg.gdp_heads, cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_conv, cfg.gdp_nh,
                          max_ctx, kv_resident, kv_q8, mtp.loaded, (int64_t)conv_kv_row_bytes(), (int64_t)conv_idx_row_bytes()};
        image.layer_hi = blocks.size();
        SessionIdentityBuilder identity(5);
        identity.str("engine", "mistral5-hip-v1");
        identity.bytes("geometry", image.geometry.data(), sizeof(image.geometry));
        id.config = identity.digest();
        const size_t state = gdp_pack_floats()*sizeof(float), hidden = cfg.dim*sizeof(float);
        size_t bytes = 0;
        if (save) {
            const size_t n = sl.held_ids.size();
            const M5Checkpoint* deepest = nullptr;
            for (const auto& c : sl.checks) {
                if (c.ids.empty() || c.ids.size() >= n || (deepest && deepest->ids.size() >= c.ids.size()) ||
                    (c.mtp_valid && !sl.held_mtp_valid) ||
                    !std::equal(c.ids.begin(), c.ids.end(), sl.held_ids.begin()) ||
                    c.imgs.size() > sl.held_imgs.size() ||
                    !std::equal(c.imgs.begin(), c.imgs.end(), sl.held_imgs.begin())) continue;
                deepest = &c;
            }
            const size_t need = (2+int(deepest!=nullptr))*(state+hidden) + n*80 + (20ull<<20);
            if (!ram_fits(need) && session_reclaim) {
                std::erase_if(conv_cache_, [&](const auto& pc) {
                    for (const auto& c : pc.checks) if (c.pinned) return false;
                    conv_cache_bytes_ -= pc.bytes;
                    return true;
                });
            }
            if (!ram_fits(need)) return fail(SessionError::memory, "not enough RAM to save the session (" +
                std::to_string(need>>20) + " MiB plus a floor of " + std::to_string(ram_floor>>20) +
                " MiB needed, physical RAM or cgroup limit)");
            wait("capture", 0);
            auto live = capture_checkpoint(0, sl.held_ids, sl.held_imgs, sl.held_mtp_valid && mtp.loaded, false);
            auto pack = [&](const M5Checkpoint& src, ConversationCheckpoint& dst) {
                dst.ids = src.ids;
                for (auto [pos, hash] : src.imgs) dst.imgs.push_back({pos, hash});
                if (src.gdp_data.size()*sizeof(float)!=state ||
                    (src.mtp_valid && src.mtp_last_h.size()*sizeof(float)!=hidden))
                    throw std::runtime_error("invalid session checkpoint size");
                dst.gdn.resize(state);
                std::memcpy(dst.gdn.data(), src.gdp_data.data(), state);
                if (src.mtp_valid) {
                    dst.ple.resize(hidden);
                    std::memcpy(dst.ple.data(), src.mtp_last_h.data(), hidden);
                }
            };
            pack(live,image.live);
            if (deepest) pack(*deepest,image.checkpoints.emplace_back());
            std::vector<SessionKvSource> sources;
            for (const auto& layer : session_layers(n, live.mtp_valid)) {
                auto& src = sources.emplace_back();
                src.cells = n;
                src.format = kv_q8 ? 8 : 32;
                src.heads = cfg.kv_heads;
                src.head_dim = cfg.head_dim;
                src.idx_dim = cfg.idx_dim;
                for (int j = 0; j < 5; ++j) src.sizes[j] = layer[j].bytes;
                src.read = [layer](size_t part, size_t offset, void* dst, size_t len) {
                    const auto& plane = layer.at(part);
                    if (plane.dev < 0) std::memcpy(dst, plane.ptr+offset, len);
                    else if (cudaSetDevice(plane.dev) != cudaSuccess ||
                             cudaMemcpy(dst, plane.ptr+offset, len, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
                    return true;
                };
            }
            SessionWriteOptions opts;
            opts.min_free_bytes = session_disk_floor;
            opts.progress = progress;
            opts.phase = wait;
            if (!session_file_write(path, image, sources, id, bytes, why, opts, &status)) return fail(status.error, why);
        } else {
            SessionReadLimits lim;
            lim.geometry = image.geometry;
            lim.layer_range = {0, image.layer_hi};
            lim.max_tokens = max_ctx;
            lim.max_checkpoints = 1;
            lim.max_state_bytes = {state, hidden, 0, 0, 0};
            lim.max_kv_layers = sl.dsa.size() + int(mtp.loaded);
            const size_t kv = max_ctx*conv_kv_row_bytes();
            lim.max_kv_bytes.resize(lim.max_kv_layers, {kv,kv,0,0,max_ctx*conv_idx_row_bytes()});
            lim.progress = progress;
            lim.admit = [&](uint64_t need, std::string& error) {
                const size_t extra = 2*(state + hidden) + (size_t)max_ctx*64;
                if (need <= UINT64_MAX-extra && ram_fits(need+extra)) return true;
                error = "not enough RAM to restore the session";
                return false;
            };
            if (!session_file_read(path, id, image, bytes, why, lim, &status)) return fail(status.error, why);
            auto& live = image.live;
            const size_t n = live.ids.size();
            const bool draft = !live.ple.empty();
            if (!n || live.gdn.size()!=state || (draft && (!mtp.loaded || live.ple.size()!=hidden)) ||
                image.kv.size()!=sl.dsa.size()+draft || std::any_of(live.ids.begin(),live.ids.end(),
                    [&](int t){ return t<0 || t>=cfg.n_vocab; })) return fail(SessionError::invalid,"invalid live state");
            auto unpack = [&](ConversationCheckpoint& src, M5Checkpoint& dst) {
                if (src.ids.empty() || src.gdn.size()!=state ||
                    (!src.ple.empty() && (!draft || src.ple.size()!=hidden))) return false;
                dst.ids = std::move(src.ids);
                for (const auto& key : src.imgs) {
                    if (key.start<0 || (size_t)key.start>=dst.ids.size() || dst.ids[key.start]!=cfg.image_token_id ||
                        (!dst.imgs.empty() && dst.imgs.back().first>=key.start)) return false;
                    dst.imgs.emplace_back(key.start,key.hash);
                }
                dst.gdp_data.resize(state/sizeof(float));
                std::memcpy(dst.gdp_data.data(), src.gdn.data(), state);
                dst.mtp_valid = !src.ple.empty();
                if (dst.mtp_valid) {
                    dst.mtp_last_h.resize(cfg.dim);
                    std::memcpy(dst.mtp_last_h.data(), src.ple.data(), hidden);
                }
                return true;
            };
            M5Checkpoint restored;
            if (!unpack(live,restored)) return fail(SessionError::invalid,"invalid image positions");
            std::vector<M5Checkpoint> checks(image.checkpoints.size());
            if (!checks.empty()) {
                auto& c = checks.front();
                if (!unpack(image.checkpoints.front(),c) || c.ids.size()>=n ||
                    !std::equal(c.ids.begin(),c.ids.end(),restored.ids.begin()) ||
                    c.imgs.size()>restored.imgs.size() || !std::equal(c.imgs.begin(),c.imgs.end(),restored.imgs.begin()))
                    return fail(SessionError::invalid,"invalid checkpoint prefix");
            }
            const auto layers = session_layers(n, draft);
            for (size_t i = 0; i < layers.size(); ++i) {
                const auto& k = image.kv[i];
                if (k.format!=(kv_q8?8:32) || k.cells!=(int64_t)n || k.heads!=cfg.kv_heads ||
                    k.head_dim!=cfg.head_dim || k.idx_dim!=cfg.idx_dim || k.k.size()!=layers[i][0].bytes ||
                    k.v.size()!=layers[i][1].bytes || k.pooled.size()!=layers[i][4].bytes)
                    return fail(SessionError::invalid,"invalid KV geometry");
            }
            wait("restore", 0);
            sync_all_devs();
            installing = true;
            reset_slot(0,false);
            for (size_t i = 0; i < layers.size(); ++i) {
                const auto& k = image.kv[i];
                auto put = [&](const ConversationBuffer& buf, SessionPlane plane) {
                    buf.visit(0, buf.size(), [&](const uint8_t* data, size_t len, size_t at) {
                        if (plane.dev<0) std::memcpy(plane.ptr+at,data,len);
                        else {
                            CK(cudaSetDevice(plane.dev));
                            CK(cudaMemcpyAsync(plane.ptr+at,data,len,cudaMemcpyHostToDevice,stream_of_dev(plane.dev)));
                        }
                        return true;
                    });
                };
                put(k.k,layers[i][0]); put(k.v,layers[i][1]); put(k.pooled,layers[i][4]);
            }
            if (kv_q8 && kv_resident>0 && kv_resident<max_ctx) refresh_kv_ring(0,(int)n);
            restore_gdp_from_checkpoint(0,restored);
            sync_all_devs();
            sl.held_ids = std::move(restored.ids);
            sl.held_imgs = std::move(restored.imgs);
            sl.held_mtp_valid = draft;
            sl.checks = std::move(checks);
        }
        const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::printf("%s %zu %zu %.1f\n",save?"SAVED":"RESTORED",sl.held_ids.size(),bytes,ms);
        std::fflush(stdout);
    } catch (const std::bad_alloc&) {
        if (installing) throw;
        fail(SessionError::memory,"session allocation failed");
    } catch (const std::exception& e) {
        if (installing) throw;
        fail(SessionError::io,e.what());
    }
}
