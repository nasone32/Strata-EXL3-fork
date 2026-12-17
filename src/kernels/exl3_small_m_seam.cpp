#include "strata/kernels/exl3_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <set>
#include <string>
#include <vector>

namespace {

constexpr int kEmb = 2560, kSlots = 4, kTop = 10;

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void) _putenv_s(name, value);
#else
    (void) setenv(name, value, 1);
#endif
}
void clear_env(const char* name) {
#if defined(_WIN32)
    (void) _putenv_s(name, "=");
#else
    (void) unsetenv(name);
#endif
}

std::vector<int> mix_sizes(int m) {
    auto rep = [](int rows, int times) { return std::vector<int>((size_t) times, rows); };
    std::vector<int> p;
    auto add = [&p](std::vector<int> e) { p.insert(p.end(), e.begin(), e.end()); };
    switch (m) {
        case 2: add(rep(1, 12)); add(rep(2, 4)); break;
        case 3: add(rep(1, 14)); add(rep(2, 5)); add(rep(3, 2)); break;
        case 4: add(rep(1, 17)); add(rep(2, 5)); add(rep(3, 3)); add(rep(4, 1)); break;
        case 5: add(rep(1, 20)); add(rep(2, 4)); add(rep(3, 3)); add(rep(4, 2)); add(rep(5, 1)); break;
        case 6: add(rep(1, 23)); add(rep(2, 6)); add(rep(3, 4)); add(rep(4, 2)); add(rep(5, 1)); break;
        default: break;
    }
    return p;
}

std::vector<int32_t> build_ids(const std::vector<int>& targets, int span, unsigned seed) {
    if ((int) targets.size() > span)
        throw std::runtime_error("build_ids: more target groups than expert slots");
    std::mt19937_64 rng(seed);
    std::vector<int> order((size_t) span);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<int> demand((size_t) span, 0);
    for (size_t g = 0; g < targets.size(); ++g) demand[(size_t) order[g]] = targets[g];
    const int m = std::accumulate(targets.begin(), targets.end(), 0) / kTop;
    std::vector<int32_t> ids((size_t) m * kTop);
    for (int t = 0; t < m; ++t) {
        std::set<int> used;
        for (int j = 0; j < kTop; ++j) {
            int best = -1;
            for (int s = 0; s < span; ++s)
                if (demand[(size_t) s] > 0 && used.count(s) == 0 &&
                    (best < 0 || demand[(size_t) s] > demand[(size_t) best]))
                    best = s;
            if (best < 0) throw std::runtime_error("build_ids: infeasible target histogram");
            used.insert(best);
            ids[(size_t) (t * kTop + j)] = best;
            --demand[(size_t) best];
        }
    }
    return ids;
}

std::vector<int32_t> prime_ids() {
    std::vector<int32_t> ids((size_t) 4 * kTop);
    for (int t = 0; t < 4; ++t)
        for (int j = 0; j < kTop; ++j) ids[(size_t) (t * kTop + j)] = 7 + (j % 4);
    return ids;
}

std::vector<float> build_x(int rows, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::vector<float> x((size_t) rows * kEmb);
    for (auto& v : x) v = ((int) (rng() % 2000) - 1000) * 0.001f;
    return x;
}

struct Arm {
    std::string name;
    std::vector<std::vector<float>> out;
    long long sm_calls = 0, sm_routes = 0, sm_stays[3] = {0, 0, 0};
    size_t ws_after_warmup = 0;
};

bool battery(const std::string& dir, Arm& arm, std::string* err) {
    clear_env("STRATA_EXL3_SMALL_M");
    clear_env("STRATA_EXL3_OVERLAP");
    clear_env("STRATA_EXL3_PRIMARY_MULTIROW");
    clear_env("STRATA_EXL3_STAGE_INLINE");
    clear_env("STRATA_EXL3_STAGE_WAKE_LIMIT");
    clear_env("STRATA_EXL3_PRIMARY_PACK_PLAN");
    if (arm.name.find("PACK") != std::string::npos) set_env("STRATA_EXL3_PRIMARY_PACK_PLAN", "1");
    if (arm.name.find("WAKE") != std::string::npos) set_env("STRATA_EXL3_STAGE_WAKE_LIMIT", "1");
    if (const auto at = arm.name.find("INLINE"); at != std::string::npos) {
        const auto cap = arm.name.substr(at + 6);
        set_env("STRATA_EXL3_STAGE_INLINE", cap.c_str());
    }
    if (arm.name.rfind("OV+", 0) == 0) set_env("STRATA_EXL3_OVERLAP", "1");
    if (arm.name == "SM" || arm.name.rfind("SM+",0)==0) set_env("STRATA_EXL3_SMALL_M", "1");
    if (arm.name == "OV" || arm.name.find("+OV")!=std::string::npos) set_env("STRATA_EXL3_OVERLAP", "1");
    if (arm.name.rfind("F2",0)==0 || arm.name.rfind("F4",0)==0) {
        set_env("STRATA_EXL3_PRIMARY_MULTIROW", arm.name[1]=='2' ? "2" : "4");
        if (arm.name.find("OV")!=std::string::npos) set_env("STRATA_EXL3_OVERLAP","1");
    }
    strata::kernels::Exl3ExpertStream s(dir, kEmb, 2, kSlots, nullptr);
    const std::vector<float> x = build_x(9, 4242u);
    long long calls0 = 0, routes0 = 0, stays0[3] = {0, 0, 0};
    size_t ws0 = 0;
    s.small_m_debug(&calls0, &routes0, stays0, &ws0);
    std::vector<int32_t> ids_dup = build_ids(mix_sizes(3), 80, 99u);
    ids_dup[1] = ids_dup[0];
    const std::vector<int32_t> prime = prime_ids();
    struct Step { const char* name; int layer; const std::vector<int32_t>* ids; int tokens; };
    const std::vector<int32_t> m1 = build_ids(std::vector<int>(kTop, 1), 80, 1u);
    const std::vector<int32_t> m2 = build_ids(mix_sizes(2), 80, 2u);
    const std::vector<int32_t> m3 = build_ids(mix_sizes(3), 80, 3u);
    const std::vector<int32_t> m4 = build_ids(mix_sizes(4), 80, 4u);
    const std::vector<int32_t> m5 = build_ids(mix_sizes(5), 80, 5u);
    const std::vector<int32_t> m6 = build_ids(mix_sizes(6), 80, 6u);
    const std::vector<int32_t> m7 = build_ids(std::vector<int>(kTop, 7), 80, 5u);
    const std::vector<int32_t> l1h4 = build_ids(std::vector<int>(kTop, 4), 16, 8u);
    const std::vector<int32_t> l1h6 = build_ids(std::vector<int>(kTop, 6), 16, 9u);
    std::vector<int> l1mix{3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1};
    const std::vector<int32_t> l1m3 = build_ids(l1mix, 16, 10u);
    const Step steps[] = {
        {"warm/cold-M4", 0, &m4, 4},
        {"warm-M4", 0, &m4, 4},
        {"M1", 0, &m1, 1},
        {"M2", 0, &m2, 2},
        {"M3", 0, &m3, 3},
        {"M4", 0, &m4, 4},
        {"M5", 0, &m5, 5},
        {"M6", 0, &m6, 6},
        {"M7-homo", 0, &m7, 7},
        {"M3-dup", 0, &ids_dup, 3},
        {"L1-homo-M4", 1, &l1h4, 4},
        {"L1-homo-M6", 1, &l1h6, 6},
        {"L1-M3-mix", 1, &l1m3, 3},
        {"prime-4", 0, &prime, 4},
        {"all-hit", 0, &prime, 4},
        {"repeat-M4", 0, &m4, 4},
    };
    for (const Step& st : steps) {
        std::vector<float> y((size_t) st.tokens * kTop * kEmb, -1.0f);
        if (!s.run_multi(st.layer, x.data(), st.ids->data(), st.tokens, kTop, y.data(), nullptr)) {
            *err = std::string(st.name) + ": run_multi failed";
            return false;
        }
        arm.out.push_back(std::move(y));
    }
    if (!s.run_multi(0, x.data(), nullptr, 0, kTop, nullptr, nullptr)) {
        *err = "zero-route window failed";
        return false;
    }
    s.small_m_debug(nullptr, nullptr, nullptr, &arm.ws_after_warmup);
    const Step repeats[] = {
        {"post-M6", 0, &m6, 6},
        {"post-all-hit", 0, &prime, 4},
        {"post-M4", 0, &m4, 4},
    };
    for (const Step& st : repeats) {
        std::vector<float> y((size_t) st.tokens * kTop * kEmb, -1.0f);
        if (!s.run_multi(st.layer, x.data(), st.ids->data(), st.tokens, kTop, y.data(), nullptr)) {
            *err = std::string(st.name) + ": run_multi failed";
            return false;
        }
        arm.out.push_back(std::move(y));
    }
    long long calls1 = 0, routes1 = 0, stays1[3] = {0, 0, 0};
    size_t ws1 = 0;
    s.small_m_debug(&calls1, &routes1, stays1, &ws1);
    arm.sm_calls = calls1 - calls0;
    arm.sm_routes = routes1 - routes0;
    for (int i = 0; i < 3; ++i) arm.sm_stays[i] = stays1[i] - stays0[i];
    if (ws1 != arm.ws_after_warmup) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "workspace grew on repeated shapes: %zu -> %zu",
                      arm.ws_after_warmup, ws1);
        *err = buf;
        return false;
    }
    return true;
}

bool compare(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
    if (a.size() != b.size()) { std::printf("seam %s: size mismatch FAIL\n", what); return false; }
    for (size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { std::printf("seam %s: non-finite FAIL\n", what); return false; }
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        std::printf("seam %s: NOT byte-identical FAIL\n", what);
        return false;
    }
    return true;
}

}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model_dir>\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no CUDA device"); return 77; }
    try {
        std::vector<Arm> arms = {{"OFF", {}}, {"SM", {}}, {"OV", {}}, {"SM+OV", {}}};
        if (strata::kernels::exl3_fused_multirow_supported()) {
            arms.push_back({"F2",{}}); arms.push_back({"F2+OV",{}});
            arms.push_back({"F4",{}}); arms.push_back({"F4+OV",{}});
        }
        bool ok = true;
        for (auto& arm : arms) {
            std::string err;
            if (!battery(dir, arm, &err)) {
                std::printf("seam arm %s: FAIL (%s)\n", arm.name.c_str(), err.c_str());
                ok = false;
            }
        }
        if (!ok) return 1;
        const std::vector<const char*> names = {"warm/cold-M4", "warm-M4", "M1", "M2", "M3", "M4", "M5",
                                                "M6", "M7-homo", "M3-dup", "L1-homo-M4", "L1-homo-M6",
                                                "L1-M3-mix", "prime-4", "all-hit", "repeat-M4",
                                                "post-M6", "post-all-hit", "post-M4"};
        if (arms[0].out.size() != names.size()) { std::printf("seam: step count mismatch FAIL\n"); return 1; }
        for (size_t st = 0; st < names.size(); ++st) {
            bool same = true;
            for (size_t a = 1; a < arms.size(); ++a)
                same = compare(arms[0].out[st], arms[a].out[st], names[st]) && same;
            if (!same) return 1;
            std::printf("seam %s: %zu arms byte-identical PASS\n", names[st], arms.size());
        }
        std::printf("seam dispatch: OFF grouped=%lld, SM grouped=%lld routes=%lld, OV grouped=%lld, "
                    "SM+OV grouped=%lld; SM stays window<2:%lld group>6:%lld reuse<1.2:%lld\n",
                    arms[0].sm_calls, arms[1].sm_calls, arms[1].sm_routes, arms[2].sm_calls,
                    arms[3].sm_calls, arms[1].sm_stays[0], arms[1].sm_stays[1], arms[1].sm_stays[2]);
        if (arms[0].sm_calls != 0 || arms[2].sm_calls != 0) {
            std::printf("seam dispatch: a flag-off arm dispatched the grouped path FAIL\n");
            return 1;
        }
        if (arms[1].sm_calls < 8 || arms[1].sm_routes <= 0) {
            std::printf("seam dispatch: SM arm dispatched too rarely (%lld calls) FAIL\n", arms[1].sm_calls);
            return 1;
        }
        if (arms[1].sm_stays[0] < 1 || arms[1].sm_stays[1] < 1 || arms[1].sm_stays[2] < 1) {
            std::printf("seam dispatch: window/group-width/reuse stay reasons did not all fire FAIL\n");
            return 1;
        }
        if (arms[3].sm_calls <= 0) {
            std::printf("seam dispatch: SM+OV arm never dispatched FAIL\n");
            return 1;
        }
        for (size_t i=4;i<arms.size();++i)
            if (arms[i].sm_calls<8 || arms[i].sm_routes<=0) {
                std::printf("seam fused primary %s did not dispatch FAIL\n",arms[i].name.c_str()); return 1;
            }
        set_env("STRATA_EXL3_PACK_STAGE", "1");
        set_env("STRATA_EXL3_PREFILL_BORROW", "1");
        std::vector<Arm> stages = {{"OFF",{}}, {"INLINE1",{}}, {"INLINE2",{}},
                                  {"INLINE4",{}}, {"INLINE8",{}}, {"OV+INLINE2",{}}, {"OV+INLINE8",{}},
                                  {"WAKE",{}}, {"WAKE+INLINE2",{}}, {"OV+WAKE+INLINE2",{}},
                                  {"PACK",{}}, {"OV+PACK",{}}, {"OV+PACK+INLINE2",{}}, {"SM+OV+PACK",{}}};
        if (strata::kernels::exl3_fused_multirow_supported()) {
            stages.push_back({"F2+OV+PACK",{}});
            stages.push_back({"F4+OV+PACK+INLINE2",{}});
        }
        for (auto& arm : stages) {
            std::string err;
            if (!battery(dir, arm, &err)) {
                std::printf("stage seam arm %s: FAIL (%s)\n", arm.name.c_str(), err.c_str());
                return 1;
            }
        }
        for (size_t st = 0; st < stages[0].out.size(); ++st)
            for (size_t a = 1; a < stages.size(); ++a)
                if (!compare(stages[0].out[st], stages[a].out[st], names[st])) return 1;
        std::printf("stage seam: %zu pool/inline/wake/overlap arms byte-identical, workspace stable PASS\n", stages.size());
        std::printf("seam all: OPT-IN grouped small-M engine seam PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seam FAIL: %s\n", e.what());
        return 1;
    }
}
