#!/usr/bin/env python3
"""Hand fixes on top of the SYCLomatic output (sycl/migrate.sh). Idempotent: re-run after a re-migration.

Each entry is a thing dpct 2025.3 got wrong or could not do, with the reason. Upstream files are never touched.
"""
import re, sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
changed = 0

def edit(rel, fn):
    global changed
    p = root / rel
    if not p.exists():
        print("  (absent)", rel); return
    s = p.read_text(); t = fn(s)
    if t != s:
        p.write_text(t); changed += 1; print("  fixed", rel)

def sub(pattern, repl, flags=0):
    return lambda s: re.sub(pattern, repl, s, flags=flags)

def all_sources():
    return [p.relative_to(root) for p in (root / "src").rglob("*.cpp")]

edit("include/dpct/util.hpp", lambda s: s.replace("experimental::get_tangle_group(", "experimental::entangle(")
     .replace("experimental::get_fixed_size_group<", "experimental::chunked_partition<"))

for rel in all_sources():
    rel = str(rel)
    edit(rel, sub(r"\(dpct::queue_ptr\)\s*(\w+)\s*->", r"((dpct::queue_ptr)\1)->"))
    edit(rel, sub(r"\(cudaStream_t\)0->wait\(\)", "dpct::get_in_order_queue().wait()"))
    edit(rel, sub(r"\(cudaStream_t\)(\w+)->wait\(\)", r"((dpct::queue_ptr)\1)->wait()"))
    edit(rel, sub(r"DPCT_CHECK_ERROR\((main_cs|token_stream)->wait\(\)\)", r"DPCT_CHECK_ERROR(((dpct::queue_ptr)\1)->wait())"))
    edit(rel, lambda s: s.replace("(nullptr)->ext_oneapi_graph(", "dpct::get_in_order_queue().ext_oneapi_graph("))
    edit(rel, sub(r"const dpct::err0 ue = cudaGraphUpload\(\w+(\[\w+\])?, \w+\);", "const dpct::err0 ue = 0;   // no cudaGraphUpload on SYCL: a finalized command_graph is already resident"))
    edit(rel, sub(r"^(\s*)cudaGraphUpload\(\w+, \w+\);", r"\1// no cudaGraphUpload on SYCL: a finalized command_graph is already resident", re.M))
    for _ in range(3):
        edit(rel, sub(r"__fadd_rn\((\([^()]*\)|[^,()]+),\s*([^()]+)\)", r"(\1 + (\2))"))
    edit(rel, lambda s: s.replace("__float_as_uint(", "sycl::bit_cast<uint32_t>("))
    edit(rel, lambda s: s.replace("(const volatile sycl::float4 *)", "(const sycl::float4 *)"))
    edit(rel, lambda s: s.replace("__isnanf(", "sycl::isnan(").replace("__isinff(", "sycl::isinf("))
    edit(rel, sub(r"__nanosleep\(\d+\);", "/* spin (no __nanosleep on SYCL) */;"))
    edit(rel, sub(r"= (\w+) \+ (\w+) \? (\w+\[\w+\]) : 0\.0f;", r"= \1 + (\2 ? \3 : 0.0f);"))
    edit(rel, sub(r"(const dpct::err0 q =)\s*DPCT_CHECK_ERROR\(\(+(\w+)\)*->ext_oneapi_empty\(\)\)+;",
                  r"\1 \2->ext_oneapi_empty() ? 0 : 1;"))

def q_of(s):
    t = re.sub(r"\(\(sycl::queue \*\)\(\(dpct::queue_ptr\)\s*(\w+)\)\)", r"strata::q_of(\1)", s)
    t = re.sub(r"(?<!\w)\(\(dpct::queue_ptr\)\s*(\w+)\)", r"strata::q_of(\1)", t)
    t = re.sub(r"\(dpct::queue_ptr\)\s*((?:\w+(?:->|\.))*\w+)\b", r"strata::q_of(\1)", t)
    t = re.sub(r"static_cast<dpct::queue_ptr>\((\w+)\)", r"strata::q_of(\1)", t)
    if t != s and '#include "strata/sycl_queue.hpp"' not in t:
        t = t.replace("#include <dpct/dpct.hpp>\n", '#include <dpct/dpct.hpp>\n#include "strata/sycl_queue.hpp"\n', 1)
    return t
for rel in all_sources():
    edit(str(rel), q_of)

edit("src/kernels/cuda/s_gemv.dp.cpp", lambda s: s.replace("const float d = *blk;", "const float d = *(const float*) blk;")
     .replace("Q8K ? *xb", "Q8K ? *(const float*) xb"))

def doorbell(s):
    if "sycl_doorbell.hpp" not in s:
        s = s.replace('#include "strata/sycl_queue.hpp"\n', '#include "strata/sycl_queue.hpp"\n#include "strata/sycl_doorbell.hpp"\n', 1)
    s = s.replace("    *seq = *seq + 1u;", "    strata::sys_store(seq, strata::sys_load(seq) + 1u);")
    s = s.replace("    const uint32_t want = *seq;\n", "    const uint32_t want = strata::sys_load(seq);\n")
    s = s.replace("    while (*flag != want) /* spin (no __nanosleep on SYCL) */;", "    while (strata::sys_load(flag) != want) /* spin (no __nanosleep on SYCL) */;")
    s = s.replace("    while (*flag < value) /* spin (no __nanosleep on SYCL) */;", "    while (strata::sys_load(flag) < value) /* spin (no __nanosleep on SYCL) */;")
    s = s.replace("    if (*skip == value) return;", "    if (strata::sys_load(skip) == value) return;")
    s = s.replace("    *skip = ring;\n}", "    strata::sys_store(skip, ring);\n}")
    s = s.replace("        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;", "        strata::sys_store(seq, strata::sys_load(seq) + 1u);")
    s = s.replace("    while (strata::sys_load(flag) != want) /* spin (no __nanosleep on SYCL) */;",
                  "    for (uint32_t spin = 0; spin < strata::kSpinMax && strata::sys_load(flag) != want; ++spin) {}")
    s = s.replace("    while (strata::sys_load(flag) < value) /* spin (no __nanosleep on SYCL) */;",
                  "    for (uint32_t spin = 0; spin < strata::kSpinMax && strata::sys_load(flag) < value; ++spin) {}")
    s = s.replace("    *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;", "    strata::sys_store(seq, strata::sys_load(seq) + 1u);")
    s = s.replace("    while (*flag != want) strata_spin_pause();",
                  "    for (uint32_t spin = 0; spin < strata::kSpinMax && strata::sys_load(flag) != want; ++spin) strata_spin_pause();")
    s = s.replace("    while (*flag < value) strata_spin_pause();",
                  "    for (uint32_t spin = 0; spin < strata::kSpinMax && strata::sys_load(flag) < value; ++spin) strata_spin_pause();")
    return s
edit("include/strata/kernels/dp4a.hpp", lambda s: s.replace("    __nanosleep(100);\n",
     "    // SYCL port: no __nanosleep; the doorbell waits are bounded by strata::kSpinMax instead\n"))
edit("src/kernels/cuda/fused_gr.dp.cpp", lambda s: s.replace(
    "        cudaDeviceGetAttribute(&per_block, cudaDevAttrMaxSharedMemoryPerBlock, dev);\n",
    "        per_block = (int) dpct::get_device(dev).get_local_mem_size();   // SYCL: the work-group local memory\n"))
def gdn_plain_copies(s):
    s = s.replace("#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 800\n#define STRATA_GDN_CP_ASYNC 0",
                  "#if 1   // SYCL port: plain copies (no cp.async)\n#define STRATA_GDN_CP_ASYNC 0")
    return s.replace("*reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);",
                     "*reinterpret_cast<sycl::float4*>(smem) = *reinterpret_cast<const sycl::float4*>(gmem);")
edit("src/prefill/kernels.dp.cpp", gdn_plain_copies)
edit("src/kernels/cuda/sampler.dp.cpp", lambda s: s.replace(
    "                           int *out, void *stream) try {\n#if defined(__HIPCC__)\n",
    "                           int *out, void *stream) try {\n#if 1   // SYCL port: no thread-block clusters (sm_90): the caller takes the plain greedy kernel\n"))
edit("src/kernels/cuda/qsa_select.dp.cpp", lambda s: s.replace(
    "                            void *stream) try {\n#if defined(__HIPCC__)\n",
    "                            void *stream) try {\n#if 1   // SYCL port: no thread-block clusters (sm_90): the caller takes the plain top-k\n"))
def gr_kernel_names(s):
    pat = re.compile(r",\s*dpct_placeholder /\*Fix the type mannually\*/>>\((.{0,900}?)\b(gr_down_staged_kernel|gr_down_multi_kernel<(\d+)>)\(", re.S)
    return pat.sub(lambda m: (">>(" if m.group(2) == "gr_down_staged_kernel" else f", dpct_kernel_scalar<{m.group(3)}>>>(")
                   + m.group(1) + m.group(2) + "(", s)
edit("src/kernels/cuda/fused_gr.dp.cpp", gr_kernel_names)
def spin_bound_at_run_time(s):
    for kernel, launcher in (("doorbell_wait_kernel", "doorbell_wait"), ("wait_flag_ge_or_kernel", "wait_flag_ge_or"),
                             ("wait_flag_ge_kernel", "wait_flag_ge")):
        sig = re.compile(r"(__dpct_inline__ void " + kernel + r"\([^)]*?)\)(\s*\{)")
        m = sig.search(s)
        if m and "spin_max" not in m.group(1):
            s = s[:m.start()] + m.group(1) + ", uint32_t spin_max)" + m.group(2) + s[m.end():]
        call = re.compile(r"(\b" + kernel + r"\((?:[^()]|\([^()]*\))*?)\);")
        s = call.sub(lambda c: c.group(0) if "spin_max" in c.group(1) else c.group(1) + ", spin_max);", s)
        head = re.compile(r"^(void " + launcher + r"\([^)]*\)(?: try)? \{\n)", re.M)
        h = head.search(s)
        if h and "strata::spin_max(" not in s[h.end():h.end() + 200]:
            at = h.end()
            guard = re.match(r"    if \([^\n]*\) return;\n", s[at:])
            if guard:
                at += guard.end()
            s = s[:at] + "    const uint32_t spin_max = strata::spin_max(*strata::q_of(stream));\n" + s[at:]
    return s.replace("strata::kSpinMax", "spin_max")
edit("src/kernels/cuda/elementwise.dp.cpp", lambda s: spin_bound_at_run_time(doorbell(s)))
edit("src/kernels/cuda/verify_kernels.dp.cpp", lambda s: spin_bound_at_run_time(doorbell(s)))

def wait_default_queue_copies(s):
    out = []; i = 0; n = 0
    key = "dpct::get_in_order_queue()."
    while True:
        j = s.find(key, i)
        if j < 0: out.append(s[i:]); break
        k = j + len(key)
        if not (s.startswith("memcpy(", k) or s.startswith("memset(", k)):
            out.append(s[i:k]); i = k; continue
        p0 = s.find("(", k); depth = 0; q = p0
        while q < len(s):
            if s[q] == "(": depth += 1
            elif s[q] == ")":
                depth -= 1
                if depth == 0: break
            q += 1
        tail = s[q + 1:q + 8]
        if tail.startswith(".wait()"):
            out.append(s[i:q + 1]); i = q + 1; continue
        out.append(s[i:q + 1]); out.append(".wait()"); i = q + 1; n += 1
    return "".join(out)
for rel in all_sources():
    edit(str(rel), wait_default_queue_copies)

def native_dp4a(s):
    if "dpct::dp4a(" not in s: return s
    s = s.replace("dpct::dp4a(", "strata::dp4a(")
    if "sycl_math.hpp" not in s:
        s = s.replace("#include <dpct/dpct.hpp>\n", '#include <dpct/dpct.hpp>\n#include "strata/sycl_math.hpp"\n', 1)
    return s
for rel in all_sources():
    edit(str(rel), native_dp4a)

edit("src/kernels/cuda/native_mmvq.dp.cpp", lambda s: s.replace(
    "inline dpct::global_memory<int8_t, 1>\n    iq4nl_values(sycl::range(16), {",
    "inline dpct::global_memory<int8_t, 1>& iq4nl_values = *new dpct::global_memory<int8_t, 1>(sycl::range(16), {"))
edit("src/kernels/cuda/s2_gemv_fast.dp.cpp", lambda s: s.replace(
    "inline dpct::constant_memory<float, 2> c_codes(256, 4);",
    "inline dpct::constant_memory<float, 2>& c_codes = *new dpct::constant_memory<float, 2>(256, 4);   // never freed: exit-order safe"))

edit("src/kernels/cuda/iq_kernels.dp.cpp", lambda s: s.replace("#define GGML_COMMON_DECL_CUDA", "#define GGML_COMMON_DECL_SYCL")
     .replace("#define GGML_COMMON_IMPL_CUDA", "#define GGML_COMMON_IMPL_SYCL"))

edit("src/kernels/cuda/iq_kernels.dp.cpp", sub(r"\b(\w+)\.get_ptr\(\)", r"\1"))

edit("src/kernels/cuda/iq_kernels.dp.cpp", sub(r"^\s*\w+\.init\([^;]*\);\n", "", re.M))
TABLES = r"(iq2xxs_grid|iq2xs_grid|iq2s_grid|iq3xxs_grid|iq3s_grid|iq1s_grid_gpu|kmask_iq2xs|ksigns_iq2xs|ksigns64|kvalues_iq4nl)"
edit("src/kernels/cuda/iq_kernels.dp.cpp", sub(r"(?<!const )\b(uint64_t|uint32_t|uint8_t|int8_t) \*" + TABLES + r"\b", r"const \1 *\2"))
edit("src/kernels/cuda/native_qsa_score.dp.cpp", lambda s: s.replace(
    "float sum=__fadd_rn(((h[0] + h[1]) + h[2]),h[3]);", "float sum=(((h[0] + h[1]) + h[2]) + h[3]);"))

def untangle_tables(s):
    s = re.sub(r"^\s*auto \w+_ptr_ct\d+ = \w+;\n", "", s, flags=re.M)
    s = re.sub(r",\s*const (uint64_t|uint32_t|uint8_t|int8_t) \*" + TABLES + r"\b", "", s)
    s = re.sub(r"\(\s*const (uint64_t|uint32_t|uint8_t|int8_t) \*" + TABLES + r"\s*\)", "()", s)
    s = re.sub(r",\s*" + TABLES + r"(_ptr_ct\d+)?\b(?![\[\w(])", "", s)
    s = re.sub(r"\(\s*" + TABLES + r"(_ptr_ct\d+)?\s*\)(?![\[\w])", "()", s)
    return s
edit("src/kernels/cuda/iq_kernels.dp.cpp", untangle_tables)
edit("src/kernels/cuda/iq_kernels.dp.cpp", lambda s: s.replace("get_int_from_table_16(aux_q4);", "get_int_from_table_16(aux_q4, kvalues_iq4nl);"))

edit("src/program/generate.cpp", lambda s: s.replace(
    "gs ? gs->adapt_stream\n                           : adapt_stream->memcpy(",
    "(gs ? gs->adapt_stream : adapt_stream)->memcpy("))

edit("src/kernels/cuda/verify_kernels.dp.cpp", lambda s: s.replace(
    'asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));',
    "t = 0;   // SYCL: no %globaltimer equivalent; the stage profiler is inert on this backend"))

OFF = "#if 0   // SYCL: inline PTX (mma/ldmatrix/cp.async) - the XMX port is pending; see tools/fixups.py"
edit("src/kernels/cuda/qsa_prompt_attn.dp.cpp", lambda s: s.replace(
    '#elif !STRATA_PA_SM80\n    asm volatile("mma.sync.aligned.m16n8k8',
    '#elif 0   // SYCL: Turing\'s m16n8k8 PTX (unreachable: the launcher refuses this device)\n    asm volatile("mma.sync.aligned.m16n8k8'))
ON = "#if 1   // SYCL: the scalar path (the PTX one above is not ported yet)"
for rel in ["src/kernels/cuda/qsa_prompt_attn.dp.cpp", "src/kernels/cuda/qsa_select.dp.cpp",
            "src/kernels/cuda/native_qsa_score.dp.cpp"]:
    edit(rel, lambda s: s.replace("#if !defined(DPCT_COMPATIBILITY_TEMP) || DPCT_COMPATIBILITY_TEMP >= 800", OFF)
         .replace("#elif !defined(DPCT_COMPATIBILITY_TEMP) || DPCT_COMPATIBILITY_TEMP >= 800", OFF.replace("#if 0", "#elif 0"))
         .replace("#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 800", ON)
         .replace("    __trap();", "    /* unreachable on SYCL: the launcher refuses this device */"))
for rel in ["src/kernels/cuda/qsa_prompt_attn.dp.cpp", "src/kernels/cuda/qsa_select.dp.cpp"]:
    edit(rel, lambda s: s.replace("        if (cc_major[dev] < 8) return false;",
         "        (void) cc_major[dev];\n        return false;   // SYCL: the tensor-core kernel is not ported yet; the caller takes the older kernel"))

def mmvq(s):
    if "kIq4nlTable" in s: return s
    m = re.search(r"iq4nl_values[^;{]*\(sycl::range\(16\), \{([^}]*)\}", s, re.S)
    vals = " ".join(m.group(1).split())
    table = "static constexpr int8_t kIq4nlTable[16] = {%s};\n" % vals
    s = s.replace("__dpct_inline__ sycl::int2 iq4_table_lookup(", table + "__dpct_inline__ sycl::int2 iq4_table_lookup(", 1)
    s = s.replace("    static float apply(const W &r, const Q81Block *__restrict__ x, int k,\n                       int8_t *iq4nl_values) {",
                  "    static float apply(const W &r, const Q81Block *__restrict__ x, int k) { return apply(r, x, k, const_cast<int8_t*>(kIq4nlTable)); }\n"
                  "    static float apply(const W &r, const Q81Block *__restrict__ x, int k,\n                       int8_t *iq4nl_values) {", 1)
    s = s.replace("    static W load(const Block* __restrict__ w, int iqs, int8_t *iq4nl_values) {",
                  "    static W load(const Block* __restrict__ w, int iqs) { return load(w, iqs, const_cast<int8_t*>(kIq4nlTable)); }\n"
                  "    static W load(const Block* __restrict__ w, int iqs, int8_t *iq4nl_values) {", 1)
    return s
edit("src/kernels/cuda/native_mmvq.dp.cpp", mmvq)

edit("src/kernels/qsa_prompt_attn_parity.cpp", sub(r"sycl::free\(([\w.]+),", r"sycl::free((void *)\1,"))

def verify(s):
    a = s.find("            if (ty == sycl::ext::oneapi::experimental::node_type::kernel) {")
    b = s.find("            } else if (ty == sycl::ext::oneapi::experimental::node_type::memcpy)")
    if a > 0 and b > a:
        s = s[:a] + "            if (ty == sycl::ext::oneapi::experimental::node_type::kernel) {\n                name = \"kernel\";   // SYCL: no kernel-name introspection on graph nodes\n" + s[b:]
    s = s.replace("""  v->copy_->submit([&](sycl::handler &cgh) {
    cgh.host_task([=]() {
      [](void *p) {
        FlagSet *s = (FlagSet *)p; raise_flag(s->flag, s->value);
      }(&fs);
    });
  });""", """  FlagSet* fsp = &fs;
  v->copy_->submit([&](sycl::handler &cgh) {
    cgh.host_task([=]() { raise_flag(fsp->flag, fsp->value); });
  });""")
    return s
edit("src/core/verify.cpp", verify)
edit("src/core/remote_experts.cpp", lambda s: s.replace(
    "    if (!(spin && spin[0] == '0'))\n        cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);",
    "    (void) spin;   // SYCL: no cudaInitDevice scheduling flags; the runtime picks its own wait policy"))
edit("include/strata/core/graph.hpp", lambda s: s.replace(
    "    std::chrono::time_point<std::chrono::steady_clock> done__ct1;", "    mutable std::chrono::time_point<std::chrono::steady_clock> done__ct1;"))
print("files changed:", changed)

for rel in all_sources():
    edit(str(rel), sub(r"\(\(cudaStream_t\)(\w+)\)->", r"strata::q_of(\1)->"))
edit("src/core/native_head.cpp", lambda s: s.replace("sycl::free(dev_, dpct::get_in_order_queue())", "sycl::free((void *) dev_, dpct::get_in_order_queue())"))

for p in sorted((root / "src" / "kernels").glob("*_parity.cpp")):
    edit(str(p.relative_to(root)), sub(r"(?<!queues_wait_and_throw\(\), )dpct::get_in_order_queue\(\)(\s*)\.(memcpy|memset)\(",
                                       r"(dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())\1.\2("))

edit("src/program/generate.cpp", sub(
    r"(    const strata::core::OnDevice on\(dev\);\n        size_t fb = 0, tb = 0;\n)(?!        dpct::get_current_device)",
    r"\1        dpct::get_current_device().get_memory_info(fb, tb);   // #423 (tmking01): dpct dropped cudaMemGetInfo here\n"))

edit("src/kernels/cuda/native_router.dp.cpp", lambda s: s.replace(
    "    item_ct1.barrier(sycl::access::fence_space::local_space);",
    "    sycl::group_barrier(item_ct1.get_sub_group());  // only subgroup row zero participates"))

edit("include/strata/core/mtp.hpp", lambda s: s.replace(
    "    dpct::queue_ptr cs_ = &dpct::get_in_order_queue();\n",
    "    dpct::queue_ptr cs_ = nullptr;   // load() creates it; not the device's queue, which ~MtpDrafter would destroy\n"))
