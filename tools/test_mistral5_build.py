"""Static CPU-only checks for the Mistral 5 build gate and generate.cpp dispatch.

The CMake gate is executed with cmake -P and stub target commands; no project configure, compiler, GPU, model, or
network is used.  Run with:

    python -m unittest tools.test_mistral5_build
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CMAKE = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8-sig")
GENERATE = (ROOT / "src/program/generate.cpp").read_text(encoding="utf-8-sig")
HEADER = (ROOT / "docs/MISTRAL5_CLI.md").read_text(encoding="utf-8-sig")
GATE = "if(STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)"
OUTER_DISPATCH_GUARD = "#if defined(STRATA_HAVE_MISTRAL5) || defined(STRATA_MISTRAL5_UNSUPPORTED)"


def mistral5_cmake_block() -> str:
    start = CMAKE.index(GATE)
    end = CMAKE.index("\n  if(STRATA_ENABLE_HIP)\n", start)
    return CMAKE[start:end]


def mistral5_dispatch() -> str:
    start = GENERATE.rindex(OUTER_DISPATCH_GUARD)
    end = GENERATE.index("    Options o;", start)
    return GENERATE[start:end]


class CMakeGate(unittest.TestCase):
    def test_engine_target_and_have_definition_are_only_in_wave32_hip_branch(self):
        block = mistral5_cmake_block()
        match = re.search(
            re.escape(GATE) + r"(?P<supported>.*?)^  else\(\)(?P<unsupported>.*?)^  endif\(\)",
            block,
            re.MULTILINE | re.DOTALL,
        )
        self.assertIsNotNone(match, block)
        supported = match.group("supported")
        unsupported = match.group("unsupported")
        self.assertIn("add_library(strata_mistral5 STATIC src/mistral5/mistral5_engine.cu src/mistral5/m5_cpu.cpp)", supported)
        self.assertIn("target_link_libraries(strata PRIVATE strata_mistral5)", supported)
        self.assertIn("STRATA_HAVE_MISTRAL5=1", supported)
        self.assertNotIn("STRATA_MISTRAL5_UNSUPPORTED", supported)
        self.assertIn("STRATA_MISTRAL5_UNSUPPORTED=1", unsupported)
        self.assertNotIn("add_library(strata_mistral5", unsupported)
        self.assertNotIn("STRATA_HAVE_MISTRAL5", unsupported)
        outside = CMAKE.replace(block, "")
        self.assertNotIn("add_library(strata_mistral5", outside)
        self.assertNotIn("STRATA_HAVE_MISTRAL5", outside)

    def test_sycl_gets_refusal_definition_without_engine_target(self):
        start = CMAKE.index("if(STRATA_ENABLE_SYCL)")
        end = CMAKE.index("add_compile_definitions(STRATA_VERSION", start)
        branch = CMAKE[start:end]
        self.assertIn("add_subdirectory(sycl)", branch)
        self.assertIn("target_compile_definitions(strata PRIVATE STRATA_MISTRAL5_UNSUPPORTED=1)", branch)
        self.assertLess(branch.index("add_subdirectory(sycl)"), branch.index("STRATA_MISTRAL5_UNSUPPORTED=1"))
        self.assertLess(branch.index("STRATA_MISTRAL5_UNSUPPORTED=1"), branch.index("return()"))
        self.assertNotIn("strata_mistral5", branch)
        self.assertNotIn("STRATA_HAVE_MISTRAL5", branch)

    @unittest.skipUnless(shutil.which("cmake"), "cmake is needed for the script-only gate matrix")
    def test_cmake_script_backend_matrix(self):
        """Execute the real gate with stubbed target commands for HIP, CUDA, gfx906, and no GPU."""
        block = mistral5_cmake_block()
        cases = (
            ("wave32_hip", "ON", "OFF", "OFF", True),
            ("cuda", "OFF", "ON", "OFF", False),
            ("gfx906_wave64", "OFF", "ON", "ON", False),
            ("invalid_hip_gfx906", "ON", "OFF", "ON", False),
            ("no_gpu", "OFF", "OFF", "OFF", False),
        )
        with tempfile.TemporaryDirectory(prefix="strata-mistral5-gate-") as tmp:
            root = Path(tmp)
            block_path = root / "gate.cmake"
            block_path.write_text(block, encoding="utf-8")
            for name, hip, cuda, gfx906, supported in cases:
                with self.subTest(backend=name):
                    runner = root / f"{name}.cmake"
                    runner.write_text(
                        f"set(STRATA_ENABLE_HIP {hip})\n"
                        f"set(STRATA_ENABLE_CUDA {cuda})\n"
                        f"set(STRATA_HIP_GFX906 {gfx906})\n"
                        "function(add_library)\n"
                        "  message(STATUS \"CALL(add_library) ${ARGV}\")\n"
                        "endfunction()\n"
                        "function(target_sources)\n"
                        "  message(STATUS \"CALL(target_sources) ${ARGV}\")\n"
                        "endfunction()\n"
                        "function(target_include_directories)\n"
                        "  message(STATUS \"CALL(target_include_directories) ${ARGV}\")\n"
                        "endfunction()\n"
                        "function(target_link_libraries)\n"
                        "  message(STATUS \"CALL(target_link_libraries) ${ARGV}\")\n"
                        "endfunction()\n"
                        "function(target_compile_definitions)\n"
                        "  message(STATUS \"CALL(target_compile_definitions) ${ARGV}\")\n"
                        "endfunction()\n"
                        f"include(\"{block_path}\")\n",
                        encoding="utf-8",
                    )
                    result = subprocess.run(
                        [shutil.which("cmake"), "-P", str(runner)],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    output = result.stdout + result.stderr
                    self.assertEqual(result.returncode, 0, output)
                    has_target = "CALL(add_library) strata_mistral5" in output
                    has_engine = "STRATA_HAVE_MISTRAL5=1" in output
                    has_refusal = "STRATA_MISTRAL5_UNSUPPORTED=1" in output
                    self.assertEqual(has_target, supported, output)
                    self.assertEqual(has_engine, supported, output)
                    self.assertEqual(has_refusal, not supported, output)


class DispatchGuards(unittest.TestCase):
    def test_engine_header_and_run_are_only_for_supported_builds(self):
        self.assertRegex(
            GENERATE,
            r"#if defined\(STRATA_HAVE_MISTRAL5\)\n"
            r"#include \"strata/mistral5/engine.hpp\"\n"
            r"#endif",
        )
        dispatch = mistral5_dispatch()
        self.assertTrue(dispatch.startswith(OUTER_DISPATCH_GUARD))
        match = re.search(
            r"#if defined\(STRATA_HAVE_MISTRAL5\)\s*"
            r"return strata::mistral5::run\(argc, argv\);\s*"
            r"#else(?P<unsupported>.*?)#endif",
            dispatch,
            re.DOTALL,
        )
        self.assertIsNotNone(match, dispatch)
        unsupported = match.group("unsupported")
        self.assertIn("this build does not support the Mistral 5 family", unsupported)
        self.assertIn("STRATA_ENABLE_HIP=ON", unsupported)
        self.assertIn("gfx906/wave64 and SYCL are unsupported", unsupported)
        self.assertIn("return 2;", unsupported)
        self.assertNotIn("strata::mistral5::run", unsupported)

    def test_detection_is_local_and_does_not_link_the_engine_on_refusal_path(self):
        helper_start = GENERATE.index(OUTER_DISPATCH_GUARD, GENERATE.index("int64_t read_exl3_k_train"))
        helper_end = GENERATE.index("#endif", helper_start) + len("#endif")
        helper = GENERATE[helper_start:helper_end]
        self.assertIn("bool detect_mistral5_config(const std::string& config_json_path)", helper)
        self.assertIn('text.find("\\\"mistral5\\\"")', helper)
        self.assertIn('text.find("Mistral5ForCausalLM")', helper)
        self.assertIn('text.find("hybrid_layer_pattern")', helper)
        dispatch = mistral5_dispatch()
        self.assertIn("mistral5 = detect_mistral5_config(", dispatch)
        self.assertNotIn("strata::mistral5::detect_config", dispatch)


class PublicContract(unittest.TestCase):
    def test_header_describes_wave32_hip_scope_and_no_normal_exl3_promise(self):
        self.assertNotIn("same flags as the `strata` EXL3 path", HEADER)
        self.assertIn("wave32 HIP", HEADER)
        self.assertIn("CUDA", HEADER)
        self.assertIn("gfx906/wave64", HEADER)
        self.assertIn("SYCL", HEADER)
        self.assertIn("not the normal Strata EXL3 command-line interface", HEADER)

    def test_header_documents_environment_options_and_validation_scope(self):
        arms = HEADER.split("Prefill and experimental environment options:", 1)[1].split(
            "Unsupported normal-EXL3 options", 1
        )[0]
        flat_arms = " ".join(arms.replace("///", " ").split())
        self.assertIn("STRATA_M5_FAST_PF=0", flat_arms)
        self.assertIn("STRATA_M5_DENSE6=0", flat_arms)
        self.assertIn("STRATA_M5_MOE_MR=0", flat_arms)
        self.assertIn("enabled by default on supported RDNA3/4", flat_arms)
        self.assertIn("STRATA_M5_MTP_DEPTH=1..3", flat_arms)
        self.assertIn("MTP has separate caches", flat_arms)
        self.assertIn("Hadamard-rotated Q8 groups", flat_arms)
        self.assertIn("660 bytes per token per target DSA layer", flat_arms)
        self.assertIn("660 per MTP context token", flat_arms)
        for variable in (
            "STRATA_M5_MTP", "STRATA_M5_KV_Q8", "STRATA_M5_GRAPH", "STRATA_M5_EP", "STRATA_M5_MOE_MR",
            "STRATA_M5_PACKED_HEAD", "STRATA_M5_GDP_REG", "STRATA_M5_PF_Q16", "STRATA_M5_PROFILE",
        ):
            with self.subTest(variable=variable):
                self.assertIn(f"{variable}=1", flat_arms)
        self.assertIn("not universal defaults", flat_arms)
        self.assertIn("no runtime validation on other architectures is claimed", flat_arms)

        packed = flat_arms.split("STRATA_M5_PACKED_HEAD=1", 1)[1].split("STRATA_M5_GDP_REG=1", 1)[0]
        self.assertIn("real-model logits rows 1..8 matched bitwise on gfx1100", packed)
        self.assertIn("Other architectures are unmeasured", packed)

        gdp_reg = flat_arms.split("STRATA_M5_GDP_REG=1", 1)[1].split("STRATA_M5_PF_Q16=1", 1)[0]
        self.assertIn("directed state/snapshot validation", gdp_reg)
        self.assertIn("Layer-0 bitwise parity", gdp_reg)
        self.assertIn("zero-spill audit", gdp_reg)
        self.assertIn("Measured only on gfx1100", gdp_reg)

        q16 = flat_arms.split("STRATA_M5_PF_Q16=1", 1)[1].split("STRATA_M5_PROFILE=1", 1)[0]
        self.assertIn("dense/shared", q16)
        self.assertIn("rows >= 64", q16)
        self.assertIn("FP16 activation and GEMM reduction differences were quantified", q16)
        self.assertIn("grouped experts are excluded", q16)
        self.assertIn("Measured only on gfx1100", q16)
        self.assertIn("no bitwise claim", q16)

        profile = flat_arms.split("STRATA_M5_PROFILE=1", 1)[1]
        self.assertIn("opt-in block timers", profile)
        self.assertIn("M5PROFILE", profile)

    def test_header_lists_implemented_and_rejected_options(self):
        implemented = HEADER.split("Implemented options:", 1)[1].split("generate.cpp handles", 1)[0]
        rejected = HEADER.split("Unsupported normal-EXL3 options", 1)[1]
        for option in (
            "--exl3", "--model-dir", "--tokens-file", "--serve", "--max-new", "--max-context",
            "--prefill", "--spec", "--peer-device", "--vram-reserve-mib", "--peer-reserve",
            "--peer-reserve-mib", "--peer-p2p", "--enable-p2p", "--dump-layer0",
            "--kv", "--kv-resident", "--draft", "--prompt-cache", "--parallel", "--batch-mtp",
            "--cpu", "--cpu-threads", "--cpu-experts",
        ):
            with self.subTest(implemented=option):
                self.assertIn(option, implemented)
        for option in (
            "--expert-cache", "--drafter", "--no-mtp", "--peer-prefill-pipe", "--ple-file",
        ):
            with self.subTest(unsupported=option):
                self.assertIn(option, rejected)
        self.assertIn("unknown flags are rejected with exit code 2", rejected)
        self.assertIn("1..8192", implemented)

    def test_header_documents_true_top_k_off_and_legacy_scope(self):
        self.assertIn("GEN sampling supports true top_k=0", HEADER)
        self.assertIn("full adjusted-logit vocabulary", HEADER)
        self.assertIn("top_p, raw-logit min_p, temperature/renormalization", HEADER)
        self.assertIn("Mistral-local ordered-prefix device path", HEADER)
        self.assertIn("full-sort host fallback", HEADER)
        self.assertIn("Greedy and positive top_k retain their previous paths", HEADER)
        self.assertIn("values above 64 and other families keep their compatibility mapping", HEADER)
        self.assertNotIn("There is no unfiltered top-k off", HEADER)


if __name__ == "__main__":
    unittest.main()
