"""Unit tests for tools/tune_hipblaslt.py (no GPU or ROCm required)."""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

import tune_hipblaslt as tuner


class TuneHipblasLtTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repo"
        (self.root / "tools" / "hip").mkdir(parents=True)
        self.cache = Path(self.tmp.name) / "cache"
        self.system_env = {k: v for k, v in os.environ.items()
                           if k in ("SystemRoot", "SystemDrive", "PATH", "COMSPEC", "TEMP", "TMP")}
        self.env = patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.cache)}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.tuner_name = tuner.TUNER_NAME

    def _make_exec(self, path: Path, content: str = "#!/bin/sh\nexit 0\n") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return path

    def _fake_tuner(self) -> tuple[Path, list[str]]:
        """A fake tuner that prints meta + lt_best lines and writes a raw table.

        Linux: a shebang script named like the real binary, so the tuner's own search finds it.
        Windows: a .cmd wrapper around the same script, passed with --tuner-bin (Windows cannot
        execute a shebang script).
        """
        script = (
            f"#!{sys.executable}\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "preset = args[args.index('--preset') + 1]\n"
            "out_path = args[args.index('--tuning-out') + 1]\n"
            "print('meta device_arch=gfx1100 hipblaslt_version=100401 device=0 total_shapes=2', flush=True)\n"
            "if preset == 'qwen38':\n"
            "    print('lt_best dtype=bf16 T=4096 N=2560 K=2560 ldy=2560 solution_id=604 mean_ms=1.0 speedup_vs_blas=5.0x', flush=True)\n"
            "    print('lt_best dtype=f16 T=512 N=1280 K=2560 ldy=1280 solution_id=1277 mean_ms=0.2 speedup_vs_blas=3.0x', flush=True)\n"
            "else:\n"
            "    print('lt_best dtype=bf16 T=4096 N=2048 K=2048 ldy=2048 solution_id=604 mean_ms=0.8 speedup_vs_blas=4.0x', flush=True)\n"
            "    print('lt_best dtype=f16 T=512 N=1280 K=2560 ldy=1280 solution_id=1278 mean_ms=0.19 speedup_vs_blas=6.0x', flush=True)\n"
            "open(out_path, 'w').write('STRATA_HIPBLASLT_TUNING_V1 gfx1100 100401\\n')\n"
        )
        build_dir = self.root / "build-qwen4-exl3-hip"
        if os.name == "nt":
            body = build_dir / "fake_tuner.py"
            body.parent.mkdir(parents=True, exist_ok=True)
            body.write_text(script, encoding="utf-8")
            wrapper = build_dir / "tune_hipblaslt.cmd"
            wrapper.write_text(f'@"{sys.executable}" "{body}" %*\n', encoding="utf-8")
            return wrapper, ["--tuner-bin", str(wrapper)]
        return self._make_exec(build_dir / self.tuner_name, script), []

    def test_dry_run_and_output_path_selection(self):
        bin_path = self._make_exec(self.root / "build-qwen4-exl3-hip" / self.tuner_name)

        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = tuner.main(["--dry-run"], root=self.root)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn(str(bin_path), text)
        self.assertIn("--preset all", text)
        self.assertIn("--device 0", text)
        self.assertIn(str(self.cache / "strata" / "hipblaslt" / "<arch>-hipblaslt-<version>.txt"), text)
        self.assertIn("merge: on", text)

        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = tuner.main(["--preset", "qwen4", "--gpu", "1", "--write-repo", "--no-merge", "--dry-run"],
                            root=self.root)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("--device 1", text)
        self.assertIn("--preset qwen4", text)
        self.assertIn(str(self.root / "tools" / "hip" / "<arch>-hipblaslt-<version>.txt"), text)
        self.assertIn("merge: off", text)

        explicit_out = Path(self.tmp.name) / "custom-out.txt"
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = tuner.main(["--preset", "mimo", "--out", str(explicit_out), "--reps", "2", "--warmups", "1",
                             "--dry-run"], root=self.root)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("--reps 2", text)
        self.assertIn("--warmups 1", text)
        self.assertIn(str(explicit_out), text)

    def test_preset_validation_and_argument_errors(self):
        for preset in ("all", "qwen", "qwen4", "qwen38", "mimo"):
            with self.subTest(preset=preset):
                args = tuner.parser().parse_args(["--preset", preset])
                self.assertEqual(args.preset, preset)

        for bad in (
            ["--preset", "unknown"],
            ["--out", "/tmp/x.txt", "--write-repo"],
            ["--gpu", "-1"],
            ["--reps", "0"],
            ["--warmups", "-1"],
        ):
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    tuner.main([*bad, "--dry-run"], root=self.root)
                self.assertEqual(cm.exception.code, 2)

    def test_find_tuner_bin_priority_and_cmake_fallback(self):
        # CMakeCache.txt without built binary -> dry-run reports cmake --build without executing it.
        bdir = self.root / "build-hip-exl3"
        bdir.mkdir(parents=True)
        (bdir / "CMakeCache.txt").write_text("# cache\n", encoding="utf-8")
        bin_p, build_cmd = tuner.find_tuner_bin(root=self.root, allow_build=False)
        self.assertEqual(bin_p, bdir / self.tuner_name)
        self.assertEqual(build_cmd, ["cmake", "--build", str(bdir), "--target", "tune_hipblaslt", "-j4"])

        # Existing binary in later dir beats unbuilt CMakeCache.txt.
        eng_bin = self._make_exec(self.root / "engine" / self.tuner_name)
        bin_p2, build_cmd2 = tuner.find_tuner_bin(root=self.root, allow_build=False)
        self.assertEqual(bin_p2, eng_bin)
        self.assertIsNone(build_cmd2)

        # Higher-priority build-qwen4-exl3-hip wins over engine.
        q4_bin = self._make_exec(self.root / "build-qwen4-exl3-hip" / self.tuner_name)
        bin_p3, _ = tuner.find_tuner_bin(root=self.root, allow_build=False)
        self.assertEqual(bin_p3, q4_bin)

    def test_line_parsing_and_summary(self):
        meta = tuner.parse_meta_line(
            "meta device_arch=gfx1100 hipblaslt_version=100401 hipblaslt_header_version=1.4.1 "
            "hip_runtime_version=71460850 device=0 total_shapes=117"
        )
        self.assertEqual(meta["arch"], "gfx1100")
        self.assertEqual(meta["version"], 100401)
        self.assertEqual(meta["total_shapes"], 117)

        b1 = tuner.parse_lt_best_line(
            "lt_best dtype=bf16 T=4096 N=2048 K=2048 ldy=2048 heuristic_index=4 solution_id=604 "
            "solution=foo kernel=bar algo_config_hex=00 required_workspace_bytes=0 "
            "algo_max_workspace_bytes=33554432 mean_ms=0.8120 speedup_vs_blas=4.5000x "
            "finite=true relative_l2=1e-6 max_abs=1e-4 padding_writes=0"
        )
        b2 = tuner.parse_lt_best_line(
            "lt_best dtype=f16 T=8192 N=8192 K=2048 ldy=8192 heuristic_index=4 solution_id=1277 "
            "solution=foo kernel=bar algo_config_hex=00 required_workspace_bytes=0 "
            "algo_max_workspace_bytes=33554432 mean_ms=2.1000 speedup_vs_blas=6.2000x "
            "finite=true relative_l2=1e-6 max_abs=1e-4 padding_writes=0"
        )
        b3 = tuner.parse_lt_best_line(
            "lt_best dtype=bf16 T=512 N=32 K=2048 ldy=64 heuristic_index=6 solution_id=605 "
            "mean_ms=0.0360 speedup_vs_blas=3.0000x"
        )
        self.assertIsNotNone(b1)
        self.assertIsNotNone(b2)
        self.assertIsNotNone(b3)
        summary = tuner.summarize_results([b1, b2, b3])
        self.assertAlmostEqual(summary["median_speedup"], 4.5)
        self.assertAlmostEqual(summary["max_speedup"], 6.2)
        self.assertEqual(summary["max_shape"]["solution_id"], 1277)

        # Shape-level lt_unsupported is parsed; per-candidate lt_unsupported (with heuristic_index) is ignored.
        self.assertIsNone(tuner.parse_lt_unsupported_line(
            "lt_unsupported dtype=f16 T=32 N=4096 K=16384 ldy=4096 heuristic_index=2 solution_id=1277 status=other(1)"
        ))
        u = tuner.parse_lt_unsupported_line(
            "lt_unsupported dtype=f16 T=32 N=4096 K=16384 ldy=4096 status=no_valid_heuristics heuristic_count=7"
        )
        self.assertIsNotNone(u)
        self.assertEqual(u["status"], "no_valid_heuristics")

    def test_merge_canonical_sort_and_end_to_end_fake_tuner(self):
        # A fake tuner that writes a raw table and prints meta + lt_best lines.
        fake_tuner, explicit = self._fake_tuner()
        self.assertTrue(fake_tuner.is_file())
        if os.name == "nt":
            # The .cmd wrapper starts cmd.exe, which needs the system environment this test clears.
            system_env = patch.dict(os.environ, self.system_env)
            system_env.start()
            self.addCleanup(system_env.stop)

        # First run: qwen38 -> creates cache table.
        with contextlib.redirect_stdout(io.StringIO()) as out1:
            rc1 = tuner.main([*explicit, "--preset", "qwen38"], root=self.root)
        self.assertEqual(rc1, 0)
        self.assertIn("median 4.00x, max 5.00x", out1.getvalue())

        dest = self.cache / "strata" / "hipblaslt" / "gfx1100-hipblaslt-100401.txt"
        self.assertTrue(dest.is_file())
        lines1 = dest.read_text(encoding="utf-8").splitlines()
        self.assertTrue(lines1[0].startswith("# generated by tools/tune_hipblaslt.py"))
        self.assertEqual(lines1[1], "STRATA_HIPBLASLT_TUNING_V1 gfx1100 100401")
        self.assertEqual(lines1[2:], [
            "bf16 2560 2560 2560 4096 604",
            "f16 1280 2560 1280 512 1277",
        ])

        # Second run: qwen4 with default --merge preserves untouched qwen38 row, replaces overlap, sorts canonically.
        with contextlib.redirect_stdout(io.StringIO()) as out2:
            rc2 = tuner.main([*explicit, "--preset", "qwen4"], root=self.root)
        self.assertEqual(rc2, 0)
        self.assertIn("preserved 1 existing", out2.getvalue())
        self.assertIn("median 5.00x, max 6.00x", out2.getvalue())

        lines2 = dest.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines2[1], "STRATA_HIPBLASLT_TUNING_V1 gfx1100 100401")
        self.assertEqual(lines2[2:], [
            "bf16 2048 2048 2048 4096 604",
            "bf16 2560 2560 2560 4096 604",
            "f16 1280 2560 1280 512 1278",
        ])

        # Third run: --no-merge drops the old qwen38 row.
        with contextlib.redirect_stdout(io.StringIO()):
            rc3 = tuner.main([*explicit, "--preset", "qwen4", "--no-merge"], root=self.root)
        self.assertEqual(rc3, 0)
        lines3 = dest.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines3[2:], [
            "bf16 2048 2048 2048 4096 604",
            "f16 1280 2560 1280 512 1278",
        ])


if __name__ == "__main__":
    unittest.main()
