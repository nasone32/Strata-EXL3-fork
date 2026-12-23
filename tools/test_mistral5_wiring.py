#!/usr/bin/env python3
"""CPU-only Mistral 5 launcher and packed-expert refusal checks."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_exl3 as run
import strata_experts as experts
from test_strata_experts import make_mimo_model, make_qwen_model


def make_mistral5_model(path: Path) -> None:
    """Just the metadata needed by launcher/config paths; no weights or GPU."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({
        "model_type": "mistral5",
        "mistral5_params": {},
        "hybrid_layer_pattern": [1],
    }), encoding="utf-8")
    (path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.layers.0.input_layernorm.weight": "model.safetensors"},
    }), encoding="utf-8")
    (path / "tekken.json").write_text("{}", encoding="utf-8")


class Mistral5Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = Path(self.tmp.name) / "mistral5 model"
        make_mistral5_model(self.model)


class Launcher(Mistral5Fixture):
    def setUp(self):
        super().setUp()
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        for name in ("detect_hip_arch", "detect_hipblaslt_version"):
            patcher = patch.object(run, name, return_value=None)
            patcher.start()
            self.addCleanup(patcher.stop)

    def config(self, *args):
        argv = ["--family", "mistral5", "--model-dir", str(self.model), "--dry-run", *args]
        return run.make_config(run.parser().parse_args(argv))

    def test_family_defaults(self):
        cfg = self.config()
        args = cfg["args"]
        for flag, value in (("--max-context", "65536"), ("--kv", "q8_0"), ("--draft", "mtp"),
                            ("--spec", "4"), ("--prefill", "512")):
            self.assertEqual(args[args.index(flag)+1], value)
        self.assertEqual(cfg["arch"], "mistral5")
        self.assertEqual(cfg["reasoning_effort"], "high")
        self.assertIs(cfg["reasoning_preserve"], True)
        self.assertIs(self.config("--reasoning-preserve", "off")["reasoning_preserve"], False)
        self.assertIs(self.config("--reasoning-preserve", "on")["reasoning_preserve"], True)
        self.assertEqual(cfg["sampling"], {
            "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005,
        })

    def test_hf_nemochonk_with_nested_text_config(self):
        cfg = {"model_type": "nemochonk", "text_config": {
            "model_type": "nemochonk_text", "hybrid_layer_pattern": "M-M-*E"}}
        (self.model / "config.json").write_text(json.dumps(cfg))
        self.assertTrue(run._is_mistral5(self.model))
        self.assertEqual(self.config()["arch"], "mistral5")

    def test_top_k_zero_help_and_explicit_forwarding(self):
        help_text = " ".join(run.parser().format_help().split())
        for phrase in (
            "true top-k off over the full vocabulary",
            "synchronous host full-sort",
            "device top_p=1 path uses full-vocabulary ordering",
            "Other families retain the shared engine's 0==64 compatibility",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, help_text)
        self.assertNotIn("true top-k off is not implemented", help_text)
        self.assertNotIn("current 64-candidate cap", help_text)

        for args in (("--top-k", "0"), ("--top-k=0",), ("--temperature", "0", "--top-k", "0")):
            with self.subTest(args=args):
                self.assertEqual(self.config(*args)["sampling"]["top_k"], 0)

    def test_other_families_keep_top_k_zero_refused(self):
        qwen = Path(self.tmp.name) / "qwen"
        make_qwen_model(qwen)
        (qwen / "tokenizer").mkdir()
        (qwen / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
        (qwen / "ngram_embedding.safetensors").touch()
        mimo = Path(self.tmp.name) / "mimo"
        make_mimo_model(mimo)
        (mimo / "tokenizer").mkdir()
        (mimo / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
        for family, model in (("qwen", qwen), ("mimo", mimo)):
            with self.subTest(family=family), self.assertRaisesRegex(experts.Refused, r"1\.\.64"):
                run.make_config(run.parser().parse_args([
                    "--family", family, "--model-dir", str(model), "--dry-run", "--top-k", "0",
                ]))

    def test_qwen_cpu_residency_and_graph_env_are_not_applied(self):
        inherited = {
            "STRATA_EXL3_RESIDENT": "peer",
            "STRATA_EXL3_CPU_TIER": "1",
            "STRATA_EXL3_CPU_THREADS": "7",
            "STRATA_AUX_CPUS": "auto",
            "STRATA_EXL3_AR_GRAPH": "1",
        }
        with patch.dict(os.environ, inherited, clear=False):
            env = self.config()["env"]
        for key in inherited:
            with self.subTest(key=key):
                self.assertNotIn(key, env)

    def test_deliberate_prefill_hipblaslt_tuning_is_preserved(self):
        with patch.object(run, "resolve_hipblaslt_tuning", return_value="/tmp/opencode/mistral5-tuning.txt") as resolve:
            cfg = self.config("--hipblaslt-tuning", "auto")
        self.assertEqual(cfg["env"].get("STRATA_HIPBLASLT_TUNING"), "/tmp/opencode/mistral5-tuning.txt")
        self.assertEqual(resolve.call_args.args[1], [0])

    def test_reserve_defaults_remain_unmeasured_launcher_policy(self):
        primary = self.config()["args"]
        self.assertEqual(primary[primary.index("--reserve") + 1], "2048")
        peer = self.config("--peer-device", "1")["args"]
        self.assertEqual(peer[peer.index("--peer-reserve-mib") + 1], "4096")

    def test_ep_borrow(self):
        key = "STRATA_M5_EP_BORROW"
        self.assertNotIn(key, self.config("--peer-device", "1")["env"])
        with patch.dict(os.environ, {key: "1"}):
            for mode, value in (("on", "1"), ("off", "0")):
                cfg = self.config("--peer-device", "1", "--peer-prefill-borrow", mode)
                self.assertEqual(cfg["env"][key], value)
        with self.assertRaisesRegex(experts.Refused, "peer-device"):
            self.config("--peer-prefill-borrow", "on")

    def test_multi_gpu_diagnostic_points_to_peer(self):
        with self.assertRaises(experts.Refused) as caught:
            self.config("--gpu", "0,1")
        message = str(caught.exception)
        self.assertNotIn("--layer-split", message)
        self.assertIn("--peer-device 1", message)

    def test_flag_precedence_and_aliases(self):
        with patch.dict(os.environ, {"STRATA_M5_KV_Q8": "0", "STRATA_M5_MTP": "0"}):
            legacy = self.config()["args"]
            self.assertEqual(legacy[legacy.index("--kv")+1], "fp32")
            self.assertEqual(legacy[legacy.index("--draft")+1], "suffix")
            args = self.config("--kv=q8", "--draft=mtp", "--prefill", "auto", "--batch", "3",
                               "--prompt-cache", "0", "--prompt-cache-every", "128")["args"]
        for flag, value in (("--kv", "q8_0"), ("--draft", "mtp"), ("--prefill", "512"),
                            ("--parallel", "3"), ("--prompt-cache", "0"), ("--prompt-cache-every", "128")):
            self.assertEqual(args.count(flag), 1)
            self.assertEqual(args[args.index(flag)+1], value)

    def test_nemo_incompatible_flags(self):
        for flags, hint in (
            (["--kv", "fp32", "--kv-resident", "1024"], "--kv q8_0"),
            (["--kv", "fp16"], "--kv fp32"),
            (["--draft", "dflash2"], "--draft mtp"),
            (["--dflash2-dir=fake"], "--draft mtp"),
            (["--decensor-strength", "1.0"], "omit"),
            (["--prefill", "8193"], "1..8192"),
            (["--max-context", "0"], "256"),
            (["--spec", "8"], "0..7"),
            (["--parallel", "5", "--batch-mtp"], "1..4"),
            (["--draft", "suffix", "--parallel", "2", "--batch-mtp"], "--draft mtp"),
            (["--kv-resident", "255"], "256"),
            (["--peer-device", "1", "--peer-p2p", "off"], "--peer-p2p auto"),
        ):
            with self.subTest(flags=flags), self.assertRaises(experts.Refused) as err:
                self.config(*flags)
            self.assertIn(hint, str(err.exception))

    def test_vision_peer_uses_physical_device(self):
        cfg = self.config("--gpu", "3,2", "--peer-device", "1", "--vision", "peer", "--mmproj", "test.gguf")
        self.assertEqual(str(cfg["vision"]["cuda_device"]), "2")

    def test_checkpoint_reasoning_default_is_used(self):
        (self.model / "tekken.json").write_text(json.dumps({
            "model_settings_builder": {"reasoning_effort": {"default": "max"}},
        }), encoding="utf-8")
        self.assertEqual(self.config()["reasoning_effort"], "max")

    def test_explicit_sampling_and_effort_win(self):
        cfg = self.config("--temperature", "0.7", "--top-p", "0.8", "--top-k", "32",
                          "--min-p", "0.02", "--reasoning-effort", "max")
        self.assertEqual(cfg["reasoning_effort"], "max")
        self.assertEqual(cfg["sampling"], {
            "temperature": 0.7, "top_p": 0.8, "top_k": 32, "min_p": 0.02,
        })
        greedy = self.config("--temperature", "0")
        self.assertEqual(greedy["sampling"], {"temperature": 0.0})
        off = self.config("--top-k", "0", "--min-p", "0")
        self.assertEqual(off["sampling"]["top_k"], 0)
        self.assertEqual(off["sampling"]["min_p"], 0.0)

    def test_peer_reserve_aliases_and_p2p_are_forwarded(self):
        for alias in ("--peer-reserve", "--peer-reserve-mib"):
            with self.subTest(alias=alias):
                args = self.config("--peer-device", "1", alias, "1234", "--peer-p2p", "on")["args"]
                self.assertEqual(args[args.index("--peer-reserve-mib") + 1], "1234")
                self.assertEqual(args[args.index("--peer-p2p") + 1], "on")
                self.assertNotIn("--peer-slots", args)
        args = self.config("--peer-device", "1", "--enable-p2p")["args"]
        self.assertEqual(args[args.index("--peer-p2p") + 1], "auto")

    def test_kv_resident_is_forwarded(self):
        args = self.config("--kv-resident", "131072")["args"]
        self.assertEqual(args[args.index("--kv-resident") + 1], "131072")

    def test_cold_experts(self):
        args = self.config("--cpu-experts", "2", "--cpu-threads", "12")["args"]
        for key, value in (("--cpu", "on"), ("--cpu-experts", "2"), ("--cpu-threads", "12")):
            self.assertEqual(args[args.index(key)+1], value)
        for bad in (("--cpu-experts", "0"), ("--cpu-threads", "257"),
                    ("--cpu", "off", "--cpu-experts", "1")):
            with self.assertRaises(experts.Refused):
                self.config(*bad)

    def test_unsupported_qwen_and_pack_flags_are_refused(self):
        cases = (
            ("--experts", "8"),
            ("--experts", "legacy.strata-experts.json"),
            ("--repack-in-memory",),
            ("--spec-min-p", "0.5"),
            ("--ple-io", "direct"),
            ("--resident", "all"),
            ("--aux-cpus", "off"),
            ("--no-repack-in-memory",),
        )
        for args in cases:
            with self.subTest(args=args), self.assertRaisesRegex(experts.Refused, "not supported"):
                self.config(*args)

    def test_sampling_range_checks(self):
        for args in (("--top-k", "-1"), ("--top-k", "65"),
                     ("--min-p", "-0.1"), ("--min-p", "1.1"),
                     ("--reasoning-effort", "medium"), ("--reasoning-effort", "xhigh")):
            with self.subTest(args=args), self.assertRaises(experts.Refused):
                self.config(*args)


class ExpertTools(Mistral5Fixture):
    def test_generic_prefix_path_refuses_mistral5_layout(self):
        weight_map = experts.read_weight_map(str(self.model))
        family, geometry = experts.detect_family(str(self.model), weight_map)
        self.assertEqual(family, "mistral5")
        with self.assertRaisesRegex(experts.Refused, "two-projection mul24"):
            experts.expert_prefixes(family, geometry)

    def test_mistral_descriptor_is_refused_before_env_lookup(self):
        descriptor = Path(self.tmp.name) / "mistral.strata-experts.json"
        fingerprint = "0" * 16
        descriptor.write_text(json.dumps({
            "schema": experts.SCHEMA, "schema_version": experts.SCHEMA_VERSION, "family": "mistral5",
            "created_utc": "2026-12-18T00:00:00Z", "tool": experts.TOOL,
            "model_dir": str(self.model), "model_dir_canonical": str(self.model),
            "cache_root": self.tmp.name, "generation": fingerprint, "fingerprint": fingerprint,
            "record_count": 3, "payload_bytes": 256, "expected_payload_bytes": 256,
            "expert_prefixes": 1, "moe_layers": 1, "experts_per_layer": 1,
            "source": {"index_bytes": 0, "index_mtime_ns": 0, "shards": ["model.safetensors"]},
            "engine_env": {"STRATA_MISTRAL5_BAND8": "1",
                           "STRATA_EXL3_BAND8_CACHE": self.tmp.name},
        }), encoding="utf-8")
        with self.assertRaisesRegex(experts.Refused, "unsupported"):
            experts.load_descriptor(str(descriptor))

    def test_repack_and_memory_repack_exit_cleanly(self):
        output = Path(self.tmp.name) / "mistral.strata-experts.json"
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = experts.main(["repack", "--model", str(self.model), "--output", str(output), "--dry-run"])
        self.assertEqual(rc, 2)
        self.assertIn("two-projection mul24", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())
        self.assertFalse(output.exists())

        config = Path(self.tmp.name) / "config.json"
        config.write_text(json.dumps({"args": ["--exl3", str(self.model)], "env": {}}), encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = experts.main(["launch", "--config", str(config), "--repack-in-memory", "--dry-run"])
        self.assertEqual(rc, 2)
        self.assertIn("two-projection mul24", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_config_emits_mistral5_arch(self):
        output = Path(self.tmp.name) / "server.json"
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            rc = experts.main(["config", "--model", str(self.model), "--tokenizer", str(self.model),
                               "--output", str(output)])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["arch"], "mistral5")


if __name__ == "__main__":
    unittest.main()
