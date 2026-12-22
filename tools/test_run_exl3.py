"""Portable launcher checks: synthetic model headers, no GPU or downloads."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_exl3 as run
from test_strata_experts import make_qwen_model, make_mimo_model


class Launch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = Path(self.tmp.name) / "model with spaces"
        make_qwen_model(self.model)
        (self.model / "tokenizer").mkdir()
        (self.model / "tokenizer/vocab.json").write_text('{}')
        (self.model / "ngram_embedding.safetensors").touch()
        self.env = patch.dict(os.environ, {"USERPROFILE": self.tmp.name}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self._arch_patch = patch.object(run, "detect_hip_arch", return_value=None)
        self._ver_patch = patch.object(run, "detect_hipblaslt_version", return_value=None)
        self._arch_patch.start()
        self._ver_patch.start()
        self.addCleanup(self._arch_patch.stop)
        self.addCleanup(self._ver_patch.stop)

    def config(self, *args):
        return run.make_config(run.parser().parse_args(["--model-dir", str(self.model), *args]))

    @unittest.skipUnless(os.name == "nt", "Windows executable and drive-letter paths")
    def test_windows_engine_and_rocm_paths(self):
        root = Path(self.tmp.name)
        default = root / "build-hip-exl3" / "strata.exe"
        qwen4 = root / "build-qwen4-exl3-hip" / "strata.exe"
        for exe in (default, qwen4):
            exe.parent.mkdir()
            exe.touch()
        with patch.object(run, "ROOT", root):
            self.assertEqual(Path(run._default_engine_bin()), default)
            self.assertEqual(Path(run._default_engine_bin(qwen4_moe=True)), qwen4)
        sdk = root / "rocm"
        (sdk / "bin").mkdir(parents=True)
        with patch.dict(os.environ, {"HIP_PATH": str(sdk)}):
            self.assertEqual(run._default_rocm_lib_dirs(), [str(sdk / "bin")])
        library_dirs = [str(sdk / "bin"), str(default.parent)]
        with patch.dict(os.environ, {"STRATA_ROCM_LIB": os.pathsep.join(library_dirs)}):
            self.assertEqual(run._default_rocm_lib_dirs(), library_dirs)

    def test_native_single_gpu_defaults(self):
        c = self.config()
        self.assertEqual(c['gpu'], [0])
        self.assertEqual(c['env']['STRATA_EXL3_CPU_TIER'], '1')
        self.assertEqual(c['env']['STRATA_EXL3_RESIDENT'], 'all')
        if os.name == 'posix' and os.uname().sysname == 'Linux':
            self.assertEqual(c['env']['GPU_PINNED_MIN_XFER_SIZE'], '1048576')
            self.assertEqual(c['env']['HSA_USERPTR_FOR_PAGED_MEM'], '0')
        self.assertNotIn('STRATA_QWEN_BAND8', c['env'])
        self.assertNotIn('STRATA_EXL3_RDNA', c['env'])
        self.assertNotIn('STRATA_EXL3_PEER_DEVICE_OUT', c['env'])
        self.assertNotIn('STRATA_EXL3_PEER_PREFILL_BORROW', c['env'])
        self.assertEqual(c['args'][c['args'].index('--prefill') + 1], '8192')

    def test_experts_count_single_gpu(self):
        """--experts 16 on one GPU: the engine gets the count and the launcher sees NO packed descriptor, so the
        in-RAM Band-8 / Avx2Swz2 autodetect still runs."""
        with patch.object(run.experts, 'probe_avx512bw', return_value=False), \
                patch.object(run.experts, 'probe_avx2', return_value=True):
            c = self.config('--experts', '16')
            self.assertEqual(c['args'][c['args'].index('--experts') + 1], '16')
            self.assertEqual(c['gpu'], [0])
            self.assertEqual(c['env']['STRATA_QWEN_AVX2_SWZ2'], 'memory')
            self.assertEqual(c['env']['STRATA_EXL3_RESIDENT'], 'all')
        with patch.object(run.experts, 'probe_avx512bw', return_value=True):
            c = self.config('--experts', '8')
            self.assertEqual(c['args'][c['args'].index('--experts') + 1], '8')
            self.assertNotIn('STRATA_QWEN_AVX2_SWZ2', c['env'])
        with patch.object(run.experts, 'probe_gfx11', return_value=True), \
                patch.object(run.experts, 'probe_avx512bw', return_value=True):
            c = self.config('--experts', '16', '--repack-in-memory')
            self.assertEqual(c['args'][c['args'].index('--experts') + 1], '16')
        with patch.dict(os.environ, {'STRATA_EXPERTS': '16'}):
            c = run.make_config(run.parser().parse_args(["--model-dir", str(self.model)]))
            self.assertEqual(c['args'][c['args'].index('--experts') + 1], '16')
        self.assertNotIn('--experts', self.config()['args'])

    def test_experts_count_two_gpus(self):
        """--experts 16 with main + peer: both reach the engine, and the packed-expert refusal for two GPUs
        (a legacy descriptor) does not fire."""
        for extra in ((), ('--peer-p2p', 'auto'), ('--resident', 'peer'), ('--spec', '4')):
            with self.subTest(extra=extra):
                c = self.config('--gpu', '0,1', '--peer-device', '1', '--experts', '16', *extra)
                self.assertEqual(c['gpu'], [0, 1])
                self.assertEqual(c['args'][c['args'].index('--experts') + 1], '16')
                self.assertEqual(c['args'][c['args'].index('--peer-device') + 1], '1')

    def test_experts_count_refused(self):
        for bad in ('0', '-1', '33', '64'):
            with self.subTest(bad=bad), self.assertRaisesRegex(run.experts.Refused, r'1\.\.32'):
                self.config('--experts', bad)

    def test_experts_legacy_descriptor_path(self):
        """A non-integer --experts is still the legacy .strata-experts.json descriptor: it is NOT sent to the
        engine as a count and stays on the namespace for strata_experts.cmd_launch to validate."""
        path = "/mnt/bigssd/qwen4-35b.strata-experts.json"
        a = run.parser().parse_args(["--model-dir", str(self.model), "--experts", path, "--peer-device", "1"])
        self.assertEqual(run.make_config(a), run.make_config(a))
        self.assertEqual(a.experts, path)
        self.assertNotIn('--experts', run.make_config(a)['args'])
        self.assertEqual(run.experts_count(a), None)
        self.assertEqual(a.experts, path)

    def test_experts_count_is_qwen_only(self):
        mimo = Path(self.tmp.name) / "mimo"
        make_mimo_model(mimo)
        (mimo / "tokenizer").mkdir()
        (mimo / "tokenizer/vocab.json").write_text('{}')
        with self.assertRaisesRegex(run.experts.Refused, 'only supported on --family qwen'):
            run.make_config(run.parser().parse_args(
                ["--model-dir", str(mimo), "--family", "mimo", "--experts", "8"]))

    def test_token_alpha_flags_and_env(self):
        c_default = self.config()
        self.assertNotIn('--token-alpha', c_default['args'])
        self.assertNotIn('--no-token-alpha', c_default['args'])

        for flag in ('--token-alpha', '--moe-token-alpha'):
            with self.subTest(flag=flag):
                c = self.config('--experts', '16', flag)
                self.assertEqual(c['gpu'], [0])
                self.assertEqual(c['args'][c['args'].index('--experts') + 1], '16')
                self.assertIn('--token-alpha', c['args'])
                self.assertNotIn('--no-token-alpha', c['args'])

        for flag in ('--token-alpha', '--moe-token-alpha'):
            for extra in ((), ('--peer-p2p', 'auto'), ('--resident', 'peer'), ('--spec', '4')):
                with self.subTest(flag=flag, extra=extra):
                    c = self.config('--gpu', '0,1', '--peer-device', '1', '--experts', '16', flag, *extra)
                    self.assertEqual(c['gpu'], [0, 1])
                    self.assertEqual(c['args'][c['args'].index('--experts') + 1], '16')
                    self.assertEqual(c['args'][c['args'].index('--peer-device') + 1], '1')
                    self.assertIn('--token-alpha', c['args'])
                    self.assertNotIn('--no-token-alpha', c['args'])

        for val in ('1', 'true', 'TRUE', 'on', 'yes'):
            with self.subTest(env=val), patch.dict(os.environ, {'STRATA_MOE_TOKEN_ALPHA': val}):
                c = self.config('--experts', '16')
                self.assertIn('--token-alpha', c['args'])
                self.assertNotIn('--no-token-alpha', c['args'])

        with patch.dict(os.environ, {'STRATA_MOE_TOKEN_ALPHA': '0'}):
            c = self.config('--experts', '16')
            self.assertNotIn('--token-alpha', c['args'])
            self.assertNotIn('--no-token-alpha', c['args'])
        for val in ('false', 'off', 'no'):
            with self.subTest(env=val), patch.dict(os.environ, {'STRATA_MOE_TOKEN_ALPHA': val}):
                c = self.config('--experts', '16')
                self.assertNotIn('--token-alpha', c['args'])
                self.assertIn('--no-token-alpha', c['args'])

        with patch.dict(os.environ, {'STRATA_MOE_TOKEN_ALPHA': 'maybe'}):
            with self.assertRaisesRegex(run.experts.Refused, 'STRATA_MOE_TOKEN_ALPHA'):
                self.config()

        for flag in ('--no-token-alpha', '--no-moe-token-alpha'):
            with self.subTest(disable_flag=flag), patch.dict(os.environ, {'STRATA_MOE_TOKEN_ALPHA': '1'}):
                c = self.config('--experts', '16', flag)
                self.assertNotIn('--token-alpha', c['args'])
                self.assertIn('--no-token-alpha', c['args'])

        c_no = self.config('--no-token-alpha')
        self.assertNotIn('--token-alpha', c_no['args'])
        self.assertNotIn('--no-token-alpha', c_no['args'])

    def test_token_alpha_is_qwen_only(self):
        mimo = Path(self.tmp.name) / "mimo"
        make_mimo_model(mimo)
        (mimo / "tokenizer").mkdir()
        (mimo / "tokenizer/vocab.json").write_text('{}')
        for flag in ('--token-alpha', '--moe-token-alpha'):
            with self.subTest(flag=flag), self.assertRaisesRegex(run.experts.Refused, 'only supported on --family qwen'):
                run.make_config(run.parser().parse_args(
                    ["--model-dir", str(mimo), "--family", "mimo", flag]))
        with patch.dict(os.environ, {'STRATA_MOE_TOKEN_ALPHA': '1'}):
            with self.assertRaisesRegex(run.experts.Refused, 'only supported on --family qwen'):
                run.make_config(run.parser().parse_args(
                    ["--model-dir", str(mimo), "--family", "mimo"]))
            c = run.make_config(run.parser().parse_args(
                ["--model-dir", str(mimo), "--family", "mimo", "--no-token-alpha"]))
            self.assertNotIn('--token-alpha', c['args'])
            self.assertNotIn('--no-token-alpha', c['args'])

    def test_peer_defaults(self):
        with patch.object(run.experts, 'probe_avx512bw', return_value=True):
            c = self.config('--peer-device', '1')
        self.assertEqual(c['gpu'], [0, 1])
        self.assertEqual(c['env']['STRATA_EXL3_CPU_TIER'], '1')
        self.assertEqual(c['env']['STRATA_EXL3_P2P_CPU_SINGLETONS'], '4')
        self.assertIn('--peer-device', c['args'])
        self.assertNotIn('--peer-p2p', c['args'])
        self.assertEqual(c['args'][c['args'].index('--peer-slots') + 1], '65535')
        for flag, expected in (('--enable-p2p', 'auto'), ('--peer-p2p', 'off'), ('--peer-p2p', 'on')):
            args = [flag] if flag == '--enable-p2p' else [flag, expected]
            p = self.config('--peer-device', '1', *args)['args']
            self.assertEqual(p[p.index('--peer-p2p') + 1], expected)

    def test_peer_cpu_assistance(self):
        tier, quota = 'STRATA_EXL3_CPU_TIER', 'STRATA_EXL3_P2P_CPU_SINGLETONS'
        def peer(*opts):
            return self.config('--peer-device', '1', *opts)['env']
        with patch.object(run.experts, 'probe_avx512bw', return_value=True):
            for opts in (('--cpu', 'off'), ('--parallel', '2'), ('--peer-p2p', 'off'),
                         ('--resident', 'peer'), ('--resident', '0'), ('--peer-prefill-pipe',)):
                with self.subTest(opts=opts):
                    env = peer(*opts)
                    self.assertEqual(env[tier], '0')
                    self.assertNotIn(quota, env)
            for key, value in ((tier, '0'), (quota, '0'), ('STRATA_EXL3_PEER_DEVICE_OUT', '1'),
                               ('STRATA_EXL3_PEER_P2P', 'off'), ('STRATA_EXL3_P2P_INLINE_HITS', '0')):
                with patch.dict(os.environ, {key: value}):
                    self.assertEqual(peer()[tier], '0')
            with patch.dict(os.environ, {quota: '2'}):
                self.assertEqual(peer()[quota], '2')
                self.assertEqual(peer('--cpu', 'off')[tier], '0')
            with patch.object(run, '_is_qwen4_moe', return_value=True):
                self.assertEqual(peer('--spec', '1')[tier], '0')
        for isa in (False, None):
            with patch.object(run.experts, 'probe_avx512bw', return_value=isa):
                self.assertEqual(peer()[tier], '0')
                self.assertEqual(peer('--cpu', 'on')[quota], '4')

    def test_peer_balance(self):
        self.assertNotIn('--peer-balance', self.config('--peer-device', '1')['args'])
        for value in ('auto', 'on', 'off', '1', '30', '75'):
            args = self.config('--peer-device', '1', '--peer-balance', value)['args']
            self.assertEqual(args[args.index('--peer-balance') + 1], value)
        for value in ('0', '76', '0.5', 'fast'):
            with self.assertRaisesRegex(run.experts.Refused, 'peer-balance'):
                self.config('--peer-device', '1', '--peer-balance', value)
        with self.assertRaisesRegex(run.experts.Refused, 'peer-device'):
            self.config('--peer-balance', 'on')

    def test_engine_log_is_opt_in(self):
        path = Path(self.tmp.name) / "engine diagnostics.log"
        self.assertNotIn("log", self.config())
        self.assertEqual(self.config("--engine-log", str(path))["log"], str(path.resolve()))
        self.assertFalse(path.exists())

    def test_prompt_checkpoints_are_opt_in(self):
        args = self.config()['args']
        self.assertNotIn('--prompt-cache', args)
        self.assertNotIn('--prompt-cache-every', args)
        args = self.config('--prompt-cache', '12', '--prompt-cache-every', '8192')['args']
        self.assertEqual(args[args.index('--prompt-cache') + 1], '12')
        self.assertEqual(args[args.index('--prompt-cache-every') + 1], '8192')
        for flag in ('--prompt-cache', '--prompt-cache-every'):
            with self.subTest(flag=flag):
                args = self.config(flag, '0')['args']
                self.assertEqual(args[args.index(flag) + 1], '0')
                with self.assertRaisesRegex(run.experts.Refused, 'non-negative'):
                    self.config(flag, '-1')

    def test_model_name_is_opt_in(self):
        self.assertNotIn("model_name", self.config())
        model_name = "qwen3.8-flash-next-exl3-4bpw"
        self.assertEqual(self.config("--model-name", model_name)["model_name"], model_name)

    def test_vision_placement(self):
        self.assertNotIn("vision", self.config())
        with self.assertRaisesRegex(run.experts.Refused, "no vision weights"):
            self.config("--vision", "cpu")
        (self.model / "vision_k6.safetensors").touch()
        for mode, device in (("cpu", None), ("gpu", 1), ("peer", 0), ("yes", 1)):
            with self.subTest(mode=mode):
                cfg = self.config("--gpu", "1,0", "--peer-device", "1", "--vision", mode,
                                  "--vision-tokens", "144", "--reserve", "512", "--peer-reserve", "1700")
                self.assertIn("--vision", cfg["args"])
                self.assertEqual(cfg["vision"]["gpu"], device is not None)
                self.assertEqual(cfg["vision"].get("cuda_device"), device)
                self.assertEqual(cfg["vision"]["max_tokens"], 144)
                self.assertEqual(cfg["env"]["HIP_VISIBLE_DEVICES"], "1,0")
                args = cfg["args"]
                self.assertEqual(args[args.index("--vram-reserve-mib") + 1], "512")
                self.assertEqual(args[args.index("--peer-reserve-mib") + 1], "1700")
        with self.assertRaisesRegex(run.experts.Refused, "requires --peer-device"):
            self.config("--vision", "peer")
        cfg = self.config("--vision", "peer", "--peer-device", "1", "--parallel", "4")
        self.assertIn("--vision", cfg["args"])
        self.assertEqual(cfg["parallel"], 4)

    def test_qsa_indexer_option(self):
        self.assertNotIn("--qsa-indexer", self.config()["args"])
        args = self.config("--qsa-indexer", "4096")["args"]
        self.assertEqual(args[args.index("--qsa-indexer") + 1], "4096")
        for bad in ("0", "2047", "32768"):
            with self.subTest(bad=bad), self.assertRaises(run.experts.Refused):
                self.config("--qsa-indexer", bad)

    def test_kv_q8_0_is_passed_through(self):
        default = self.config()["args"]
        self.assertEqual(default[default.index("--kv") + 1], "q8_0")
        plain = self.config("--kv", "int8")["args"]
        self.assertEqual(plain[plain.index("--kv") + 1], "int8")
        for asked in ("q8_0", "q8"):
            with self.subTest(asked=asked):
                args = self.config("--kv", asked)["args"]
                self.assertEqual(args[args.index("--kv") + 1], "q8_0")
                self.assertEqual(args.count("--kv"), 1)
        for raw in ("fp16", "q4_0", "k8v4"):
            with self.subTest(raw=raw):
                args = self.config("--kv", raw)["args"]
                self.assertEqual(args[args.index("--kv") + 1], raw)

    def test_cpu_and_affinity(self):
        c = self.config('--peer-device', '1', '--cpu', 'on', '--cpu-threads', '3', '--aux-cpus', 'off')
        self.assertEqual(c['env']['STRATA_EXL3_CPU_THREADS'], '3')
        self.assertEqual(c['env']['STRATA_AUX_CPUS'], 'off')
        self.assertEqual(c['env']['STRATA_EXL3_CPU_HYBRID_PEER'], '1')

    def test_cpu_isa_autodetect(self):
        with patch.object(run.experts, 'probe_avx512bw', return_value=True):
            bw = self.config()['env']
        self.assertEqual(bw['STRATA_EXL3_CPU_SWIZZLE'], '0')
        self.assertEqual(bw['STRATA_EXL3_CPU_CACHE_MIB'], '0')
        self.assertEqual(bw['STRATA_EXL3_CPU_HYBRID'], '3')
        with patch.object(run.experts, 'probe_avx512bw', return_value=False):
            avx2 = self.config()['env']
        self.assertEqual(avx2['STRATA_EXL3_CPU_SWIZZLE'], '0')
        self.assertEqual(avx2['STRATA_EXL3_CPU_CACHE_MIB'], '0')
        self.assertEqual(avx2['STRATA_EXL3_CPU_HYBRID'], '2')

    def test_avx2_swz2_autodetect(self):
        """The AVX2 (no AVX-512BW) host's in-arena Avx2Swz2 repack: auto only for the 1-GPU
        --cpu --resident all shape, an inherited =0 wins, =1 forces it on any ISA."""
        def probes(isa512, isa2):
            return (patch.object(run.experts, 'probe_avx512bw', return_value=isa512),
                    patch.object(run.experts, 'probe_avx2', return_value=isa2))

        for isa512, isa2, want in ((True, True, None), (False, True, 'memory'), (False, False, None),
                                   (False, None, None), (None, True, None)):
            with self.subTest(avx512bw=isa512, avx2=isa2):
                p512, p2 = probes(isa512, isa2)
                with p512, p2:
                    c = self.config('--cpu', 'on')
                if want is None:
                    self.assertNotIn('STRATA_QWEN_AVX2_SWZ2', c['env'])
                else:
                    self.assertEqual(c['env']['STRATA_QWEN_AVX2_SWZ2'], 'memory')
                    self.assertNotIn('STRATA_QWEN_BAND8', c['env'])
                    self.assertEqual(c['env']['STRATA_EXL3_CPU_CACHE_MIB'], '0')
                    self.assertEqual(c['env']['STRATA_EXL3_CPU_SWIZZLE'], '0')
        p512, p2 = probes(False, True)
        with p512, p2:
            for opts in (('--cpu', 'off'), ('--resident', '0'), ('--peer-device', '1')):
                with self.subTest(opts=opts):
                    self.assertNotIn('STRATA_QWEN_AVX2_SWZ2', self.config(*opts)['env'])
            with patch.dict(os.environ, {'STRATA_QWEN_AVX2_SWZ2': '0'}):
                self.assertEqual(self.config()['env']['STRATA_QWEN_AVX2_SWZ2'], '0')
            self.assertEqual(self.config('--no-repack-in-memory')['env']['STRATA_QWEN_AVX2_SWZ2'], '0')
            with patch.dict(os.environ, {'STRATA_EXL3_CPU_TIER': '0'}):
                self.assertNotIn('STRATA_QWEN_AVX2_SWZ2', self.config()['env'])
        with patch.object(run.experts, 'probe_avx512bw', return_value=True):
            with patch.dict(os.environ, {'STRATA_QWEN_AVX2_SWZ2': '1'}):
                self.assertEqual(self.config()['env']['STRATA_QWEN_AVX2_SWZ2'], '1')
            for key, value in (('STRATA_QWEN_BAND8', 'memory'), ('STRATA_QWEN_AVX2_SWZ2', 'memory')):
                with self.subTest(key=key), patch.dict(os.environ, {key: value}):
                    with self.assertRaises(run.experts.Refused):
                        self.config('--resident', 'peer', '--peer-device', '1')

    def test_explicit_zero(self):
        with patch.dict(os.environ, {'STRATA_EXL3_CPU_TIER': '0', 'STRATA_EXL3_RESIDENT': '0'}):
            c = self.config()
            self.assertEqual(c['env']['STRATA_EXL3_CPU_TIER'], '0')
            self.assertEqual(c['env']['STRATA_EXL3_RESIDENT'], '0')
            self.assertEqual(self.config('--cpu', 'on')['env']['STRATA_EXL3_CPU_TIER'], '1')

    def test_qwen_peer_residency(self):
        c = self.config('--resident', 'peer', '--peer-device', '1', '--cpu', 'on')
        self.assertEqual(c['env']['STRATA_EXL3_RESIDENT'], 'peer')
        self.assertNotIn('STRATA_EXL3_CPU_HYBRID_PEER', c['env'])
        with self.assertRaisesRegex(run.experts.Refused, 'requires --peer-device'):
            self.config('--resident', 'peer')
        for key, value in [('STRATA_QWEN_BAND8', 'memory'),
                           ('STRATA_EXL3_PEER_PREFILL', '0'),
                           ('STRATA_EXL3_CPU_HYBRID_PEER', '1')]:
            with self.subTest(key=key), patch.dict(os.environ, {key: value}):
                with self.assertRaises(run.experts.Refused):
                    self.config('--resident', 'peer', '--peer-device', '1')

    def test_qwen_16k_peer_profile(self):
        with patch.dict(os.environ, {'STRATA_GDN_PP': '0'}):
            c = self.config('--qwen-16k-peer', '--peer-device', '1', '--resident', 'peer')
        self.assertEqual(dict(zip(c['args'][::2], c['args'][1::2]))['--peer-slots'], '7200')
        self.assertEqual(c['args'][c['args'].index('--prefill') + 1], '16384')
        self.assertEqual(c['env']['STRATA_EXL3_PEER_PREFILL_BORROW'], '0')
        self.assertNotIn('STRATA_GDN_PP', c['env'])
        full = self.config('--qwen-16k-peer', '--peer-device', '1')['env']
        self.assertEqual(full['STRATA_EXL3_RESIDENT'], 'all')
        self.assertEqual(full['STRATA_EXL3_PEER_PREFILL_BORROW'], '400')
        with patch.dict(os.environ, {'STRATA_EXL3_PEER_PREFILL_BORROW': '400'}):
            low = self.config('--resident', 'peer', '--peer-device', '1')['env']
        self.assertEqual(low['STRATA_EXL3_PEER_PREFILL_BORROW'], '0')
        with self.assertRaises(run.experts.Refused):
            self.config('--qwen-16k-peer')
        with self.assertRaises(run.experts.Refused):
            self.config('--qwen-16k-peer', '--peer-device', '1', '--prefill', '8192')

    def test_topology_refused(self):
        for opts in [('--gpu', '0,1'), ('--gpu', '0', '--peer-device', '1'), ('--gpu', '0,0')]:
            with self.subTest(opts=opts), self.assertRaises(run.experts.Refused):
                self.config(*opts)

    def test_remote_requires_key(self):
        with self.assertRaisesRegex(run.experts.Refused, '--api-key'):
            self.config('--host', '0.0.0.0')
        self.config('--host', '0.0.0.0', '--api-key', 'test-only')

    def test_dry_run_no_engine_needed(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(run.main(['--model-dir', str(self.model), '--dry-run']), 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload['config']['gpu'], [0])
        self.assertIn('8085', payload['command'])

    def test_missing_tokenizer_refused(self):
        (self.model / 'tokenizer/vocab.json').unlink()
        with self.assertRaisesRegex(run.experts.Refused, 'tokenizer'):
            self.config()

    def test_qwen4_35b_defaults_and_flags(self):
        q4 = Path(self.tmp.name) / 'qwen4-35b'
        make_qwen_model(q4)
        (q4 / 'config.json').write_text(json.dumps({'model_type': 'qwen4_moe'}))
        idx_json = json.loads((q4 / 'model.safetensors.index.json').read_text())
        idx_json['weight_map']['mtp.layers.0.mlp.experts.0.gate_proj.trellis'] = 'model-00001-of-00001.safetensors'
        (q4 / 'model.safetensors.index.json').write_text(json.dumps(idx_json))
        (q4 / 'tokenizer').mkdir()
        (q4 / 'tokenizer/vocab.json').write_text('{}')
        (q4 / 'ngram_embedding.safetensors').touch()

        c = run.make_config(run.parser().parse_args(['--model-dir', str(q4), '--dry-run']))
        self.assertEqual(c['model_name'], 'qwen4-35b-a3b')
        self.assertEqual(c['args'][c['args'].index('--spec') + 1], '3')
        self.assertEqual(c['args'][c['args'].index('--mtp') + 1], str(q4 / 'mtp-rt'))
        self.assertEqual(c['args'][c['args'].index('--ple-io') + 1], 'direct')
        self.assertTrue(c.get('reasoning_close_retry'))
        self.assertTrue(c.get('tool_call_recovery'))
        self.assertIn('expert-profile-qwen4-35b.bin', c['args'][c['args'].index('--expert-profile') + 1])

        custom_name = run.make_config(run.parser().parse_args(
            ['--model-dir', str(q4), '--dry-run', '--model-name', 'my-qwen4']))
        self.assertEqual(custom_name['model_name'], 'my-qwen4')

        tuned = run.make_config(run.parser().parse_args(
            ['--model-dir', str(q4), '--dry-run', '--spec', '4', '--kv', 'q8_0', '--kv-resident', '65536']))['args']
        self.assertEqual(tuned[tuned.index('--spec') + 1], '4')
        self.assertEqual(tuned[tuned.index('--kv') + 1], 'q8_0')
        self.assertEqual(tuned[tuned.index('--kv-resident') + 1], '65536')

        with self.assertRaisesRegex(run.experts.Refused, r'--no-mtp'):
            run.make_config(run.parser().parse_args(['--model-dir', str(q4), '--no-mtp']))
        with self.assertRaisesRegex(run.experts.Refused, r'--no-mtp'):
            self.config('--no-mtp')

        pipe = run.make_config(run.parser().parse_args(
            ['--model-dir', str(q4), '--dry-run', '--peer-device', '1', '--peer-prefill-pipe']))
        self.assertIn('--peer-prefill-pipe', pipe['args'])
        self.assertEqual(pipe['env']['STRATA_EXL3_PREFILL_BORROW'], '0')
        with self.assertRaises(run.experts.Refused):
            run.make_config(run.parser().parse_args(['--model-dir', str(q4), '--peer-prefill-pipe']))

        for alias in ('--parallel', '--slots', '--batch'):
            par = run.make_config(run.parser().parse_args(['--model-dir', str(q4), '--dry-run', alias, '2']))
            self.assertEqual(par['parallel'], 2)
            self.assertIn('--batch-mtp', par['args'])
            self.assertEqual(par['env']['STRATA_EXL3_RESIDENT'], 'all')
            self.assertEqual(par['env']['STRATA_EXL3_CPU_TIER'], '1')

        par_no_bmtp = run.make_config(run.parser().parse_args(
            ['--model-dir', str(q4), '--dry-run', '--parallel', '2', '--no-batch-mtp']))
        self.assertEqual(par_no_bmtp['parallel'], 2)
        self.assertNotIn('--batch-mtp', par_no_bmtp['args'])

        par1 = run.make_config(run.parser().parse_args(['--model-dir', str(q4), '--dry-run', '--parallel', '1']))
        self.assertNotIn('parallel', par1)
        self.assertNotIn('--batch-mtp', par1['args'])

        par_peer = run.make_config(run.parser().parse_args([
            '--model-dir', str(q4), '--dry-run', '--peer-device', '1', '--parallel', '4',
            '--max-context', '250000', '--kv-resident', '131072', '--kv', 'q8_0']))
        self.assertEqual(par_peer['parallel'], 4)
        self.assertEqual(par_peer['gpu'], [0, 1])
        self.assertIn('--peer-device', par_peer['args'])
        self.assertIn('--batch-mtp', par_peer['args'])
        self.assertEqual(par_peer['args'][par_peer['args'].index('--kv-resident') + 1], '131072')
        self.assertEqual(par_peer['args'][par_peer['args'].index('--kv') + 1], 'q8_0')

        for bad in (
            ['--parallel', '0'],
            ['--batch-mtp'],
            ['--parallel', '2', '--peer-device', '1', '--resident', 'peer'],
            ['--parallel', '2', '--peer-device', '1', '--peer-prefill-pipe'],
            ['--parallel', '2', '--no-mtp', '--batch-mtp'],
            ['--parallel', '9', '--no-batch-mtp'],
        ):
            with self.subTest(bad=bad), self.assertRaises(run.experts.Refused):
                run.make_config(run.parser().parse_args(['--model-dir', str(q4), '--dry-run', *bad]))

    def test_mimo(self):
        other = Path(self.tmp.name) / 'mimo'
        make_mimo_model(other)
        (other / 'vocab.json').write_text('{}')
        a = run.parser().parse_args(['--family', 'mimo', '--model-dir', str(other), '--peer-device', '1'])
        c = run.make_config(a)
        self.assertIn('--cpu-tier', c['args'])
        self.assertEqual(c['env']['STRATA_MIMO_PEER_DEVICE_RESULTS'], '1')
        self.assertEqual(c['env']['STRATA_MIMO_WINDOW_DEVICE_MISSES'], '1')
        self.assertNotIn('--peer-reserve-mib', c['args'])
        self.assertNotIn('STRATA_MIMO_BAND8', c['env'])

    def _write_table(self, path: Path, arch: str, ver: int, body: str = "bf16 2048 2048 2048 4096 604\n"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# test table\nSTRATA_HIPBLASLT_TUNING_V1 {arch} {ver}\n{body}", encoding="utf-8")
        return path

    def test_hipblaslt_tuning_cache_precedence_and_repo_fallback(self):
        fake_root = Path(self.tmp.name) / "repo"
        fake_cache = Path(self.tmp.name) / "cache"
        repo_tbl = self._write_table(fake_root / "tools/hip/gfx1100-hipblaslt-100401.txt", "gfx1100", 100401)
        cache_tbl = self._write_table(fake_cache / "strata/hipblaslt/gfx1100-hipblaslt-100401.txt", "gfx1100", 100401)

        with patch.object(run, "ROOT", fake_root), \
                patch.object(run, "detect_hip_arch", return_value="gfx1100"), \
                patch.object(run, "detect_hipblaslt_version", return_value=100401), \
                patch.dict(os.environ, {"XDG_CACHE_HOME": str(fake_cache)}):
            c = self.config()
            self.assertEqual(c["env"]["STRATA_HIPBLASLT_TUNING"], str(cache_tbl.resolve()))

            cache_tbl.unlink()
            c_qwen = self.config()
            self.assertEqual(c_qwen["env"]["STRATA_HIPBLASLT_TUNING"], str(repo_tbl.resolve()))

            mimo = Path(self.tmp.name) / "mimo_lt"
            make_mimo_model(mimo)
            (mimo / "vocab.json").write_text("{}")
            c_mimo = run.make_config(run.parser().parse_args(["--family", "mimo", "--model-dir", str(mimo)]))
            self.assertEqual(c_mimo["env"]["STRATA_HIPBLASLT_TUNING"], str(repo_tbl.resolve()))

    def test_hipblaslt_tuning_sibling_fallback_and_header_validation(self):
        fake_root = Path(self.tmp.name) / "repo_sib"
        fake_cache = Path(self.tmp.name) / "cache_sib"
        rdna3_tbl = self._write_table(fake_root / "tools/hip/gfx1100-hipblaslt-100401.txt", "gfx1100", 100401)
        rdna4_tbl = self._write_table(fake_root / "tools/hip/gfx1201-hipblaslt-100500.txt", "gfx1201", 100500)

        with patch.object(run, "ROOT", fake_root), \
                patch.dict(os.environ, {"XDG_CACHE_HOME": str(fake_cache)}):
            for arch in ("gfx1101", "gfx1102"):
                with self.subTest(arch=arch), \
                        patch.object(run, "detect_hip_arch", return_value=arch), \
                        patch.object(run, "detect_hipblaslt_version", return_value=100401):
                    c = self.config()
                    self.assertEqual(c["env"]["STRATA_HIPBLASLT_TUNING"], str(rdna3_tbl.resolve()))

            exact_1101 = self._write_table(fake_root / "tools/hip/gfx1101-hipblaslt-100401.txt", "gfx1101", 100401)
            with patch.object(run, "detect_hip_arch", return_value="gfx1101"), \
                    patch.object(run, "detect_hipblaslt_version", return_value=100401):
                self.assertEqual(self.config()["env"]["STRATA_HIPBLASLT_TUNING"], str(exact_1101.resolve()))

            with patch.object(run, "detect_hip_arch", return_value="gfx1200"), \
                    patch.object(run, "detect_hipblaslt_version", return_value=100500):
                self.assertEqual(self.config()["env"]["STRATA_HIPBLASLT_TUNING"], str(rdna4_tbl.resolve()))

            with patch.object(run, "detect_hip_arch", return_value="gfx1151"), \
                    patch.object(run, "detect_hipblaslt_version", return_value=100401):
                self.assertNotIn("STRATA_HIPBLASLT_TUNING", self.config()["env"])

            bad_cache = self._write_table(fake_cache / "strata/hipblaslt/gfx1100-hipblaslt-100401.txt", "gfx1100", 999999)
            self.assertTrue(bad_cache.is_file())
            with patch.object(run, "detect_hip_arch", return_value="gfx1100"), \
                    patch.object(run, "detect_hipblaslt_version", return_value=100401):
                self.assertEqual(self.config()["env"]["STRATA_HIPBLASLT_TUNING"], str(rdna3_tbl.resolve()))

    def test_hipblaslt_tuning_off_explicit_inherited_and_missing(self):
        fake_root = Path(self.tmp.name) / "repo_flags"
        fake_cache = Path(self.tmp.name) / "cache_flags"
        repo_tbl = self._write_table(fake_root / "tools/hip/gfx1100-hipblaslt-100401.txt", "gfx1100", 100401)
        custom_tbl = self._write_table(Path(self.tmp.name) / "custom.txt", "gfx1100", 100401)

        with patch.object(run, "ROOT", fake_root), \
                patch.object(run, "detect_hip_arch", return_value="gfx1100"), \
                patch.object(run, "detect_hipblaslt_version", return_value=100401), \
                patch.dict(os.environ, {"XDG_CACHE_HOME": str(fake_cache)}):
            for val in ("off", "0", "none"):
                with self.subTest(off_val=val):
                    self.assertNotIn("STRATA_HIPBLASLT_TUNING", self.config("--hipblaslt-tuning", val)["env"])

            c = self.config("--hipblaslt-tuning", str(custom_tbl))
            self.assertEqual(c["env"]["STRATA_HIPBLASLT_TUNING"], str(custom_tbl.resolve()))

            with self.assertRaisesRegex(run.experts.Refused, "not found"):
                self.config("--hipblaslt-tuning", str(Path(self.tmp.name) / "missing.txt"))

            with patch.dict(os.environ, {"STRATA_HIPBLASLT_TUNING": str(custom_tbl)}):
                self.assertEqual(self.config()["env"]["STRATA_HIPBLASLT_TUNING"], str(custom_tbl.resolve()))
                self.assertEqual(self.config("--hipblaslt-tuning", "off")["env"]["STRATA_HIPBLASLT_TUNING"], "")

            with patch.object(run, "detect_hipblaslt_version", return_value=109999):
                self.assertNotIn("STRATA_HIPBLASLT_TUNING", self.config()["env"])
            self.assertTrue(repo_tbl.is_file())

    def test_qwen_reasoning_effort_and_sampling_defaults(self):
        c = self.config()
        self.assertEqual(c["reasoning_effort"], "xhigh")
        self.assertEqual(c["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20})

        greedy = self.config("--temperature", "0", "--reasoning-effort", "low")
        self.assertEqual(greedy["reasoning_effort"], "low")
        self.assertEqual(greedy["sampling"], {"temperature": 0.0})

        custom = self.config("--temperature", "0.8", "--top-p", "0.9", "--top-k", "32", "--reasoning-effort", "xhigh")
        self.assertEqual(custom["reasoning_effort"], "xhigh")
        self.assertEqual(custom["sampling"], {"temperature": 0.8, "top_p": 0.9, "top_k": 32})

        for bad in (("--temperature", "-0.1"), ("--top-p", "0"), ("--top-p", "1.1"), ("--top-k", "0"), ("--top-k", "65")):
            with self.subTest(bad=bad), self.assertRaises(run.experts.Refused):
                self.config(*bad)

    def test_cpu_isa_max_and_force_caps(self):
        """STRATA_EXL3_CPU_MAX_ISA and STRATA_FORCE_ISA cap probe_avx512bw()/probe_avx2()
        without ever upgrading past hardware/overrides, preventing Band-8/Avx2Swz2 on scalar."""
        base_hw = {"STRATA_EXPERTS_GFX11": "1", "STRATA_EXPERTS_AVX512BW": "1", "STRATA_EXPERTS_AVX2": "1"}

        with patch.dict(os.environ, {**base_hw, "STRATA_EXL3_CPU_MAX_ISA": "scalar"}):
            self.assertFalse(run.experts.probe_avx512bw())
            self.assertFalse(run.experts.probe_avx2())
            with contextlib.redirect_stdout(io.StringIO()) as out, \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run.main(["--model-dir", str(self.model), "--dry-run"]), 0)
            env = json.loads(out.getvalue())["config"]["env"]
            self.assertNotIn("STRATA_QWEN_BAND8", env)
            self.assertNotIn("STRATA_QWEN_AVX2_SWZ2", env)
            self.assertEqual(env["STRATA_EXL3_CPU_HYBRID"], "2")

        with patch.dict(os.environ, {**base_hw, "STRATA_EXL3_CPU_MAX_ISA": "avx2"}):
            self.assertFalse(run.experts.probe_avx512bw())
            self.assertTrue(run.experts.probe_avx2())
            with contextlib.redirect_stdout(io.StringIO()) as out, \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run.main(["--model-dir", str(self.model), "--dry-run"]), 0)
            env = json.loads(out.getvalue())["config"]["env"]
            self.assertNotIn("STRATA_QWEN_BAND8", env)
            self.assertEqual(env["STRATA_QWEN_AVX2_SWZ2"], "memory")
            self.assertEqual(env["STRATA_EXL3_CPU_HYBRID"], "2")

        with patch.dict(os.environ, {"STRATA_EXPERTS_AVX512BW": "0", "STRATA_EXPERTS_AVX2": "0",
                                     "STRATA_EXL3_CPU_MAX_ISA": "avx2"}):
            self.assertFalse(run.experts.probe_avx512bw())
            self.assertFalse(run.experts.probe_avx2())
        with patch.dict(os.environ, {"STRATA_EXPERTS_AVX512BW": "0", "STRATA_EXL3_CPU_MAX_ISA": "vnni"}):
            self.assertFalse(run.experts.probe_avx512bw())

        for val in ("sse", "avx"):
            with self.subTest(force_isa=val), patch.dict(os.environ, {**base_hw, "STRATA_FORCE_ISA": val}):
                self.assertFalse(run.experts.probe_avx512bw())
                self.assertFalse(run.experts.probe_avx2())
        with patch.dict(os.environ, {**base_hw, "STRATA_FORCE_ISA": "avx2"}):
            self.assertFalse(run.experts.probe_avx512bw())
            self.assertTrue(run.experts.probe_avx2())

    def test_control_vectors_and_decensor(self):
        default_args = self.config()["args"]
        for flag in ("--control-vector", "--control-vector-scaled", "--cvec-mode",
                     "--control-vector-layer-range", "--cvec-dir"):
            self.assertNotIn(flag, default_args)

        with patch.dict(os.environ, {"HOME": self.tmp.name}):
            c_dec = self.config("--decensor", "~/cvecs/refusal.gguf")["args"]
        expected_dec = str(Path(self.tmp.name) / "cvecs" / "refusal.gguf")
        self.assertIn("--control-vector-scaled", c_dec)
        self.assertEqual(c_dec[c_dec.index("--control-vector-scaled") + 1], f"{expected_dec}:1")
        self.assertEqual(c_dec[c_dec.index("--cvec-mode") + 1], "project")

        c_pos = self.config("--decensor", "/tmp/refusal.gguf", "--decensor-strength", "0.85",
                            "--cvec-mode", "project-pos")["args"]
        self.assertEqual(c_pos[c_pos.index("--control-vector-scaled") + 1], "/tmp/refusal.gguf:0.85")
        self.assertEqual(c_pos[c_pos.index("--cvec-mode") + 1], "project-pos")

        with patch.dict(os.environ, {"STRATA_EXL3_DECENSOR": "/tmp/env_refusal.gguf"}):
            c_env = run.make_config(run.parser().parse_args(["--model-dir", str(self.model)]))["args"]
        self.assertEqual(c_env[c_env.index("--control-vector-scaled") + 1], "/tmp/env_refusal.gguf:1")
        self.assertEqual(c_env[c_env.index("--cvec-mode") + 1], "project")

        with patch.dict(os.environ, {"HOME": self.tmp.name}):
            c_full = self.config(
                "--control-vector", "~/a.gguf",
                "--control-vector", "/opt/b.gguf",
                "--control-vector-scaled", "~/c.gguf:0.5,/opt/d.gguf:-0.25",
                "--control-vector-mode", "add",
                "--control-vector-layer-range", "10", "32",
                "--cvec-dir", "single:20",
            )["args"]
        cv_vals = [c_full[i + 1] for i, tok in enumerate(c_full) if tok == "--control-vector"]
        self.assertEqual(cv_vals, [str(Path(self.tmp.name) / "a.gguf"), "/opt/b.gguf"])
        cvs_vals = [c_full[i + 1] for i, tok in enumerate(c_full) if tok == "--control-vector-scaled"]
        self.assertEqual(cvs_vals, [f"{Path(self.tmp.name) / 'c.gguf'}:0.5,/opt/d.gguf:-0.25"])
        self.assertEqual(c_full[c_full.index("--cvec-mode") + 1], "add")
        lr_idx = c_full.index("--control-vector-layer-range")
        self.assertEqual(c_full[lr_idx + 1:lr_idx + 3], ["10", "32"])
        self.assertEqual(c_full[c_full.index("--cvec-dir") + 1], "single:20")

        for bad_strength in ("0", "-0.5", "nan", "inf"):
            with self.subTest(bad_strength=bad_strength), \
                    self.assertRaisesRegex(run.experts.Refused, "--decensor-strength must be > 0"):
                self.config("--decensor", "/tmp/refusal.gguf", "--decensor-strength", bad_strength)
        for start, end in (("0", "10"), ("-1", "5"), ("20", "19")):
            with self.subTest(start=start, end=end), self.assertRaises(run.experts.Refused):
                self.config("--control-vector", "/tmp/a.gguf", "--control-vector-layer-range", start, end)

    def test_control_vectors_refused_on_mimo(self):
        mimo = Path(self.tmp.name) / "mimo_cvec"
        make_mimo_model(mimo)
        (mimo / "tokenizer").mkdir()
        (mimo / "tokenizer/vocab.json").write_text("{}")
        for opts in (
            ("--decensor", "/tmp/refusal.gguf"),
            ("--control-vector", "/tmp/a.gguf"),
            ("--control-vector-scaled", "/tmp/a.gguf:1.0"),
            ("--cvec-mode", "project"),
            ("--control-vector-layer-range", "8", "24"),
            ("--cvec-dir", "per-layer"),
        ):
            with self.subTest(opts=opts), \
                    self.assertRaisesRegex(run.experts.Refused, "--family qwen only"):
                run.make_config(run.parser().parse_args(
                    ["--model-dir", str(mimo), "--family", "mimo", *opts]))


class HipBlasLtDetection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_detect_hip_arch_kfd_visible_devices_and_rocminfo(self):
        fake_sys = Path(self.tmp.name) / "sysfs"
        nodes = [
            (0, 0, 0),
            (110000, 192, 1),
            (110001, 120, 2),
            (110501, 80, 3),
            (120001, 128, 4),
        ]
        for idx, (ver, simd, _minor) in enumerate(nodes):
            nd = fake_sys / "class/kfd/kfd/topology/nodes" / str(idx)
            nd.mkdir(parents=True)
            (nd / "properties").write_text(f"simd_count {simd}\ngfx_target_version {ver}\n", encoding="utf-8")

        self.assertEqual(run.detect_hip_arch(0, sysfs=fake_sys), "gfx1100")
        self.assertEqual(run.detect_hip_arch(1, sysfs=fake_sys), "gfx1101")
        self.assertEqual(run.detect_hip_arch(2, sysfs=fake_sys), "gfx1151")
        self.assertEqual(run.detect_hip_arch(3, sysfs=fake_sys), "gfx1201")
        self.assertIsNone(run.detect_hip_arch(4, sysfs=fake_sys))

        with patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "3,1"}):
            self.assertEqual(run.detect_hip_arch(0, sysfs=fake_sys), "gfx1201")
            self.assertEqual(run.detect_hip_arch(1, sysfs=fake_sys), "gfx1101")
        with patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "2"}):
            self.assertEqual(run.detect_hip_arch(0, sysfs=fake_sys), "gfx1151")
        with patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "3,2,1", "HIP_VISIBLE_DEVICES": "2,0"}):
            self.assertEqual(run.detect_hip_arch(0, sysfs=fake_sys), "gfx1101")
            self.assertEqual(run.detect_hip_arch(1, sysfs=fake_sys), "gfx1201")

        fake_rocminfo = Path(self.tmp.name) / "rocminfo"
        output = (
            "Agent 1\n  Name: CPU\n  Device Type: CPU\n"
            "Agent 2\n  Name: gfx1101\n  Device Type: GPU\n"
            "Agent 3\n  Name: gfx1200:xnack-\n  Device Type: GPU\n"
        )
        fake_rocminfo.touch()
        fake_rocminfo.chmod(0o755)
        empty_sys = Path(self.tmp.name) / "empty_sys"
        with patch.object(run.subprocess, "run", return_value=run.subprocess.CompletedProcess([], 0, stdout=output)):
            with patch.dict(os.environ, {"STRATA_EXPERTS_ROCMINFO": str(fake_rocminfo)}):
                self.assertEqual(run.detect_hip_arch(0, sysfs=empty_sys), "gfx1101")
                self.assertEqual(run.detect_hip_arch(1, sysfs=empty_sys), "gfx1200")
            with patch.dict(os.environ, {"STRATA_EXPERTS_ROCMINFO": str(fake_rocminfo), "HIP_VISIBLE_DEVICES": "1"}):
                self.assertEqual(run.detect_hip_arch(0, sysfs=empty_sys), "gfx1200")

    def test_detect_hip_arch_engine_listing_fallback(self):
        listing = ("device 0: AMD Radeon RX 7900 XTX\n"
                   "  arch gfx1100, 24.0 GiB, wave32\n"
                   "device 1: AMD Radeon RX 7900 XTX\n"
                   "  arch gfx1100, 24.0 GiB, wave32\n"
                   "  cannot run: example\n")
        self.assertEqual(run._parse_engine_device_listing(listing), ["gfx1100", "gfx1100"])
        self.assertEqual(run._parse_engine_device_listing("(no GPU device)\n"), [])
        empty_sys = Path(self.tmp.name) / "empty_sys"
        with patch.object(run, "_kfd_gpu_arches", return_value=[]), \
                patch.object(run, "_rocminfo_gpu_arches", return_value=[]), \
                patch.object(run, "_engine_gpu_arches", return_value=["gfx1100", "gfx1201"]) as engine:
            self.assertEqual(run.detect_hip_arch(0, sysfs=empty_sys), "gfx1100")
            self.assertEqual(run.detect_hip_arch(1, sysfs=empty_sys, engine_bin="C:/x/strata.exe"), "gfx1201")
            self.assertIsNone(run.detect_hip_arch(2, sysfs=empty_sys))
        self.assertEqual(engine.call_args_list[1].args, ("C:/x/strata.exe",))

    @unittest.skipUnless(os.name == "nt", "Windows engine listing")
    def test_engine_gpu_arches_runs_strata_device(self):
        build = Path(self.tmp.name) / "build-hip-exl3"
        build.mkdir()
        (build / "strata-device.exe").touch()
        listing = "device 0: AMD Radeon RX 7900 XTX\n  arch gfx1100, 24.0 GiB, wave32\n"
        with patch.object(run, "ROOT", Path(self.tmp.name)), \
                patch.object(run.subprocess, "run",
                             return_value=run.subprocess.CompletedProcess([], 0, stdout=listing)) as spawned:
            self.assertEqual(run._engine_gpu_arches(), ["gfx1100"])
            self.assertEqual(spawned.call_args.args[0], [str(build / "strata-device.exe"), "--list-devices"])
        with patch.object(run, "ROOT", Path(self.tmp.name)), \
                patch.object(run.subprocess, "run", side_effect=OSError("missing DLL")):
            self.assertEqual(run._engine_gpu_arches(), [])
        elsewhere = str(Path(self.tmp.name) / "elsewhere" / "strata.exe")
        self.assertEqual(run._engine_gpu_arches(engine_bin=elsewhere), [])

    def test_detect_hipblaslt_version_header(self):
        fake_rocm = Path(self.tmp.name) / "rocm"
        (fake_rocm / "lib").mkdir(parents=True)
        hdr = fake_rocm / "include/hipblaslt/hipblaslt-version.h"
        hdr.parent.mkdir(parents=True)
        hdr.write_text(
            "#define HIPBLASLT_VERSION_MAJOR 1\n"
            "#define HIPBLASLT_VERSION_MINOR 5\n"
            "#define HIPBLASLT_VERSION_PATCH 2\n",
            encoding="utf-8",
        )
        with patch.dict(os.environ, {"STRATA_ROCM_LIB": str(fake_rocm / "lib")}):
            self.assertEqual(run.detect_hipblaslt_version(allow_ctypes=False), 100502)


if __name__ == '__main__':
    unittest.main()
