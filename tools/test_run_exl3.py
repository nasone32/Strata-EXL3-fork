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
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def config(self, *args):
        return run.make_config(run.parser().parse_args(["--model-dir", str(self.model), *args]))

    def test_native_single_gpu_defaults(self):
        c = self.config()
        self.assertEqual(c['gpu'], [0])
        self.assertEqual(c['env']['STRATA_EXL3_CPU_TIER'], '1')
        self.assertEqual(c['env']['STRATA_EXL3_RESIDENT'], 'all')
        if os.name == 'posix' and os.uname().sysname == 'Linux':
            self.assertEqual(c['env']['GPU_PINNED_MIN_XFER_SIZE'], '1048576')
            self.assertEqual(c['env']['HSA_USERPTR_FOR_PAGED_MEM'], '0')
        self.assertNotIn('STRATA_QWEN_BAND8', c['env'])
        self.assertNotIn('STRATA_EXL3_RDNA', c['env'])  # the ENGINE selects its defaults
        self.assertNotIn('STRATA_EXL3_PEER_DEVICE_OUT', c['env'])
        self.assertNotIn('STRATA_EXL3_PEER_PREFILL_BORROW', c['env'])
        self.assertEqual(c['args'][c['args'].index('--prefill') + 1], '8192')

    def test_peer_defaults(self):
        c = self.config('--peer-device', '1')
        self.assertEqual(c['gpu'], [0, 1])
        self.assertEqual(c['env']['STRATA_EXL3_CPU_TIER'], '0')
        self.assertIn('--peer-device', c['args'])
        self.assertNotIn('--peer-p2p', c['args'])
        self.assertEqual(c['args'][c['args'].index('--peer-slots') + 1], '65535')
        for flag, expected in (('--enable-p2p', 'auto'), ('--peer-p2p', 'off'), ('--peer-p2p', 'on')):
            args = [flag] if flag == '--enable-p2p' else [flag, expected]
            p = self.config('--peer-device', '1', *args)['args']
            self.assertEqual(p[p.index('--peer-p2p') + 1], expected)

    def test_engine_log_is_opt_in(self):
        path = Path(self.tmp.name) / "engine diagnostics.log"
        self.assertNotIn("log", self.config())
        self.assertEqual(self.config("--engine-log", str(path))["log"], str(path.resolve()))
        self.assertFalse(path.exists())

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
                    # never together with the AVX-512BW Band8 repack flags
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
            # --cpu auto already means on for one GPU; an inherited tier=0 disables it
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
        self.assertNotIn('STRATA_GDN_PP', c['env'])  # the engine reads the inherited override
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
        self.assertEqual(c['args'][c['args'].index('--spec') + 1], '3')
        self.assertEqual(c['args'][c['args'].index('--mtp') + 1], str(q4 / 'mtp-rt'))
        self.assertEqual(c['args'][c['args'].index('--ple-io') + 1], 'direct')
        self.assertTrue(c.get('reasoning_close_retry'))
        self.assertTrue(c.get('tool_call_recovery'))
        self.assertIn('expert-profile-qwen4-35b.bin', c['args'][c['args'].index('--expert-profile') + 1])

        tuned = run.make_config(run.parser().parse_args(
            ['--model-dir', str(q4), '--dry-run', '--spec', '4', '--kv', 'q8_0', '--kv-resident', '65536']))['args']
        self.assertEqual(tuned[tuned.index('--spec') + 1], '4')
        self.assertEqual(tuned[tuned.index('--kv') + 1], 'int8')
        self.assertEqual(tuned[tuned.index('--kv-resident') + 1], '65536')

        no_mtp = run.make_config(run.parser().parse_args(['--model-dir', str(q4), '--no-mtp']))['args']
        self.assertNotIn('--mtp', no_mtp)
        self.assertEqual(no_mtp[no_mtp.index('--spec') + 1], '1')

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


if __name__ == '__main__':
    unittest.main()
