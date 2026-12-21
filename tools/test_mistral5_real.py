#!/usr/bin/env python3
"""Opt-in real-checkpoint Mistral 5 sampled, nonfinite, and greedy/spec protocol smoke tests.

Set STRATA_M5_REAL_TESTS=1.  STRATA_M5_BINARY and STRATA_MISTRAL5_MODEL override the default binary/checkpoint.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import queue
import statistics
import struct
import subprocess
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get("STRATA_MISTRAL5_MODEL",
    "./models/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw"))
BINARY = Path(os.environ.get("STRATA_M5_BINARY", ROOT / "build-qwen-exl3-hip" / "strata"))


def engine_env(extra_env=None):
    env = dict(os.environ)
    rocm_lib = Path("/opt/rocm/core-7.14/lib")
    if rocm_lib.is_dir():
        env["LD_LIBRARY_PATH"] = str(rocm_lib) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    if extra_env:
        env.update(extra_env)
    return env


def engine_command(spec=0):
    return [str(BINARY), "--exl3", str(MODEL), "--serve", "--max-context", "256",
            "--prefill", "64", "--spec", str(spec), "--peer-device", "1",
            "--reserve", "640", "--peer-reserve", "1700"]


def run_engine(requests, *, spec=0, extra_env=None):
    run = subprocess.run(engine_command(spec), input="\n".join(requests) + "\n", capture_output=True,
                         text=True, env=engine_env(extra_env), timeout=600)
    if run.returncode:
        raise AssertionError(run.stdout + run.stderr)
    return run.stdout + run.stderr


def read_until(proc, predicate, timeout=600):
    """Read queued engine lines until predicate(line) is true; return only the lines consumed by this call."""
    if not hasattr(proc, "_test_output_queue"):
        proc._test_output_queue = queue.Queue()
        def pump():
            for line in proc.stdout:
                proc._test_output_queue.put(line)
            proc._test_output_queue.put(None)
        proc._test_output_thread = threading.Thread(target=pump, daemon=True)
        proc._test_output_thread.start()
    deadline = time.monotonic() + timeout
    lines = []
    while time.monotonic() < deadline:
        try:
            line = proc._test_output_queue.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            break
        if line is None:
            break
        line = line.rstrip("\n")
        lines.append(line)
        if predicate(line):
            return lines
    raise AssertionError("timed out waiting for engine output:\n" + "\n".join(lines))


def close_process(proc):
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=30)
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def protocol(log):
    requests, current = [], {"tokens": [], "lp": [], "events": []}
    for line in log.splitlines():
        if line.startswith("LP "):
            current["lp"].append(line)
            current["events"].append(line)
        elif line.startswith("T "):
            current["tokens"].append(int(line.split()[1]))
            current["events"].append(line)
        elif line.startswith("DONE "):
            fields = line.split()
            current.update(produced=int(fields[1]), prompt_ms=float(fields[3]),
                           decode_ms=float(fields[4]), finish=fields[5],
                           accepted=int(fields[6]), offered=int(fields[7]))
            requests.append(current)
            current = {"tokens": [], "lp": [], "events": []}
    return requests


def assert_lp_adjacency(test, request):
    events = request["events"]
    lp_positions = [index for index, line in enumerate(events) if line.startswith("LP ")]
    test.assertEqual(len(lp_positions), len(request["tokens"]), events)
    for index in lp_positions:
        test.assertTrue(index + 1 < len(events), events)
        test.assertTrue(events[index + 1].startswith("T "), events)
        fields = events[index].split()
        test.assertEqual(int(fields[1]), int(events[index + 1].split()[1]))
        values = [float(fields[2])] + [float(item.partition(":")[2]) for item in fields[3:]]
        test.assertTrue(all(math.isfinite(value) for value in values), events[index])


@unittest.skipUnless(os.environ.get("STRATA_M5_REAL_TESTS") == "1", "opt-in real checkpoint execution")
class RealCheckpoint(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("STRATA_M5_COLD_TEST") == "1", "requires 24 GiB GPU 0 and AVX2")
    def test_single_gpu_ram_experts(self):
        """Compare the same short forward against GPU staging on a 24 GiB host."""
        with tempfile.TemporaryDirectory() as tmp:
            reference = None
            for isa in ("off", "bw", "avx2"):
                self.assertEqual(subprocess.run(["systemctl", "--user", "is-active", "--quiet",
                                                 "strata-nemochonk.service"]).returncode, 3)
                capture = Path(tmp) / (isa + ".f32")
                cmd = [str(BINARY), "--exl3", str(MODEL), "--serve", "--max-context", "65536",
                       "--prefill", "1024", "--kv", "q8_0", "--spec", "0", "--reserve", "8832"]
                cmd += ["--cpu", "off"] if isa == "off" else ["--cpu-experts", "2"]
                env = engine_env({"HIP_VISIBLE_DEVICES": "0", "STRATA_M5_FINAL_LOGITS_DUMP": str(capture),
                                  "STRATA_EXL3_CPU_MAX_ISA": isa if isa != "off" else "scalar"})
                with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, env=env) as proc:
                    try:
                        print("GEN 2 temperature=0 ckpt=0 1,123,456,789", file=proc.stdin, flush=True)
                        lines = read_until(proc, lambda line: line.startswith("DONE "))
                        print("QUIT", file=proc.stdin, flush=True)
                        self.assertEqual(proc.wait(timeout=60), 0)
                    finally:
                        close_process(proc)
                log = "\n".join(lines)
                self.assertIn("DONE 2 ", log)
                self.assertIn("fallbacks=0", log)
                logits = struct.unpack(f"<{self.vocab}f", capture.read_bytes())
                self.assertTrue(all(map(math.isfinite, logits)))
                if reference is None:
                    reference = logits
                    self.assertNotIn("M5CPU ", log)
                    continue
                self.assertRegex(log, r"cpu=[1-9]")
                dot = sum(a*b for a,b in zip(reference, logits))
                cosine = dot / math.sqrt(sum(x*x for x in reference)*sum(x*x for x in logits))
                print(isa, "logit cosine", cosine, "max delta", max(abs(a-b) for a,b in zip(reference, logits)))
                self.assertGreater(cosine, 0.999)

    @classmethod
    def setUpClass(cls):
        if not BINARY.is_file() or not (MODEL / "config.json").is_file():
            raise unittest.SkipTest("Mistral binary/checkpoint not available")
        config = json.loads((MODEL / "config.json").read_text())
        vocab = int(config["vocab_size"])
        cls.vocab = vocab
        row = [0.0] * vocab
        row[1] = 1.0
        cls.greedy_fixture = Path("/tmp/opencode/m5-test-greedy1.f32")
        cls.greedy_fixture.write_bytes(struct.pack(f"<{vocab}f", *row))

    def fixture(self, name, rows):
        self.assertIn(len(rows), (1, 8))
        path = Path(f"/tmp/opencode/m5-lp-{name}.f32")
        with open(path, "wb") as file:
            for row in rows:
                self.assertEqual(len(row), self.vocab)
                file.write(struct.pack(f"<{self.vocab}f", *row))
        return str(path)

    def row(self, chosen, value=1.0):
        row = [0.0] * self.vocab
        row[chosen] = value
        return row

    def expected_single_spike_lp(self, value):
        return -math.log1p((self.vocab - 1) * math.exp(-value))

    def test_batch_bias_lp_and_nonfinite_isolation(self):
        cmd = engine_command() + ["--parallel", "2", "--peer-p2p", "on"]
        env = engine_env({"STRATA_M5_INJECT_BATCH_SLOT": "1", "STRATA_M5_EP": "1",
                          "STRATA_M5_KV_Q8": "1", "STRATA_M5_DECODE_DEADLINE": "0"})
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, env=env)
        try:
            read_until(proc, lambda line: line.startswith("READY ") and "batch_lp" in line)
            proc.stdin.write("BGEN 0 4 temperature=0 logprobs=1 logit_bias=7:100,2:-100 1,3,101,4\n"
                             "BGEN 1 4 temperature=0 logprobs=2 logit_bias=8:100,2:-100 1,3,102,4\n")
            proc.stdin.flush()
            done = set()
            def finished(line):
                if line.startswith("BDONE "):
                    done.add(line.split()[1])
                return len(done) == 2 or line.startswith("ERR ")
            lines = read_until(proc, finished)
            self.assertTrue(any(x.startswith("BDONE 1 1 nonfinite ") for x in lines), lines)
            self.assertTrue(any(x.startswith("BDONE 0 4 length ") for x in lines), lines)
            self.assertEqual(lines.count("BT 0 7"), 3)
            self.assertFalse(any(x.startswith(("BLP 1 ", "BT 1 ")) for x in lines))
            for i, line in enumerate(lines):
                if line.startswith("BT "):
                    self.assertTrue(lines[i-1].startswith("BLP 0 7 "), lines)
                elif line.startswith("T "):
                    self.assertTrue(lines[i-1].startswith("LP " + line[2:] + " "), lines)
        finally:
            close_process(proc)

    def test_session_restore_reuses_live_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "turn 1.bin"
            log = run_engine(["GEN 1 temperature=0 1,3,101,4", f"SAVE {path}",
                              "GEN 1 temperature=0 1,3,102,4", f"RESTORE {path}",
                              "GEN 1 temperature=0 1,3,101,4,103"],
                             extra_env={"STRATA_M5_CONV_CACHE_MIB": "0", "STRATA_M5_EP": "1"})
            self.assertIn("SAVED 4 ", log)
            self.assertIn("RESTORED 4 ", log)
            self.assertEqual([x.split()[8] for x in log.splitlines() if x.startswith("DONE ")][-1], "4")

    def test_sampled_device_host_penalty_and_positive_paths(self):
        log = run_engine([
            "GEN 3 temperature=1.0 top_p=1.0 top_k=0 min_p=0.005 seed=123 1,2,3",
            "GEN 2 temperature=0.8 top_p=0.75 top_k=0 min_p=0.05 seed=124 1,2,3",
            "GEN 2 temperature=0.8 top_p=1.0 top_k=0 min_p=0.005 seed=125 penalty_last_n=4 penalty_repeat=1.2 penalty_freq=0.1 penalty_present=0.2 1,2,3,1",
            "GEN 2 temperature=0.8 top_p=0.9 top_k=20 min_p=0.05 seed=126 1,2,3",
        ])
        done = protocol(log)
        self.assertEqual(len(done), 4, log)
        for index, request in enumerate(done):
            with self.subTest(request=index):
                self.assertGreaterEqual(request["produced"], 1, log)
                self.assertEqual(len(request["tokens"]), request["produced"], log)
                self.assertIn(request["finish"], ("length", "stop"), log)

    def test_nonfinite_logits_error_without_emission(self):
        log = run_engine([
            "GEN 2 temperature=1.0 top_k=0 min_p=0.005 seed=123 1,2,3",
            "GEN 2 temperature=0.8 top_p=0.75 top_k=0 min_p=0.05 seed=124 1,2,3",
            "GEN 2 temperature=0.8 top_k=0 min_p=0.005 seed=125 penalty_last_n=4 penalty_repeat=1.2 1,2,3",
        ], extra_env={"STRATA_M5_INJECT_NONFINITE": "1"})
        done = protocol(log)
        self.assertEqual(len(done), 3, log)
        for index, request in enumerate(done):
            with self.subTest(request=index):
                self.assertEqual(request["produced"], 0, log)
                self.assertEqual(request["tokens"], [], log)
                self.assertEqual(request["finish"], "nonfinite", log)

    def test_greedy_spec_parity(self):
        request = "GEN 8 temperature=0 top_k=0 1,1,1,1,1,1,1,1,1,1,1,1"
        fixture = {"STRATA_M5_LOGITS_FIXTURE": str(self.greedy_fixture)}
        plain_log = run_engine([request], spec=0, extra_env=fixture)
        spec_log = run_engine([request], spec=4, extra_env=fixture)
        plain, spec = protocol(plain_log)[0], protocol(spec_log)[0]
        self.assertEqual(plain["tokens"], [1] * 8, plain_log)
        self.assertEqual(plain["tokens"], spec["tokens"], plain_log + spec_log)
        self.assertEqual(plain["finish"], spec["finish"], plain_log + spec_log)
        self.assertGreater(spec["offered"], 0, spec_log)
        self.assertGreater(spec["accepted"], 0, spec_log)

    def test_native_mtp_greedy_replay(self):
        prompt = ",".join(map(str, range(1030, 1161)))
        requests = [f"GEN 12 temperature=0 logprobs=0 {prompt}",
                    "GEN 6 temperature=0 logprobs=0 1010,2020,3030",
                    f"GEN 12 temperature=0 logprobs=0 {prompt}"]
        for q8 in ("0", "1"):
            env = {"STRATA_M5_FAST_PF": "1", "STRATA_M5_KV_Q8": q8, "STRATA_M5_MTP": "1",
                   "STRATA_M5_DENSE6_P8": "0"}
            reference = protocol(run_engine(requests, spec=0, extra_env=env))
            log = run_engine(requests, spec=3, extra_env=env)
            actual = protocol(log)
            self.assertIn("loaded native MTP depth=3 on dev=1", log)
            self.assertEqual(len(actual), len(requests))
            self.assertEqual(len(reference), len(requests))
            for expected, result in zip(reference, actual):
                self.assertEqual(result["tokens"], expected["tokens"], log)
                self.assertEqual(result["finish"], expected["finish"], log)
                self.assertGreater(result["offered"], 0, log)
                assert_lp_adjacency(self, result)
            self.assertEqual(actual[0]["tokens"], actual[-1]["tokens"])
            self.assertEqual(actual[0]["accepted"], actual[-1]["accepted"])

    def test_native_mtp_q8_cache_and_reset(self):
        prompt = ",".join(map(str, range(1030, 1161)))
        requests = [f"GEN 16 temperature=0 logprobs=4 {prompt}",
                    "GEN 8 temperature=0 logprobs=4 1010,2020,3030",
                    f"GEN 16 temperature=0 logprobs=4 {prompt}"]
        outputs = {}
        for q8 in ("0", "1"):
            env = {"STRATA_M5_FAST_PF": "1", "STRATA_M5_KV_Q8": q8, "STRATA_M5_MTP": "1"}
            log = run_engine(requests, spec=3, extra_env=env)
            self.assertIn("loaded native MTP depth=3 on dev=1", log)
            if q8 == "1":
                self.assertIn("kv+idx=Hadamard Q8", log)
            results = protocol(log)
            self.assertEqual(len(results), len(requests), log)
            for result in results:
                self.assertGreater(result["offered"], 0, log)
                assert_lp_adjacency(self, result)
            outputs[q8] = results
        for fp32, q8 in zip(outputs["0"], outputs["1"]):
            self.assertGreaterEqual(q8["produced"], 1)
            self.assertEqual(q8["finish"], "length")
            self.assertEqual(len(q8["lp"]), q8["produced"])
            for line in q8["lp"]:
                self.assertTrue(all(math.isfinite(float(value.split(":", 1)[-1]))
                                    for value in line.split()[2:]))
        self.assertEqual(outputs["1"][0]["tokens"], outputs["1"][-1]["tokens"])

    def test_native_mtp_sampled_rejection(self):
        prompt = ",".join(map(str, range(1030, 1161)))
        requests = [
            f"GEN 16 temperature=0.6 top_p=1.0 top_k=0 min_p=0.005 seed=42 logprobs=4 {prompt}",
            f"GEN 16 temperature=0.6 top_p=0.95 top_k=40 min_p=0.005 seed=43 logprobs=4 {prompt}",
            f"GEN 16 temperature=0.6 top_p=1.0 top_k=0 min_p=0.005 seed=42 logprobs=4 {prompt}",
        ]
        by_graph = {}
        for graph in ("0", "1"):
            env = {"STRATA_M5_FAST_PF": "1", "STRATA_M5_KV_Q8": "1", "STRATA_M5_MTP": "1", "STRATA_M5_GRAPH": graph}
            log = run_engine(requests, spec=3, extra_env=env)
            results = protocol(log)
            self.assertEqual(len(results), len(requests), log)
            for r in results:
                self.assertEqual(r["finish"], "length", log)
                self.assertGreater(r["offered"], 0, log)
                self.assertGreater(r["accepted"], 0, log)
                self.assertEqual(len(r["lp"]), r["produced"])
                assert_lp_adjacency(self, r)
            self.assertEqual(results[0]["tokens"], results[-1]["tokens"])
            by_graph[graph] = results
        for a, b in zip(by_graph["0"], by_graph["1"]):
            for key in ("tokens", "lp", "accepted", "offered"):
                self.assertEqual(a[key], b[key], key)

    def test_hip_graph_replay(self):
        short = ",".join(map(str, range(1030, 1074)))
        long_prompt = ",".join(map(str, range(1030, 3076)))
        requests = [f"GEN 12 temperature=0 logprobs=3 {short}",
                    f"GEN 12 temperature=0 logprobs=3 {long_prompt}",
                    f"GEN 12 temperature=0 logprobs=3 {short}"]
        for spec, q8 in ((0, "0"), (3, "1")):
            cmd = engine_command(spec)
            cmd[cmd.index("--max-context") + 1] = "4096"
            cmd[cmd.index("--prefill") + 1] = "512"
            logs = []
            for enabled in ("0", "1"):
                env = engine_env({"STRATA_M5_GRAPH": enabled, "STRATA_M5_EP": "1", "STRATA_M5_KV_Q8": q8,
                                  "STRATA_M5_MTP": "1" if spec else "0"})
                result = subprocess.run(cmd, input="\n".join(requests) + "\n",
                                        capture_output=True, text=True, env=env, timeout=100)
                self.assertEqual(result.returncode, 0, result.stderr)
                logs.append(result.stdout + result.stderr)
            self.assertNotIn("M5GRAPH capture", logs[0])
            for variant in (0, 1):
                tag = f"M5GRAPH capture dev=0 part=target rows={spec + 1} variant={variant} "
                self.assertEqual(logs[1].count(tag), 1, logs[1])
            tag_peer = f"M5GRAPH capture dev=1 part=target rows={spec + 1} variant=0 "
            self.assertEqual(logs[1].count(tag_peer), 1, logs[1])
            if spec:
                self.assertIn("part=draft", logs[1])
            plain, replay = map(protocol, logs)
            self.assertEqual(len(plain), len(requests))
            self.assertEqual(len(replay), len(requests))
            for a, b in zip(plain, replay):
                self.assertGreater(b["produced"], 0)
                assert_lp_adjacency(self, b)
                for key in ("tokens", "lp", "finish", "accepted", "offered"):
                    self.assertEqual(a[key], b[key], key)

    @unittest.skipUnless(os.environ.get("STRATA_M5_TEST_EP") == "1", "requires bidirectional BAR1 P2P")
    def test_expert_parallel(self):
        prompt = ",".join(map(str, range(1030, 1161)))
        requests = [f"GEN 16 temperature=0 logprobs=3 {prompt}",
                    "GEN 8 temperature=0 logprobs=3 1,3,21424,4",
                    f"GEN 16 temperature=0 logprobs=3 {prompt}"]
        for spec in (0, 3):
            env = {"STRATA_M5_GRAPH": "0", "STRATA_M5_KV_Q8": str(int(bool(spec))),
                   "STRATA_M5_MTP": str(int(bool(spec))), "STRATA_M5_EP": "1"}
            ref = protocol(run_engine(requests, spec=spec, extra_env=env))
            env["STRATA_M5_GRAPH"] = "1"
            log = run_engine(requests, spec=spec, extra_env=env)
            self.assertIn("M5EP primary=", log)
            actual = protocol(log)
            self.assertEqual(len(ref), len(requests))
            self.assertEqual(len(actual), len(requests))
            for a, b in zip(ref, actual):
                self.assertGreater(b["produced"], 1)
                assert_lp_adjacency(self, b)
                for key in ("tokens", "lp", "finish", "accepted", "offered"):
                    self.assertEqual(a[key], b[key], key)
            for line in log.splitlines():
                if line.startswith("DONE "):
                    parts, total = line.split("vram=")[1].split()[0].split("/")
                    local, peer = map(int, parts.split("+"))
                    self.assertGreater(min(local, peer), 0)
                    self.assertEqual(local + peer, int(total))
                    self.assertEqual(int(total) % (28 * 10 * (spec + 1)), 0)

    @unittest.skipUnless(os.environ.get("STRATA_M5_TEST_EP") == "1", "requires bidirectional BAR1 P2P")
    def test_fast_dsa_ring_replay(self):
        ids = [str(100 + (i * 37) % 50000) for i in range(2417)]
        requests = [f"GEN 12 temperature=0 logprobs=2 {','.join(ids[:n])}"
                    for n in (2047, 2417)]
        ref = None
        for replay, ring in [(0, 0), (1, 256)]:
            cmd = engine_command(3)
            cmd[cmd.index("--max-context") + 1] = "3072"
            cmd[cmd.index("--prefill") + 1] = "512"
            cmd.extend(["--kv-resident", str(ring)])
            env = engine_env({"STRATA_M5_GRAPH": str(replay), "STRATA_M5_EP": "1",
                              "STRATA_M5_KV_Q8": "1", "STRATA_M5_MTP": "1",
                              "STRATA_M5_DENSE6_P8": "1", "STRATA_M5_FAST_INDEX": "1",
                              "STRATA_M5_TILED_ATTN": "1", "STRATA_M5_MTP_ADAPT": "0"})
            run = subprocess.run(cmd, input="\n".join(requests) + "\n", capture_output=True,
                                 text=True, env=env, timeout=300)
            self.assertEqual(run.returncode, 0, run.stderr)
            actual = protocol(run.stdout)
            self.assertEqual(len(actual), len(requests), run.stdout)
            for result in actual:
                self.assertGreater(result["produced"], 1)
                self.assertGreater(result["offered"], 0)
                assert_lp_adjacency(self, result)
            records = [r["events"] for r in actual]
            if ref is not None:
                self.assertEqual(records, ref)
            ref = records

    def test_graph_suffix_max_window(self):
        prefix = list(range(10, 22))
        prompt = prefix + [1] * 8 + prefix
        request = "GEN 18 temperature=0 logprobs=1 " + ",".join(map(str, prompt))
        env = {"STRATA_M5_GRAPH": "1", "STRATA_M5_MTP": "0",
               "STRATA_M5_LOGITS_FIXTURE": str(self.greedy_fixture)}
        log = run_engine([request, request], spec=7, extra_env=env)
        self.assertIn("part=target rows=8", log)
        results = protocol(log)
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertEqual(result["tokens"], [1] * 18)
            self.assertGreaterEqual(result["accepted"], 7)
            assert_lp_adjacency(self, result)

    @unittest.skipUnless(os.environ.get("STRATA_M5_TRACE_GRAPH") == "1", "requires rocprofv3")
    def test_hip_graph_runtime_calls(self):
        env = engine_env({"STRATA_M5_GRAPH": "1", "STRATA_M5_MTP": "1", "STRATA_M5_KV_Q8": "1"})
        with tempfile.TemporaryDirectory(prefix="m5-graph-") as directory:
            cmd = ["rocprofv3", "--hip-runtime-trace", "-f", "csv", "-d", directory, "-o", "m5",
                   "--", *engine_command(3)]
            trace_ep = env.get("STRATA_M5_EP") == "1"
            if trace_ep:
                cmd.insert(1, "--kernel-trace")
            result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=100,
                                    input="GEN 24 temperature=0 logprobs=3 1,3,21424,4\n")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("part=draft", result.stderr)
            self.assertIn("part=target", result.stderr)
            self.assertIn("part=head", result.stderr)
            traces = list(Path(directory).rglob("*hip_api_trace.csv"))
            self.assertEqual(len(traces), 1, result.stderr)
            with traces[0].open(newline="") as file:
                calls = [row["Function"] for row in csv.DictReader(file)]
            if trace_ep:
                with next(Path(directory).rglob("*kernel_trace.csv")).open(newline="") as file:
                    dispatches = sorted((int(row["Start_Timestamp"]), int(row["End_Timestamp"]),
                                         row["Agent_Id"], row["Kernel_Name"]) for row in csv.DictReader(file)
                                        if "k_exl3_matvec_expert_mul24" in row["Kernel_Name"] or
                                        "k_m5_moe_t1_pf" in row["Kernel_Name"] or
                                        "k_m5_moe_grouped_mr4" in row["Kernel_Name"] or
                                        "k_m5_ep_wait" in row["Kernel_Name"])
                first_wait = next(s for s, _, _, name in dispatches if "k_m5_ep_wait" in name)
                last_end = {}
                overlap = 0
                for start_ns, end_ns, agent, name in dispatches:
                    if start_ns < first_wait or "k_m5_ep_wait" in name:
                        continue
                    for other, prev in last_end.items():
                        if agent != other:
                            overlap += max(0, min(prev, end_ns) - start_ns)
                    last_end[agent] = end_ns
                self.assertEqual(len(last_end), 2)
                self.assertGreater(overlap, 0, "no concurrent expert GEMVs in decode")
        start = calls.index("hipGraphLaunch")
        end = len(calls) - calls[::-1].index("hipEventQuery")
        decode = calls[start:end]
        self.assertGreater(decode.count("hipGraphLaunch"), 6)
        self.assertFalse({fn for fn in decode if "Synchronize" in fn or "Malloc" in fn})

    def test_native_mtp_stop_then_eos(self):
        env = engine_env({"STRATA_M5_MTP": "1", "STRATA_M5_KV_Q8": "1",
                          "STRATA_M5_LOGITS_FIXTURE": str(self.greedy_fixture),
                          "STRATA_M5_VERIFY_LOGITS_FIXTURE": self.fixture("mtp-eos", [self.row(2)]),
                          "STRATA_M5_EMIT_DELAY_MS": "200"})
        proc = subprocess.Popen(engine_command(3), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        try:
            for cancel in (True, False):
                print("GEN 8 temperature=0 logprobs=1 1010,2020,3030", file=proc.stdin, flush=True)
                lines = read_until(proc, lambda line: line.startswith("T "), timeout=60)
                if cancel:
                    print("STOP", file=proc.stdin, flush=True)
                lines += read_until(proc, lambda line: line.startswith("DONE "), timeout=15)
                result = protocol("\n".join(lines))[0]
                self.assertEqual(result["finish"], "cancel" if cancel else "stop", lines)
                self.assertEqual(result["tokens"], [1] if cancel else [1, 2], lines)
                if not cancel:
                    self.assertGreater(result["offered"], 0)
                assert_lp_adjacency(self, result)
            print("QUIT", file=proc.stdin, flush=True)
            self.assertEqual(proc.wait(timeout=15), 0)
        finally:
            close_process(proc)

    def test_lp_off_parity_k0_kpositive_eos_and_strict_refusals(self):
        prompt = "1,1,1,1,1,1,1,1,1,1,1,1"
        log = run_engine([
            f"GEN 2 temperature=0 top_k=0 {prompt}",
            f"GEN 2 temperature=0 top_k=0 logprobs=-1 {prompt}",
            f"GEN 2 temperature=0 top_k=0 logprobs=0 {prompt}",
            f"GEN 2 temperature=0 top_k=0 logprobs=3 {prompt}",
            f"GEN 1 temperature=0 top_k=0 logprobs=21 {prompt}",
            f"GEN 1 temperature=0 top_k=0 logprobs=2 logprobs=3 {prompt}",
            f"BGEN 0 1 logprobs=2 {prompt}",
            f"GENI 1 logprobs=2 /tmp/opencode/unused-embeddings {prompt}",
        ], extra_env={"STRATA_M5_LOGITS_FIXTURE": str(self.greedy_fixture)})
        done = protocol(log)
        self.assertEqual(len(done), 4, log)
        baseline = (done[0]["tokens"], done[0]["finish"])
        self.assertEqual((done[1]["tokens"], done[1]["finish"]), baseline)
        self.assertEqual(done[1]["lp"], [])
        for request, k in ((done[2], 0), (done[3], 3)):
            self.assertEqual((request["tokens"], request["finish"]), baseline)
            self.assertEqual(len(request["lp"]), request["produced"])
            assert_lp_adjacency(self, request)
            for line in request["lp"]:
                self.assertEqual(len(line.split()) - 3, k)
        self.assertIn("ERR invalid value for GEN key 'logprobs': '21'", log)
        self.assertIn("ERR duplicate GEN key 'logprobs'", log)
        self.assertIn("serial GENI logprobs are unsupported", log)
        self.assertEqual(log.count("ERR "), 4, log)

        eos_fixture = self.fixture("eos", [self.row(2)])
        eos_log = run_engine([f"GEN 4 temperature=0 top_k=0 logprobs=2 {prompt}"],
                             extra_env={"STRATA_M5_LOGITS_FIXTURE": eos_fixture})
        eos = protocol(eos_log)[0]
        self.assertEqual(eos["tokens"], [2], eos_log)
        self.assertEqual(eos["finish"], "stop", eos_log)
        self.assertEqual(eos["produced"], 1, eos_log)
        self.assertEqual(len(eos["lp"]), 1, eos_log)
        assert_lp_adjacency(self, eos)

    def test_prompt_and_conv_cache_parity(self):
        p512 = [str(100 + (i * 41) % 40000) for i in range(512)]
        p_turn2 = p512 + ["2001", "2002", "2003"]
        p_other = [str(5000 + (i * 19) % 20000) for i in range(512)]
        requests = [
            f"GEN 8 temperature=0 logprobs=2 {','.join(p512)}",
            f"GEN 8 temperature=0 logprobs=2 {','.join(p_turn2)}",
            f"GEN 8 temperature=0 logprobs=2 {','.join(p_other)}",
            f"GEN 8 temperature=0 logprobs=2 {','.join(p512 + ['3001', '3002'])}",
        ]
        cmd = engine_command(2)
        cmd[cmd.index("--max-context") + 1] = "2048"
        cmd[cmd.index("--prefill") + 1] = "512"
        cmd.extend(["--kv-resident", "256"])

        def run_arm(cache_on):
            env = engine_env({"STRATA_M5_GRAPH": "1", "STRATA_M5_EP": "1",
                              "STRATA_M5_KV_Q8": "1", "STRATA_M5_MTP": "1",
                              "STRATA_M5_PROMPT_CACHE": "6" if cache_on else "0",
                              "STRATA_M5_CONV_CACHE_MIB": "512" if cache_on else "0"})
            run = subprocess.run(cmd, input="\n".join(requests) + "\n", capture_output=True,
                                 text=True, env=env, timeout=240)
            self.assertEqual(run.returncode, 0, run.stderr)
            return protocol(run.stdout), run.stdout

        cold, _ = run_arm(False)
        warm, warm_out = run_arm(True)
        for c, w in zip(cold, warm):
            self.assertEqual(w["tokens"], c["tokens"], warm_out)
            self.assertEqual(w["lp"], c["lp"], warm_out)
        done_lines = [l.split() for l in warm_out.splitlines() if l.startswith("DONE ")]
        self.assertEqual(int(done_lines[1][8]), 512, warm_out)
        self.assertEqual(int(done_lines[3][8]), 512, warm_out)

    def test_incremental_park_and_dsa_append(self):
        prefix = [str(100 + (i*37) % 50000) for i in range(2048)]
        other = [str(8000 + (i*29) % 20000) for i in range(512)]
        requests = [f"GEN 6 temperature=0 logprobs=3 {','.join(ids)}"
                    for ids in (prefix[:1024], prefix, other, prefix + ["17", "23"])]
        cmd = engine_command(2)
        cmd[cmd.index("--max-context")+1] = "3072"
        cmd[cmd.index("--prefill")+1] = "512"
        cmd.extend(["--kv-resident", "256"])
        ref = None
        for flag in ("0", "1"):
            env = engine_env({"STRATA_M5_GRAPH": "1", "STRATA_M5_EP": "1",
                              "STRATA_M5_KV_Q8": "1", "STRATA_M5_MTP": "1",
                              "STRATA_M5_PROMPT_CACHE": "6", "STRATA_M5_CONV_CACHE_MIB": "512",
                              "STRATA_M5_CACHE_TRACE": "1", "STRATA_M5_CONV_REUSE": flag,
                              "STRATA_M5_INDEX_APPEND": flag, "STRATA_M5_COMPACT_DSA": flag})
            run = subprocess.run(cmd, input="\n".join(requests)+"\n", capture_output=True,
                                 text=True, env=env, timeout=300)
            self.assertEqual(run.returncode, 0, run.stderr)
            actual = protocol(run.stdout)
            self.assertEqual(len(actual), len(requests), run.stdout)
            reused = [int(l.split("kv_reused_bytes=")[1].split()[0])
                      for l in run.stderr.splitlines() if "kv_reused_bytes=" in l]
            self.assertEqual(any(reused), flag == "1", run.stderr)
            done = [l.split() for l in run.stdout.splitlines() if l.startswith("DONE ")]
            self.assertEqual(int(done[-1][8]), 2048, run.stdout)
            events = [r["events"] for r in actual]
            if ref is not None:
                self.assertEqual(events, ref)
            ref = events

    def test_spec_all_partial_and_first_rejection_use_only_live_rows(self):
        prompt = "1,3,4,5,1,3,4,5,1,3,4,5"
        base = self.fixture("spec-base", [self.row(1, 1.0)])
        cases = []
        all_rows = [self.row(3, 1.0), self.row(4, 2.0), self.row(5, 3.0), self.row(1, 4.0),
                    self.row(6, 5.0)] + [self.row(7 + row, 6.0 + row) for row in range(3)]
        cases.append(("all", all_rows, 6, [1, 3, 4, 5, 1, 6], 4, [0, 1, 2, 3, 4]))
        partial_rows = [self.row(3, 1.0), self.row(4, 2.0), self.row(9, 3.0)] + [
            self.row(10 + row, 4.0 + row) for row in range(5)
        ]
        cases.append(("partial", partial_rows, 4, [1, 3, 4, 9], 2, [0, 1, 2]))
        first_rows = [self.row(9, 1.0)] + [self.row(10 + row, 2.0 + row) for row in range(7)]
        cases.append(("first", first_rows, 2, [1, 9], 0, [0]))
        for name, rows, max_new, tokens, accepted, live_rows in cases:
            with self.subTest(case=name):
                verify = self.fixture(f"spec-{name}", rows)
                log = run_engine([
                    f"GEN {max_new} temperature=0 top_k=0 logprobs=3 {prompt}",
                ], spec=4, extra_env={"STRATA_M5_LOGITS_FIXTURE": base,
                                      "STRATA_M5_VERIFY_LOGITS_FIXTURE": verify})
                request = protocol(log)[0]
                self.assertEqual(request["tokens"], tokens, log)
                self.assertEqual(request["finish"], "length", log)
                self.assertEqual(request["accepted"], accepted, log)
                self.assertEqual(request["offered"], 4, log)
                self.assertEqual(len(request["lp"]), len(tokens), log)
                assert_lp_adjacency(self, request)
                expected_rows = [None] + live_rows
                for line, fixture_row in zip(request["lp"], expected_rows):
                    fields = line.split()
                    value = 1.0 if fixture_row is None else 1.0 + fixture_row
                    expected = self.expected_single_spike_lp(value)
                    self.assertTrue(math.isclose(float(fields[2]), expected,
                                                rel_tol=3e-12, abs_tol=2e-10),
                                    (name, line, expected))
                    self.assertEqual(len(fields) - 3, 3)

    def test_nonfinite_lp_window_emits_no_lp_or_token(self):
        prompt = "1,2,3"
        log = run_engine([
            f"GEN 2 temperature=0 top_k=0 logprobs=3 {prompt}",
            f"GEN 2 temperature=1 top_k=0 logprobs=3 seed=123 {prompt}",
            f"GEN 2 temperature=1 top_k=0 logprobs=3 seed=124 penalty_repeat=1.2 {prompt}",
        ], extra_env={"STRATA_M5_INJECT_NONFINITE": "1"})
        for request in protocol(log):
            self.assertEqual(request["produced"], 0, log)
            self.assertEqual(request["tokens"], [], log)
            self.assertEqual(request["lp"], [], log)
            self.assertEqual(request["finish"], "nonfinite", log)

    @unittest.skipUnless(os.environ.get("STRATA_M5_LOGPROB_BENCH") == "1",
                         "opt-in short real-request LP overhead benchmark")
    def test_lp_overhead_benchmark(self):
        env = engine_env()
        for name in ("STRATA_M5_LOGITS_FIXTURE", "STRATA_M5_VERIFY_LOGITS_FIXTURE",
                     "STRATA_M5_INJECT_NONFINITE", "STRATA_M5_EMIT_DELAY_MS"):
            env.pop(name, None)
        proc = subprocess.Popen(engine_command(0), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
        times = {False: [], True: []}
        deltas = []
        try:
            def one(on, max_new=4):
                key = " logprobs=3" if on else ""
                request = f"GEN {max_new} temperature=0 top_k=0{key} 1,2,3,1,2,3,1,2,3,1,2,3\n"
                started = time.perf_counter()
                proc.stdin.write(request)
                proc.stdin.flush()
                lines = read_until(proc, lambda line: line.startswith("DONE "))
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                parsed = protocol("\n".join(lines))[0]
                return elapsed_ms, parsed

            one(False, 2)
            one(True, 2)
            for pair in range(6):
                order = (False, True) if pair % 2 == 0 else (True, False)
                measured = {}
                for on in order:
                    elapsed, parsed = one(on)
                    times[on].append(elapsed)
                    measured[on] = parsed
                self.assertEqual(measured[False]["tokens"], measured[True]["tokens"])
                self.assertEqual(measured[False]["finish"], measured[True]["finish"])
                deltas.append(times[True][-1] - times[False][-1])
            proc.stdin.close()
            proc.wait(timeout=30)
        finally:
            close_process(proc)
        for on in (False, True):
            self.assertEqual(len(times[on]), 6)
        off, on = times[False], times[True]
        print("M5LPBENCH pairs=6 "
              f"off_median_ms={statistics.median(off):.3f} off_range_ms={min(off):.3f}..{max(off):.3f} "
              f"on_median_ms={statistics.median(on):.3f} on_range_ms={min(on):.3f}..{max(on):.3f} "
              f"paired_delta_median_ms={statistics.median(deltas):.3f} "
              f"paired_delta_range_ms={min(deltas):.3f}..{max(deltas):.3f}", flush=True)

    def test_stop_between_accepted_drafts_discards_unused_lp(self):
        prompt = "1,3,4,5,1,3,4,5,1,3,4,5"
        base = self.fixture("stop-base", [self.row(1, 1.0)])
        verify = self.fixture("stop-verify", [
            self.row(3, 1.0), self.row(4, 2.0), self.row(5, 3.0), self.row(1, 4.0),
            self.row(6, 5.0), self.row(7, 6.0), self.row(8, 7.0), self.row(9, 8.0),
        ])
        proc = subprocess.Popen(engine_command(4), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1,
                                env=engine_env({"STRATA_M5_LOGITS_FIXTURE": base,
                                                "STRATA_M5_VERIFY_LOGITS_FIXTURE": verify,
                                                "STRATA_M5_EMIT_DELAY_MS": "200"}))
        lines = []
        try:
            proc.stdin.write(f"GEN 8 temperature=0 top_k=0 logprobs=2 {prompt}\n")
            proc.stdin.flush()
            lines += read_until(proc, lambda line: line.startswith("T "))
            lines += read_until(proc, lambda line: line.startswith("T "))
            proc.stdin.write("STOP\n")
            proc.stdin.flush()
            lines += read_until(proc, lambda line: line.startswith("DONE "))
            proc.stdin.close()
            proc.wait(timeout=30)
            stderr = proc.stderr.read()
            request = protocol("\n".join(lines))[0]
            self.assertEqual(request["tokens"], [1, 3], "\n".join(lines) + stderr)
            self.assertEqual(request["finish"], "cancel", "\n".join(lines) + stderr)
            self.assertEqual(request["produced"], 2, "\n".join(lines) + stderr)
            self.assertEqual(len(request["lp"]), 2, "\n".join(lines) + stderr)
            assert_lp_adjacency(self, request)
        finally:
            close_process(proc)


if __name__ == "__main__":
    unittest.main()
