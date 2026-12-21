#!/usr/bin/env python3
"""Opt-in Mistral top-k-off sampler and loaded-engine A/B benchmark.

Requires STRATA_M5_BENCH=1 and the real/flat float32 rows (defaults in /tmp/opencode).  Prints median isolated
kernel/host times and loaded request wall times, and writes a JSON report.  This is a measurement driver, not a
default unit test; it never silently substitutes a 64-token cap for top_k=0.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile
import time

try:
    from tools.test_mistral5_topk_off import Case, ordered_distribution, parse_results, write_cases
except ImportError:
    from test_mistral5_topk_off import Case, ordered_distribution, parse_results, write_cases

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("STRATA_M5_BINARY", ROOT / "build-qwen-exl3-hip" / "strata"))
MODEL = Path(os.environ.get("STRATA_MISTRAL5_MODEL",
    "./models/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw"))
REAL = Path(os.environ.get("STRATA_M5_REAL_LOGITS", "/tmp/opencode/m5-real-logits.f32"))
FLAT = Path(os.environ.get("STRATA_M5_FLAT_LOGITS", "/tmp/opencode/m5-flat130.f32"))
REPORT = Path(os.environ.get("STRATA_M5_BENCH_REPORT", "/tmp/opencode/m5-topk-off-bench.json"))


def environment(extra=None):
    env = dict(os.environ)
    rocm = Path("/opt/rocm/core-7.14/lib")
    if rocm.is_dir():
        env["LD_LIBRARY_PATH"] = str(rocm) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    if extra:
        env.update(extra)
    return env


def read_row(path):
    data = path.read_bytes()
    if len(data) % 4:
        raise ValueError(f"{path}: not float32 data")
    return list(struct.unpack(f"<{len(data) // 4}f", data))


def isolated_benchmark(tmp):
    real, flat = read_row(REAL), read_row(FLAT)
    cases = []
    for i in range(7):
        seed = 7000 + i
        cases += [
            Case(f"real_new_{i}", "device", [real], min_p=0.005, seed=seed),
            Case(f"real_old_{i}", "positive_device", [real], top_k=64, min_p=0.005, seed=seed),
            Case(f"flat_new_{i}", "device", [flat], min_p=0.5, seed=seed),
            Case(f"flat_old_{i}", "positive_device", [flat], top_k=64, min_p=0.5, seed=seed),
            Case(f"real_host_new_{i}", "host", [real], top_p=0.75, min_p=0.05, temperature=0.8, seed=seed),
            Case(f"real_host_old_{i}", "positive_host", [real], top_k=64, top_p=0.75,
                 min_p=0.05, temperature=0.8, seed=seed),
        ]
    small = [[0.0] * 130 for _ in range(8)]
    for i in range(7):
        cases += [
            Case(f"small_new_{i}", "device", small, seed=8000 + i),
            Case(f"small_old_{i}", "positive_device", small, top_k=64, seed=8000 + i),
        ]
    path = tmp / "bench-cases.bin"
    write_cases(path, cases)
    run = subprocess.run([str(BINARY), "--exl3", str(MODEL)],
                         env=environment({"STRATA_M5_SAMPLER_CASES": str(path)}),
                         capture_output=True, text=True, timeout=600)
    if run.returncode:
        raise AssertionError(run.stdout + run.stderr)
    results, _, _, times = parse_results(run.stdout)
    report = {"isolated": {}, "supports": {}, "picks": {}}
    for prefix in ("real_new", "real_old", "flat_new", "flat_old",
                   "real_host_new", "real_host_old", "small_new", "small_old"):
        values = [times[(f"{prefix}_{i}", 0)] for i in range(7)]
        picks = [value for (name, _), value in results.items() if name.startswith(prefix + "_")]
        report["isolated"][prefix] = {"median_ms": statistics.median(values), "min_ms": min(values),
                                      "max_ms": max(values), "samples_ms": values}
        report["picks"][prefix] = picks
        print(f"M5BENCH isolated {prefix}: median={statistics.median(values):.3f} ms "
              f"min={min(values):.3f} max={max(values):.3f} picks={picks}")
    new_support = ordered_distribution(real, Case("support_new", "host", [real], min_p=0.005))[0]
    old_support = ordered_distribution(real, Case("support_old", "host", [real], top_k=64, min_p=0.005))[0]
    report["supports"]["real_new"] = len(new_support)
    report["supports"]["real_old"] = len(old_support)
    report["supports"]["real_different"] = new_support != old_support
    report["supports"]["flat_new"] = 130
    report["supports"]["flat_old"] = 64
    print(f"M5BENCH supports real new={len(new_support)} old={len(old_support)} different={new_support != old_support}; "
          "flat new=130 old=64")
    if new_support == old_support:
        raise AssertionError("real benchmark row does not distinguish full from capped support")
    if not any(token >= 64 for token in report["picks"]["flat_new"]):
        raise AssertionError("flat full-vocabulary picks never exceeded ID 63")
    if set(report["picks"]["flat_new"]) == set(report["picks"]["flat_old"]):
        raise AssertionError("flat old/new pick sets do not differ")
    return report


class LoadedSession:
    def __init__(self, name, fixture=None):
        self.name = name
        self.log_path = Path(f"/tmp/opencode/m5-bench-{name}.log")
        self.log = open(self.log_path, "w+")
        extra = {"STRATA_M5_LOGITS_FIXTURE": str(fixture)} if fixture else None
        self.proc = subprocess.Popen([
            str(BINARY), "--exl3", str(MODEL), "--serve", "--max-context", "256", "--prefill", "64",
            "--spec", "0", "--peer-device", "1", "--reserve", "640", "--peer-reserve", "1700"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1,
            env=environment(extra))
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise AssertionError(f"{name}: engine exited before READY; see {self.log_path}")
            if line.startswith("READY "):
                break

    def request(self, text):
        begin = time.perf_counter()
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()
        tokens = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise AssertionError(f"{self.name}: engine exited during request; see {self.log_path}")
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            elif line.startswith("DONE "):
                fields = line.split()
                wall_ms = (time.perf_counter() - begin) * 1000.0
                return {"wall_ms": wall_ms, "prompt_ms": float(fields[3]), "decode_ms": float(fields[4]),
                        "finish": fields[5], "tokens": tokens}

    def close(self):
        self.proc.stdin.close()
        rc = self.proc.wait(timeout=600)
        self.log.close()
        if rc:
            raise AssertionError(f"{self.name}: exit {rc}; see {self.log_path}")


def loaded_benchmark(report):
    loaded = {}
    for name, fixture, min_p in (("real", None, 0.005), ("flat", FLAT, 0.5)):
        session = LoadedSession(name, fixture)
        try:
            pairs = []
            for i in range(7):
                pair = {}
                for label, top_k in (("old", 64), ("new", 0)):
                    request = (f"GEN 1 temperature=1.0 top_p=1.0 top_k={top_k} min_p={min_p} "
                               f"seed={9000 + i} 1,2,3")
                    pair[label] = session.request(request)
                pairs.append(pair)
            summary = {}
            for label in ("old", "new"):
                walls = [pair[label]["wall_ms"] for pair in pairs]
                prompts = [pair[label]["prompt_ms"] for pair in pairs]
                picks = [pair[label]["tokens"][0] for pair in pairs if pair[label]["tokens"]]
                summary[label] = {"median_wall_ms": statistics.median(walls),
                                  "median_prompt_ms": statistics.median(prompts),
                                  "walls_ms": walls, "prompt_ms_samples": prompts, "picks": picks}
                print(f"M5BENCH loaded {name} {label}: median wall={statistics.median(walls):.3f} ms "
                      f"median DONE prompt={statistics.median(prompts):.3f} ms picks={picks}")
            summary["pick_sets_differ"] = set(summary["old"]["picks"]) != set(summary["new"]["picks"])
            loaded[name] = summary
            if name == "flat":
                if not any(token >= 64 for token in summary["new"]["picks"]):
                    raise AssertionError("loaded flat new path never sampled beyond ID 63")
                if not summary["pick_sets_differ"]:
                    raise AssertionError("loaded flat old/new pick sets are identical")
        finally:
            session.close()
    report["loaded"] = loaded
    return report


def main():
    if os.environ.get("STRATA_M5_BENCH") != "1":
        raise SystemExit("set STRATA_M5_BENCH=1 to run the opt-in GPU benchmark")
    for path in (BINARY, REAL, FLAT, MODEL / "config.json"):
        if not path.is_file():
            raise SystemExit(f"missing benchmark input: {path}")
    with tempfile.TemporaryDirectory() as directory:
        report = isolated_benchmark(Path(directory))
    loaded_benchmark(report)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"M5BENCH report {REPORT}")


if __name__ == "__main__":
    main()
