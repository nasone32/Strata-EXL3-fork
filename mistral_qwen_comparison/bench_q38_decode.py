"""Reproduce the two-GPU Qwen3.8 decode experiments in report 14."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import bench_launch as bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--df2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spec", type=int, default=6)
    parser.add_argument("--swaps", type=int, choices=[32, 64])
    parser.add_argument("--grouped", action="store_true")
    parser.add_argument("--cpu-singletons", type=int, choices=range(9), default=0)
    parser.add_argument("--profile", action="store_true")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, str(bench.ROOT / "tools/run_exl3.py"), "--dry-run",
           "--engine-bin", str(bench.ROOT / "build-qwen-exl3-hip/strata"),
           "--model-dir", str(a.model), "--gpu", "0,1", "--peer-device", "1",
           "--reserve", "640", "--peer-reserve", "1700", "--cpu", "on" if a.cpu_singletons else "off",
           "--enable-p2p", "--resident", "all", "--max-context", "250000",
           "--prefill", "8192", "--draft", "dflash2", "--dflash2-dir", str(a.df2),
           "--spec", str(a.spec), "--prompt-cache", "12", "--prompt-cache-every", "8192"]
    cfg = json.loads(subprocess.check_output(cmd))["config"]
    cfg["env"]["STRATA_EXL3_P2P_CPU_SINGLETONS"] = str(a.cpu_singletons)
    cfg["env"].update(STRATA_EXL3_PEER_DEVICE_OUT="0", STRATA_EXL3_VERIFY_HITS="0")
    if a.swaps:
        cfg["args"] += ["--adapt-every", "1", "--peer-adapt-swaps", str(a.swaps)]
    if a.profile:
        for key in ("VERIFY_PROFILE", "DECODE_TIMING", "SPLIT_TIMING", "COMMIT_TIMING",
                    "EXL3_PROF", "SPEC_DEPTH"):
            cfg["env"]["STRATA_" + key] = "1"
    ids = bench.chats(cfg, "q38", bench.tokenizer(cfg, "q38"))
    order = [(i, j) for i in range(3 if a.profile else 4) for j in (0, 1)]
    if a.grouped:
        order.sort(key=lambda pair: pair[1])
    with bench.engine(cfg, a.out / "engine.log") as io, (a.out / "runs.jsonl").open("w") as f:
        for rep, task in order:
            start = time.monotonic_ns()
            r = bench.serial(io, ids[task], 64000)
            r.update(start=start, end=time.monotonic_ns(), rep=rep, task=task)
            print(json.dumps(r), file=f, flush=True)
            print(rep, task, r["tokens"], round(1000 * r["tokens"] / r["tg_ms"], 2), flush=True)


if __name__ == "__main__":
    main()
