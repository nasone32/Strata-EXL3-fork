"""Qwen4 single-slot, alternating full-EOS decode comparisons."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import bench_launch as bench


def run(a, case):
    draft, cards, kernels, reserve, inline, *balance = case.split("-")
    assert draft in ("mtp", "df2") and cards in ("1", "2")
    assert kernels in ("off", "gr", "mm", "on", "auto") and inline in ("0", "1", "auto")
    folder = a.out / case
    folder.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, "tools/run_exl3.py", "--dry-run",
           "--engine-bin", str(bench.ROOT / "build-qwen4-exl3-hip/strata"),
           "--model-dir", str(a.model), "--gpu", "0,1" if cards == "2" else "0",
            "--reserve", reserve, "--max-context", str(a.max_context), "--prefill", str(a.prefill),
           "--reasoning-effort", "xhigh", "--parallel", "1"]
    if cards == "2":
        cmd += ["--peer-device", "1", "--peer-reserve", "1700" if draft == "df2" else "640", "--cpu", "off"]
    if draft == "df2":
        cmd += ["--draft", "dflash2", "--dflash2-dir", str(a.df2), "--spec", "6"]
        if cards == "2":
            cmd += ["--enable-p2p"]
    if balance:
        cmd += ["--peer-balance", balance[0]]
    cfg = json.loads(subprocess.check_output(cmd))["config"]
    env = cfg["env"]
    if a.rdna_fast is not None:
        env["STRATA_EXL3_RDNA_FAST"] = a.rdna_fast
    if draft == "df2":
        env.update(STRATA_EXL3_PEER_DEVICE_OUT="0", STRATA_EXL3_VERIFY_HITS="0")
    if kernels != "auto":
        env["STRATA_GR_DOWN_CACHED"] = str(int(kernels in ("on", "gr")))
        env["STRATA_Q8_SPLIT_SUM"] = str(int(kernels in ("on", "mm")))
    if inline != "auto":
        env["STRATA_EXL3_P2P_INLINE_HITS"] = inline
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    ids = bench.chats(cfg, "q4", bench.tokenizer(cfg, "q4"))
    rates = [[], []]
    with bench.engine(cfg, folder / "engine.log") as io, (folder / "runs.jsonl").open("w") as f:
        if a.check_equal:
            log = (folder / "engine.log").read_text()
            if "peer subset: 5120 pairs" not in log or "128 primary, 128 peer" not in log or "P2P active:" not in log:
                raise RuntimeError(f"Expected 128/128 with P2P; see {folder}/engine.log")
        for rep in range(a.repeats + 1):
            for task, prompt in enumerate(ids):
                row = bench.serial(io, prompt, a.max_context - len(prompt) - 8)
                assert row["output"][-1] in (248044, 248046)
                print(json.dumps(dict(row, rep=rep, task=task)), file=f, flush=True)
                if rep:
                    rates[task].append(1000 * row["tokens"] / row["tg_ms"])
    print(case, [round(median(r), 2) for r in rates], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--df2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-context", type=int, default=65536)
    parser.add_argument("--prefill", type=int, default=8192)
    parser.add_argument("--rdna-fast", choices=("0", "1"))
    parser.add_argument("--check-equal", action="store_true", help="require an active 128/128 P2P placement")
    parser.add_argument("cases", nargs="+", help="draft-cards-kernels-reserve-inline[-balance]")
    args = parser.parse_args()
    for case in args.cases:
        run(args, case)
