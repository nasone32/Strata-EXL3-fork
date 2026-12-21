"""Local native EXL3 benchmarks. From the repository root:

.venv/bin/python mistral_qwen_comparison/bench_launch.py --out /tmp/opencode/bench20 pp tg

Use pp, tg or individual case names like nemo-1-tg16 and q38-2-batch.
Omit case names to refresh results.md. A completed trial is never appended twice.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from serve.server import engine_args, child_env, Service, ChatTemplate
from strata_tokenizer import Tokenizer
from tekken_tokenizer import TekkenTokenizer

MODELS = {"nemo": "NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw",
          "q38": "Qwen3.8-NEXT-exl3-4bpw", "q4": "qwen4-35B-exl3-4bpw"}
PROMPTS = ["give me a recipe for a good lasagna", "write a c code for bubblesort"]
CONTEXT = 65536
GROUPS = {
    "pp": [f"nemo-{cards}-pp{chunk}" for cards in (1, 2) for chunk in (512, 1024, 2048, 4096, 8192)] + ["q38-1-pp8192"],
    "tg": ["nemo-1-tg", "nemo-1-tg16", "nemo-2-tg", "nemo-2-batch",
           "q4-1-tg", "q4-2-tg", "q4-2-batch", "q38-1-tg", "q38-2-tg", "q38-2-batch"],
}


def check_idle():
    if subprocess.run(["systemctl", "--user", "is-active", "--quiet", "strata-nemochonk.service"]).returncode != 3:
        raise RuntimeError("NemoChonk service not confirmed inactive")


def config(args, family, cards, chunk, slots, reduced=False):
    model = args.models / MODELS[family]
    binary = ROOT / ("build-qwen4-exl3-hip" if family == "q4" else "build-qwen-exl3-hip") / "strata"
    flags = ["--model-dir", str(model), "--engine-bin", str(binary),
             "--gpu", "0,1" if cards == 2 else "0", "--reserve", "8832" if reduced else "640" if family != "q4" else "512",
             "--parallel", str(slots), "--max-context", str(CONTEXT)]
    if cards == 2:
        flags += ["--peer-device", "1", "--peer-reserve", "640" if family != "q38" else "1024"]
    if family == "nemo":
        flags += ["--family", "mistral5", "--prefill", str(chunk), "--spec", "2"]
        if getattr(args, "cpu_experts", None) is not None:
            flags += (["--cpu", "on", "--cpu-experts", str(args.cpu_experts),
                       "--cpu-threads", str(args.cpu_threads)] if args.cpu_experts else ["--cpu", "off"])
        if cards == 2:
            flags += ["--peer-p2p", "on"]
    if family == "q38":
        flags += ["--mtp-dir", str(args.mtp)]
    raw = subprocess.check_output([sys.executable, "tools/run_exl3.py", "--dry-run", *flags])
    cfg = json.loads(raw)["config"]
    if family == "nemo" and getattr(args, "cpu_isa", None):
        cfg["env"]["STRATA_EXL3_CPU_MAX_ISA"] = args.cpu_isa
    return cfg


def tokenizer(cfg, family):
    p = Path(cfg["tokenizer"])
    if family == "nemo":
        return TekkenTokenizer.from_dir(p)
    vocab = json.loads((p / "vocab.json").read_text())
    meta = json.loads((p / "tokenizer.json").read_text())
    return Tokenizer(sorted(vocab, key=vocab.get), (p / "merges.txt").read_text().split("\n"),
                     json.loads((p / "token_type.json").read_text()),
                     pre_pattern=meta.get("pre_pattern"), normalizer=meta.get("normalizer"))


def chats(cfg, family, tok):
    tpl = Path(cfg["tokenizer"]) / "chat_template.jinja"
    if family == "nemo":
        tpl = ROOT / "serve/chat_template_mistral5.jinja"
    svc = Service(None, tok, ChatTemplate(tpl if tpl.exists() else ROOT / "serve/chat_template.jinja"),
                  arch=cfg.get("arch", "qwen4exp"))
    kw = svc.family_template_kwargs({}, {"reasoning_effort": cfg["reasoning_effort"]}, "openai")
    return [svc.encode_prompt([{"role": "user", "content": prompt}], None, kw) for prompt in PROMPTS]


@contextlib.contextmanager
def engine(cfg, log):
    cmd = [cfg["exe"], "--serve", *engine_args(cfg)]
    with log.open("w") as err:
        print(json.dumps(cmd), file=err, flush=True)
        check_idle()
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, env=child_env(cfg), stderr=err) as proc:
            def read():
                line = proc.stdout.readline()
                if not line or line.startswith("ERR"):
                    raise RuntimeError(line.strip() or f"engine exited; see {log}")
                return line.strip()

            def send(command):
                check_idle()
                print(command, file=proc.stdin, flush=True)
            try:
                while True:
                    line = read()
                    print(line, file=err, flush=True)
                    if line.startswith("READY"):
                        break
                yield send, read
                print("QUIT", file=proc.stdin, flush=True)
                if proc.wait(timeout=60):
                    raise RuntimeError("unclean exit")
            finally:
                if proc.poll() is None:
                    proc.kill()


def serial(io, ids, n):
    send, read = io
    send(f"GEN {n} temperature=0 ckpt=0 " + ",".join(map(str, ids)))
    output = []
    first = last = None
    while True:
        line = read()
        if line.startswith("T "):
            last = time.monotonic()
            first = first or last
            output.append(int(line.split()[1]))
        if line.startswith("DONE "):
            f = line.split()
            if int(f[1]) != len(output) or f[5] not in ("length", "stop") or int(f[8]) != 0:
                raise RuntimeError(line)
            if n > 1 and f[5] != "stop":
                raise RuntimeError(f"incomplete generation: {line}")
            return dict(tokens=len(output), prompt=len(ids), pp_ms=float(f[3]), tg_ms=float(f[4]),
                        wall_ms=(last-first)*1000,
                        finish=f[5], accepted=int(f[6]), offered=int(f[7]), reused=int(f[8]), output=output)


def batch(io, ids):
    send, read = io
    cmd = ",".join(map(str, ids))
    send("\n".join(f"BGEN {b} {CONTEXT-len(ids)-8} temperature=0 ckpt=0 {cmd}" for b in range(4)))
    output = [[] for _ in range(4)]
    done = {}
    start = None
    count = 0
    admitted = 0
    while len(done) < 4:
        f = read().split()
        if not f:
            continue
        if f[0] == "T":
            output[admitted].append(int(f[1]))
        elif f[0] == "BADM":
            if f[2] != "1" or int(f[1]) != admitted:
                raise RuntimeError(f)
            admitted += 1
            if admitted == 4:
                start = time.monotonic()
        elif f[0] == "BT":
            output[int(f[1])].append(int(f[2]))
            if start is not None:
                count += 1
        elif f[0] == "BDONE":
            slot = int(f[1])
            if f[3] != "stop" or int(f[2]) != len(output[slot]) or not start:
                raise RuntimeError(f)
            done[slot] = f[3]
    return dict(tokens=count, slot_tokens=list(map(len, output)), prompt=len(ids),
                wall_ms=(time.monotonic()-start)*1000, finish=done, output=output)


def generation(io, ids, mode):
    for seq in ids:
        yield batch(io, seq) if mode == "batch" else serial(io, seq, CONTEXT-len(seq)-8)


def bench(args, name):
    family, cards, mode = name.split("-")
    path_json = args.out / (name+".jsonl")
    saved = [json.loads(line) for line in path_json.read_text().splitlines()] if path_json.exists() else []
    completed = {(r["trial"], r["prompt_index"]) for r in saved}
    targets = {(trial, j) for trial in range(args.repeats) for j in range(1 if mode.startswith("pp") else 2)}
    if targets <= completed:
        return
    chunk = int(mode[2:]) if mode.startswith("pp") else 1024
    cfg = config(args, family, int(cards), chunk, 4 if mode == "batch" else 1, mode == "tg16")
    if mode.startswith("pp"):
        tok = tokenizer(cfg, family)
        ids = tok.encode((ROOT / "docs/DETAILS.md").read_text()[:100000])[:16384]
        assert len(ids) == 16384
    else:
        tok = tokenizer(cfg, family)
        ids = chats(cfg, family, tok)
    print(time.strftime("%T"), name, flush=True)
    (args.out / (name+".config.json")).write_text(json.dumps(cfg, indent=2))
    with engine(cfg, args.out / (name+".log")) as io:
        for i in range(-1, args.repeats):
            if i >= 0 and not any(t == i for t,j in targets - completed):
                continue
            if mode.startswith("pp"):
                samples = [serial(io, [ids[0]+i+1, *ids[1:]], 1)]
            else:
                samples = generation(io, ids, mode)
            for j, row in enumerate(samples):
                if (i,j) in completed:
                    continue
                row.update(name=name, trial=i, prompt_index=j)
                if not mode.startswith("pp"):
                    outputs = row["output"] if mode == "batch" else [row["output"]]
                    for slot, seq in enumerate(outputs):
                        if seq[-1] not in ({2} if family == "nemo" else {248044,248046}):
                            raise ValueError(f"Unexpected final token {seq[-1]}")
                        path = args.out / f"{name}-{i}-{j}-{slot}.txt"
                        path.write_text(tok.decode(seq, skip_special_tokens=False) if family == "nemo" else tok.decode(seq))
                print({k:v for k,v in row.items() if k != "output"}, flush=True)
                with path_json.open("a") as out:
                    print(json.dumps(row), file=out)
                report(args.out)


def report(folder):
    """Generate an English progress table from completed samples only."""
    lines = ["# EXL3 PP16k and full-response generation", "",
             "Ryzen 9 7950X, 96 GiB RAM, RX 7900 XTX 24 GiB (gfx1100). "
             "GPU 0 is headless. GPU 1 drives the display. Context 65536, Q8, greedy sampling.",
             "", "## PP16k", "",
             "16384 model-specific IDs from docs/DETAILS.md with a different first token for every trial. "
             "One output token, no reused prefix. Rates exclude loading and generation.", "",
             "| Family | Cards | Chunk | Runs | Median ms | Median tok/s |",
             "|---|---:|---:|---:|---:|---:|"]
    tg = ["", "## Generation through EOS", "",
          "Prompts: " + " and ".join(f"`{p}`" for p in PROMPTS) + ". "
          "Default model reasoning included. Serial rates use DONE decode times. "
          "Batch rates count tokens emitted after the fourth admission through the last BDONE, "
          "divided by elapsed wall time. Each batch repeats the same prompt on four slots; "
          "identical requests can share expert work. Rates are aggregate, not per user.", "",
          "| Model | Cards | Mode | Prompt | Runs | Tokens per response (range) | Median s | Median tok/s |",
          "|---|---:|---|---|---:|---:|---:|---:|"]
    for case in GROUPS["pp"] + GROUPS["tg"]:
        path = folder / (case + ".jsonl")
        if not path.exists():
            continue
        family, cards, mode = path.stem.split("-")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for j in range(2):
            samples = [r for r in rows if r["trial"] >= 0 and r["prompt_index"] == j]
            if not samples:
                continue
            if mode.startswith("pp"):
                times = [r["pp_ms"] for r in samples]
                rate = statistics.median(16384000/t for t in times)
                lines.append(f"| {family} | {cards} | {mode[2:]} | {len(times)} | {statistics.median(times):.1f} | {rate:.1f} |")
            else:
                model = {"nemo":"NemoChonk 3.25", "q38":"Qwen3.8 4.05", "q4":"Qwen4 4.5"}[family]
                label = {"tg":"solo", "tg16":"solo, simulated 16 GiB", "batch":"parallel 4"}[mode]
                lengths = [n for r in samples for n in r.get("slot_tokens", [r["tokens"]])]
                times = [r.get("tg_ms",r["wall_ms"])/1000 for r in samples]
                rate = statistics.median(r["tokens"]/t for r,t in zip(samples,times))
                tg.append(f"| {model} | {cards} | {label} | {['lasagna','bubblesort'][j]} | {len(times)} | "
                          f"{min(lengths)}–{max(lengths)} | {statistics.median(times):.2f} | {rate:.2f} |")
    (folder / "results.md").write_text("\n".join(lines + tg) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path.home() / "models")
    parser.add_argument("--mtp", type=Path, default=Path.home() / "Strata-data/mtp/rt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu-experts", type=int, help="NemoChonk only; 0 forces GPU, use fresh --out per setting")
    parser.add_argument("--cpu-threads", type=int, default=14)
    parser.add_argument("--cpu-isa", choices=("avx2", "bw"))
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    failed = []
    for case in [item for key in args.cases for item in GROUPS.get(key, [key])]:
        if case not in GROUPS["pp"] + GROUPS["tg"]:
            parser.error(f"unknown benchmark case: {case}")
        try:
            bench(args, case)
        except Exception as exc:
            print(case, "FAILED", repr(exc), flush=True)
            failed.append(case)
            check_idle()
        report(args.out)
    report(args.out)
    if failed:
        sys.exit(f"Failed: {failed}")
