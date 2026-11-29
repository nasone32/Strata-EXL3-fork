#!/usr/bin/env python3
"""Serial decode against DFly2 speculative decoding in the native strata-hy4 runner.

For one token prompt the runner is started once without --draft and once per draft block; the
emitted ids must be identical, and with the runner's logits journal (HY4_LOGITS_JOURNAL) every
serial decode step's full logits row must be the same bits as the speculative window row that
evaluated the same token at the same position.  Acceptance, how the run ended and the paired
timings are the runner's own reports, printed as a table.  No GPU, model or drafter is needed here:
the runs are the caller's.

    python tools/hy4_spec_parity.py --engine build/strata-hy4 --model <exl3-dir> --draft <exl3-dir> \\
        --tokens-file prompt.txt --generate 48 --blocks 2,4,8 --arg "--gpu 0" --journal --outdir ev

--draft takes what the runner takes: the EXL3 checkpoint directory, or the official BF16 sidecar
file.  --forced-token ID sets HY4_SPEC_DRAFT_TOKEN (every draft becomes ID), the runner's test hook
for the all-rejected path.  --arg is passed to every run, --spec-arg only to the speculative ones.

With --expert-adapt among those arguments the runtime expert placement is on, and parity with serial
decode is not a property of that mode: a verify window computes its rows under the placement at its
start, where serial decode has already moved experts.  The tool then reports the ids, the route
counters and the logits rows against the serial run without failing on a difference.  Two things are
still held.  Under --forced-token every round commits its anchor alone, so the ids must equal the
serial run's.  And with HY4_ADAPT_SYNC=1 in the environment the runner lands every fill at each safe
point, the placement depends on the committed routes alone, and under --forced-token the route
counters, the logits rows and the whole --adapt-log (each run's journal is kept beside its other
files: every decision, and the runner's closing summary line with its counters and digests) must
equal the serial run's too.  As the runner ships, those three come apart where a fill's copy lands at
another moment in the two runs; they are then reported, not held.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys

PROMPT = re.compile(r"Hy4 Flash: prompt (\d+) tokens in ([\d.]+) s; decode (\d+) (?:steps|tokens(?: \((\d+) rounds\))?) in ([\d.]+) s")
SPEC = re.compile(r"Hy4 spec: (\d+) rounds, (\d+) proposals, (\d+) accepted \(([\d.]+)%, (\d+) perfect rounds\), (\d+) bonus tokens; drafter ([\d.]+) ms/round, verify ([\d.]+); ended by (.+?)\s*$")


def read_ids(path: Path) -> list[int]:
    return [int(t) for t in path.read_text().split()]


def run(engine: str, model: str, ids: list[int], generate: int, threads: int, out: Path, tag: str,
        journal: Path | None, extra: list[str], forced: int | None) -> dict:
    """One runner start; the ids go in on stdin, the ids and the reports come back."""
    # Each --arg / --spec-arg value is split like a shell word, so "--gpu 0" and "--expert-cache 160" work.
    cmd = [engine, model, "--tokens", "-", "--generate", str(generate), "--threads", str(threads),
           *(part for value in extra for part in shlex.split(value))]
    env = dict(os.environ)
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")
    if journal is not None:
        if journal.exists():
            journal.unlink()
        env["HY4_LOGITS_JOURNAL"] = str(journal)
    if forced is not None:
        env["HY4_SPEC_DRAFT_TOKEN"] = str(forced)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{tag}.ids", "w") as stdout, open(out / f"{tag}.err", "w") as stderr:
        child = subprocess.run(cmd, input=" ".join(map(str, ids)) + "\n", text=True, stdout=stdout, stderr=stderr,
                               env=env)
    text = (out / f"{tag}.err").read_text()
    report = {"tag": tag, "exit": child.returncode, "ids": read_ids(out / f"{tag}.ids")}
    for line in text.splitlines():
        m = PROMPT.search(line)
        if m:
            steps, rounds = int(m.group(3)), m.group(4)
            seconds = float(m.group(5))
            report.update(prompt_tokens=int(m.group(1)), prefill_s=float(m.group(2)), decode_s=seconds,
                          rounds=int(rounds) if rounds else None, steps=steps,
                          tok_s=(steps if rounds is None else steps) / seconds if seconds > 0 else 0.0)
        m = SPEC.search(line)
        if m:
            report.update(proposals=int(m.group(2)), accepted=int(m.group(3)), accepted_pct=float(m.group(4)),
                          perfect=int(m.group(5)), bonus=int(m.group(6)), drafter_ms=float(m.group(7)),
                          verify_ms=float(m.group(8)), ended=m.group(9))
        if line.startswith("Hy4 expert routes:"):
            report["routes"] = line.split(":", 1)[1].strip()
        if line.startswith("Hy4 EXL3: runtime placement:"):
            report["placement"] = line.split(":", 2)[2].strip()
        if line.startswith("Hy4 DFly2:"):
            report["drafter"] = line.split(":", 1)[1].strip()
    if child.returncode != 0:
        report["last"] = text.strip().splitlines()[-1] if text.strip() else ""
    return report


ROW = struct.Struct("<qqqQ")   # position, token, vocabulary, context (FNV-1a over history[0..position])


def read_journal(path: Path) -> dict[tuple[int, int, int], bytes]:
    """(position, token, context) -> the row's logits bytes.  A rejected draft's row and the same
    token at the same position under the accepted context have different contexts: two rows."""
    rows: dict[tuple[int, int, int], bytes] = {}
    if not path.exists():   # a run that evaluated no decode position writes no journal
        return rows
    data = path.read_bytes()
    at = 0
    while at < len(data):
        pos, token, n, context = ROW.unpack_from(data, at)
        at += ROW.size
        row = data[at:at + 4 * n]
        at += 4 * n
        if len(row) != 4 * n:
            raise ValueError(f"{path}: a truncated journal row at byte {at}")
        key = (pos, token, context)
        if key in rows and rows[key] != row:
            raise ValueError(f"{path}: two different logits rows for one position, token and context: {key}")
        rows[key] = row
    return rows


def compare_journals(serial: Path, spec: Path) -> tuple[str, bool]:
    """Every serial row must be the same bits as a window row with the same position, token and context."""
    a, b = read_journal(serial), read_journal(spec)
    missing = [k for k in a if k not in b]
    differing = [k for k in a if k in b and a[k] != b[k]]
    same = len(a) - len(missing) - len(differing)
    first, last = (min(k[0] for k in a), max(k[0] for k in a)) if a else (None, None)
    text = (f"journal: {len(a)} serial rows (positions {first}..{last}), {len(b)} window rows; {same} serial rows "
            f"are the same bits as the window row of the same token, position and context, {len(differing)} differ, "
            f"{len(missing)} have no such window row; {len(b) - same} window rows lie off the serial path")
    return text, bool(a) and not missing and not differing


def compare_adapt_logs(serial: Path, spec: Path) -> tuple[str, bool]:
    """The --adapt-log of a serial run and of a speculative one, whole: every decision line, then the
    summary line the runner writes at the end (the counters and the usage and residency digests)."""
    a, b = serial.read_text().splitlines(), spec.read_text().splitlines()
    if a == b:
        return (f"adapt log: identical to the serial run's, {sum(not x.startswith('#') for x in a)} decisions "
                f"and the same end state"), True
    first = next((i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) + 1)

    def end(lines: list[str]) -> str:
        if lines and lines[-1].startswith("# hy4 adapt log end:"):
            return lines[-1].replace("# hy4 adapt log end: ", "")
        return "no end line (the run did not finish)"

    return (f"adapt log: DIFFERS from the serial run's at line {first} of {len(a)} and {len(b)}; "
            f"serial: {end(a)}; speculative: {end(b)}"), False


def adaptive(extra: list[str], serial_report: dict | None = None) -> bool:
    """Whether runtime expert placement (--expert-adapt) is active in these runs."""
    tokens = [part for value in extra for part in shlex.split(value)]
    if "--no-expert-adapt" in tokens:
        return False
    if "--expert-adapt" in tokens:
        return True
    return bool(serial_report and serial_report.get("placement") is not None)


def sha(ids: list[int]) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True, help="the runner's model: GGUF shard or EXL3 checkpoint directory")
    ap.add_argument("--draft", required=True, help="EXL3 checkpoint directory or the BF16 DFly2 sidecar file")
    ap.add_argument("--tokens", help="the prompt's token ids, space separated")
    ap.add_argument("--tokens-file", type=Path, help="the prompt's token ids, whitespace separated")
    ap.add_argument("--generate", type=int, default=48)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--spec-threads", type=int, default=None, help="--spec-threads for the drafter")
    ap.add_argument("--blocks", default="4", help="draft blocks to test, e.g. 2,4,8 (the anchor included)")
    ap.add_argument("--arg", action="append", default=[], metavar="ARGS",
                    help='engine arguments for every run, e.g. --arg "--gpu 0" (repeatable)')
    ap.add_argument("--spec-arg", action="append", default=[], metavar="ARGS",
                    help="engine arguments for the speculative runs only (repeatable)")
    ap.add_argument("--forced-token", type=int, default=None, help="HY4_SPEC_DRAFT_TOKEN: every draft becomes this id")
    ap.add_argument("--journal", action="store_true", help="compare the full logits rows through HY4_LOGITS_JOURNAL")
    ap.add_argument("--adapt-log", action="store_true",
                    help="with --expert-adapt in --arg: keep each run's --adapt-log and compare each speculative "
                         "one with the serial run's")
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()
    ids = [int(t) for t in (args.tokens_file.read_text().split() if args.tokens_file else args.tokens.split())]
    if not ids:
        ap.error("an empty prompt")
    blocks = [b if b == "auto" else int(b) for b in args.blocks.split(",")]
    forced = args.forced_token

    def journal(name):
        return args.outdir / f"{name}.journal" if args.journal else None

    def adapt(name):
        return [f"--adapt-log {args.outdir / (name + '.adapt.log')}"] if args.adapt_log else []

    def placement(report):
        return f"placement: {report['placement']}" if report.get("placement") is not None else ""

    serial = run(args.engine, args.model, ids, args.generate, args.threads, args.outdir, "serial",
                 journal("serial"), args.arg + adapt("serial"), None)
    failed = serial["exit"] != 0
    placed = adaptive(args.arg + args.spec_arg, serial)
    # HY4_ADAPT_SYNC: the runner lands every fill at each safe point, so no decision depends on when
    # a copy landed; under forced rejection the speculative run must then equal the serial one whole.
    sync = os.environ.get("HY4_ADAPT_SYNC") not in (None, "", "0")
    print(f"the runtime placement (--expert-adapt) is {'on: parity with serial decode is not a property of it, '
          'and is held only under forced rejection' if placed else 'off'}"
          f"{'; HY4_ADAPT_SYNC: every fill lands at each safe point' if sync else ''}")
    print(f"{'arm':<12} {'exit':>4} {'ids':>16} {'tok/s':>6} {'decode s':>8} {'rounds':>6} {'accept':>7}  ended")
    print(f"{'serial':<12} {serial['exit']:>4} {sha(serial['ids']):>16} {serial.get('tok_s', 0):>6.2f} "
          f"{serial.get('decode_s', 0):>8.2f} {'-':>6} {'-':>7}  {serial.get('last', '')[:60]}")
    if serial.get("placement") is not None:
        print(f"             {placement(serial)}")
    for block in blocks:
        name = f"spec_b{block}" + (f"_forced{forced}" if forced is not None else "")
        extra = args.arg + args.spec_arg + adapt(name) + [f"--draft {args.draft}", f"--spec-block {block}"]
        if args.spec_threads is not None:
            extra.append(f"--spec-threads {args.spec_threads}")
        spec = run(args.engine, args.model, ids, args.generate, args.threads, args.outdir, name, journal(name),
                   extra, forced)
        same = spec["ids"] == serial["ids"]
        # The ids are held except with the runtime placement and the drafter's own drafts; the route
        # counters, the logits rows and the --adapt-log only when every fill lands at a safe point.
        strict = forced is not None or not placed
        exact = strict and (sync or not placed)
        failed |= spec["exit"] != 0 or (strict and not same)
        print(f"{name:<12} {spec['exit']:>4} {sha(spec['ids']):>16} {spec.get('tok_s', 0):>6.2f} "
              f"{spec.get('decode_s', 0):>8.2f} {str(spec.get('rounds', '-')):>6} "
              f"{spec.get('accepted_pct', 0):>6.1f}%  {spec.get('ended', spec.get('last', '')[:60])}"
              f"{'' if same else '   IDS DIFFER FROM SERIAL' if strict else '   ids differ from serial (not held with the runtime placement)'}")
        if spec["exit"] == 0:
            why = ("" if exact else "  (as the runner ships: a fill's copy landing at another moment moves a "
                                    "decision; HY4_ADAPT_SYNC=1 compares exactly)" if strict and placed
                  else "  (not held with the runtime placement)")
            print(f"             {spec.get('proposals', 0)} proposals, {spec.get('accepted', 0)} accepted, "
                  f"{spec.get('perfect', 0)} perfect rounds, {spec.get('bonus', 0)} bonus tokens; drafter "
                  f"{spec.get('drafter_ms', 0):.1f} ms/round, verify {spec.get('verify_ms', 0):.1f} ms/round; "
                  f"routes: {spec.get('routes', '?')}")
            if serial.get("routes") is not None and spec.get("routes") is not None and serial["routes"] != spec["routes"]:
                print(f"             ROUTE COUNTERS DIFFER FROM SERIAL{why}: {spec['routes']}")
                failed |= exact
            if spec.get("placement") is not None:
                print(f"             {placement(spec)}")
            if args.adapt_log:
                line, ok = compare_adapt_logs(Path(f"{args.outdir}/serial.adapt.log"), Path(f"{args.outdir}/{name}.adapt.log"))
                print(f"             {line}")
                failed |= exact and not ok
            if args.journal:
                line, ok = compare_journals(journal("serial"), journal(name))
                print(f"             {line}{'' if ok else why}")
                failed |= exact and not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
