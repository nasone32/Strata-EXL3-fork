#!/usr/bin/env python3
"""tools/dflash2_smoke.py - the essential real-model checks for --draft dflash2 (docs/EXL3.md).

Greedy runs of the EXL3 target with and without the compressed DFlash2 drafter on one GPU:
  1. token-for-token identity of the OUTPUT ids at --spec 4 AND --spec 8 (the wider window runs the
     top-k / selector at 7 draft rows; spec 4 only exercises 3) against the PRE-CHANGE binary's own
     target-only VERIFY-WINDOW path (--spec N --suffix-draft 0) - the matched arithmetic path: the
     engine's window and plain-decode paths round differently at near-ties (measured on the
     pre-change binary itself, see prose-diagnosis artifacts), so plain decode is NOT a valid
     reference for a window run.  The drafter only proposes - the verify window decides - so a
     difference against the matched reference is a correctness bug, never draft quality,
  2. the drafter actually drafts: a positive offered count, partial rejection (accepted strictly
     between 0 and the window), and the acceptance telemetry printed,
  3. a > 2048-token fresh prompt (the drafter's ring window refills from the prompt taps),
  4. the default path: the same engine binary WITHOUT the dflash2 flags must match the pre-change
     binary token for token (MTP mode when --mtp is given).

Identity is asserted against a two-run reproducibility probe of the window-path reference; if it
does not reproduce, or the candidate mismatches it, that arm is INCONCLUSIVE and the whole run
FAILS (exit 1) with the instability recorded - an unexplained mismatch is never a pass, and a
retry that happens to match does not explain anything (a diagnostic pair may be recorded for the
report, but the blocker stands until the cause is established).

Every comparison asserts non-empty outputs; equality of two empty lists is a failure here.
Usage: python tools/dflash2_smoke.py --engine BIN --baseline BIN --model DIR --drafter DIR
       --tokenizer DIR [--tokens N] [--prompt code|prose] [--mtp DIR] [--output DIR]
Artifacts land in --output (default /tmp/opencode/dflash2-smoke/<prompt>/, outside the repository).
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

def tokens_for(kind, tokenizer):
    r = subprocess.run([sys.executable, str(HERE / "dflash2_smoke_tokens.py"), kind,
                        "--tokenizer", tokenizer],
                       capture_output=True, text=True, check=True)
    ids = r.stdout.strip().split(",")
    assert ids and ids != [""] and all(x.lstrip("-").isdigit() for x in ids), "tokenizer output malformed"
    return ids

def run(engine, args, tag, out_dir, rocm_lib, timeout=2400):
    assert engine and isinstance(args, list) and all(isinstance(x, str) for x in args)
    env = dict(os.environ)
    if rocm_lib:
        env["LD_LIBRARY_PATH"] = rocm_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env.update(STRATA_EXL3_STAGE_INLINE="0", STRATA_EXL3_CPU_TIER="0", STRATA_PREFILL_CPU_SHARE="0")
    r = subprocess.run([str(engine), *args], capture_output=True, text=True, env=env, timeout=timeout)
    (out_dir / f"{tag}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    if r.returncode != 0:
        print(f"FAIL {tag}: exit {r.returncode}\n{r.stderr[-1500:]}")
        sys.exit(1)
    out = re.search(r"^output\s+: (.+)$", r.stdout, re.M)
    spec = re.search(r"^speculation\s+(.+)$", r.stdout, re.M)
    assert out is not None and out.group(1).strip() != "", f"{tag}: no output ids"
    ids = [int(x) for x in out.group(1).split()]
    assert all(0 <= i < 248320 for i in ids), f"{tag}: an output id is outside the vocabulary"
    return ids, (spec.group(1).strip() if spec else "")

def telemetry(spec_line, tag):
    m = re.search(r"rounds of (\d+), drafts accepted (\d+) of (\d+) \(([\d.]+)\), ([\d.]+) tokens per round",
                  spec_line)
    assert m, f"{tag}: no speculation telemetry: '{spec_line}'"
    offered, accepted = int(m.group(3)), int(m.group(2))
    tpr = float(m.group(5))
    assert offered > 0, f"{tag}: the drafter offered no drafts"
    assert accepted > 0, f"{tag}: the drafter accepted nothing (0% acceptance is a bug, not bad luck)"
    assert accepted < offered, f"{tag}: every draft accepted - partial rejection was never exercised"
    assert tpr > 1.0, f"{tag}: tokens per round <= 1 - the drafts never reached a window"
    return spec_line

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="the modified strata binary")
    ap.add_argument("--baseline", required=True, help="the saved pre-change strata binary")
    ap.add_argument("--model", required=True, help="the target EXL3 model directory")
    ap.add_argument("--drafter", required=True, help="the DFlash2 drafter directory")
    ap.add_argument("--tokenizer", required=True, help="the pack tokenizer directory")
    ap.add_argument("--mtp", help="an MTP rt directory for the default-path check (skipped when omitted)")
    ap.add_argument("--rocm-lib", help="the ROCm lib dir to prepend to LD_LIBRARY_PATH (default: inherit)")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--prompt", default="code", choices=("code", "prose"))
    ap.add_argument("--output", default="/tmp/opencode/dflash2-smoke")
    a = ap.parse_args()
    out_root = pathlib.Path(a.output)
    out_dir = out_root / a.prompt
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    blocked = []

    def battery(kind, tokens_n):
        """One prompt's battery: a two-run reference probe PER WINDOW WIDTH, then the spec-4 and
        spec-8 dflash2 runs.  The reference is the PRE-CHANGE binary's own TARGET-ONLY VERIFY-WINDOW
        path (--spec N --suffix-draft 0, no drafter anywhere): the measured-correct comparison path,
        because the engine's window arithmetic and its plain single-token arithmetic round differently
        (measured: the pre-change binary's own --spec 4 output and its own plain decode diverge at a
        near-tie token on this build, deterministically - artifacts under prose-diagnosis/).  Identity
        is required in full; an unreproducible reference marks the arm INCONCLUSIVE and blocks."""
        ids = tokens_for(kind, a.tokenizer)
        base = ["--exl3", a.model, "--ple-exl3", f"{a.model}/ngram_embedding.safetensors",
                "--tokens", ",".join(ids), "--gpu", "0", "--no-pool", "--adapt-swaps", "0",
                "--max-new", str(tokens_n)]
        for spec in (4, 8):
            ref_args = [*base, "--spec", str(spec), "--suffix-draft", "0"]
            p1, _ = run(a.baseline, ref_args, f"ref-{kind}-s{spec}-1", out_dir, a.rocm_lib)
            p2, _ = run(a.baseline, ref_args, f"ref-{kind}-s{spec}-2", out_dir, a.rocm_lib)
            results[f"{kind}_s{spec}_reference_reproducible"] = p1 == p2
            results[f"{kind}_s{spec}_reference_len"] = len(p1)
            if p1 != p2:
                common = 0
                while common < min(len(p1), len(p2)) and p1[common] == p2[common]:
                    common += 1
                print(f"[{kind} spec {spec}] INCONCLUSIVE: the window-path reference does not "
                      f"reproduce (matches {common} token(s)) - recorded as a blocker")
                blocked.append(f"{kind}-spec{spec}: reference unstable from token {common}")
                results[f"{kind}_s{spec}_reference_common_prefix"] = common
                continue
            got, spec_line = run(a.engine, [*base, "--spec", str(spec), "--draft", "dflash2",
                                            "--draft-model", a.drafter], f"df2-{kind}-s{spec}",
                                 out_dir, a.rocm_lib)
            if got != p1:
                pos = next((i for i in range(min(len(got), len(p1))) if got[i] != p1[i]), -1)
                print(f"    spec {spec}: MISMATCH at {pos} - INCONCLUSIVE (a diagnostic pair follows, "
                      f"for the record only)")
                c_ref, _ = run(a.baseline, ref_args, f"ref-{kind}-s{spec}-diag", out_dir, a.rocm_lib)
                c_got, _ = run(a.engine, [*base, "--spec", str(spec), "--draft", "dflash2",
                                          "--draft-model", a.drafter], f"df2-{kind}-s{spec}-diag",
                               out_dir, a.rocm_lib)
                results[f"{kind}_spec{spec}_mismatch_at"] = pos
                results[f"{kind}_spec{spec}_mismatch_target_token"] = p1[pos] if pos >= 0 else None
                results[f"{kind}_spec{spec}_mismatch_df2_token"] = got[pos] if pos >= 0 else None
                if c_got == c_ref and c_ref == p1:
                    print(f"    diagnostic pair matches - the mismatch did not repeat (cause NOT "
                          f"established - still a blocker)")
                    results[f"{kind}_spec{spec}_flip_observed"] = True
                else:
                    pos2 = next((i for i in range(min(len(c_got), len(c_ref))) if c_got[i] != c_ref[i]), -1)
                    print(f"    diagnostic pair ALSO mismatches (at {pos2}) - a deterministic divergence")
                    results[f"{kind}_spec{spec}_mismatch_repeated"] = True
                blocked.append(f"{kind}-spec{spec}: identity mismatch at {pos} (cause unestablished)")
                continue
            print(f"[{kind} spec {spec}] identity OK ({len(got)} tokens, window-path reference)")
            print(f"    {telemetry(spec_line, f'{kind}-spec{spec}')}")
            results[f"{kind}_spec{spec}"] = spec_line

    battery("code", a.tokens)                     # the mandatory identity battery
    if a.prompt != "code":
        battery(a.prompt, a.tokens)

    # a > 2048-token FRESH prompt (not a cached continuation): the ring window must refill from the
    # taps.  The reference is the same window-path form as the battery's (pre-change binary,
    # --spec 4 --suffix-draft 0, target-only).  A short common prefix is INCONCLUSIVE, not a pass.
    long_ids = tokens_for("long", a.tokenizer)
    n_long = len(long_ids)
    assert n_long > 2048, f"the long prompt is only {n_long} tokens"
    long_args = ["--exl3", a.model, "--ple-exl3", f"{a.model}/ngram_embedding.safetensors",
                 "--tokens", ",".join(long_ids), "--gpu", "0", "--no-pool", "--adapt-swaps", "0",
                 "--max-new", "48"]
    print(f"[long] fresh prefill of {n_long} tokens ...")
    lp1, _ = run(a.baseline, [*long_args, "--spec", "4", "--suffix-draft", "0"], "ref-long-1", out_dir, a.rocm_lib)
    lp2, _ = run(a.baseline, [*long_args, "--spec", "4", "--suffix-draft", "0"], "ref-long-2", out_dir, a.rocm_lib)
    if lp1 != lp2:
        common = 0
        while common < min(len(lp1), len(lp2)) and lp1[common] == lp2[common]:
            common += 1
        print(f"[long] INCONCLUSIVE: the reference does not reproduce (common prefix {common}) - recorded as a blocker")
        blocked.append(f"long: reference unstable from token {common} (prefix {common})")
        results["long_reference_common_prefix"] = common
    else:
        print(f"    the reference reproduces ({len(lp1)} tokens)")
        got, spec_line = run(a.engine, [*long_args, "--spec", "4", "--draft", "dflash2",
                                        "--draft-model", a.drafter], "df2-long", out_dir, a.rocm_lib)
        if got != lp1:
            pos = next((i for i in range(min(len(got), len(lp1))) if got[i] != lp1[i]), -1)
            print(f"    MISMATCH at {pos} - INCONCLUSIVE (a diagnostic pair follows, for the record only)")
            c_ref, _ = run(a.baseline, [*long_args, "--spec", "4", "--suffix-draft", "0"], "ref-long-diag", out_dir, a.rocm_lib)
            c_got, c_spec = run(a.engine, [*long_args, "--spec", "4", "--draft", "dflash2",
                                           "--draft-model", a.drafter], "df2-long-diag", out_dir, a.rocm_lib)
            results["long_mismatch_at"] = pos
            if c_got == c_ref and c_ref == lp1:
                print(f"    diagnostic pair matches - the mismatch did not repeat (an observed flip; "
                      f"cause NOT established - still a blocker)")
                results["long_flip_observed"] = True
            else:
                pos2 = next((i for i in range(min(len(c_got), len(c_ref))) if c_got[i] != c_ref[i]), -1)
                print(f"    diagnostic pair ALSO mismatches (at {pos2}) - a deterministic divergence")
                results["long_mismatch_repeated"] = True
            blocked.append(f"long: identity mismatch at {pos} (cause unestablished)")
        else:
            print(f"    identity OK ({len(got)} tokens)")
            print(f"    {telemetry(spec_line, 'long')}")
            results["long"] = spec_line

    # the default path: the modified engine without the new flags must match the pre-change binary
    code_ids = tokens_for("code", a.tokenizer)
    code_args = ["--exl3", a.model, "--ple-exl3", f"{a.model}/ngram_embedding.safetensors",
                 "--tokens", ",".join(code_ids), "--gpu", "0", "--no-pool", "--adapt-swaps", "0",
                 "--max-new", "32"]
    if a.mtp and pathlib.Path(a.mtp).is_dir():
        print("[default] MTP mode, modified binary vs pre-change binary ...")
        mtp_args = [*code_args, "--spec", "4", "--mtp", a.mtp, "--spec-min-p", "0.5"]
        want, _ = run(a.baseline, mtp_args, "ref-mtp", out_dir, a.rocm_lib)
        got, _ = run(a.engine, mtp_args, "new-mtp", out_dir, a.rocm_lib)
        if want != got or not want:
            print("    MISMATCH")
            blocked.append("default-mtp: identity mismatch")
        else:
            print(f"    identity OK ({len(want)} tokens)")
            results["mtp_default"] = "identical"
    print("[default] plain decode (no drafter), modified binary vs pre-change binary ...")
    want, _ = run(a.baseline, code_args, "ref-plain", out_dir, a.rocm_lib)
    got, _ = run(a.engine, code_args, "new-plain", out_dir, a.rocm_lib)
    if want != got or not want:
        print("    MISMATCH")
        blocked.append("default-plain: identity mismatch")
    else:
        print(f"    identity OK ({len(want)} tokens)")
        results["plain_default"] = "identical"

    results["blocked"] = blocked
    (out_dir / "result.json").write_text(json.dumps(results, indent=1))
    if blocked:
        print(f"INCONCLUSIVE / FAILED - blockers: {blocked} (artifacts in {out_dir})")
        sys.exit(1)
    print(f"PASS (artifacts in {out_dir})")

if __name__ == "__main__":
    main()
