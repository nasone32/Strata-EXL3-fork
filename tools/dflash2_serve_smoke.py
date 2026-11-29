#!/usr/bin/env python3
"""tools/dflash2_serve_smoke.py - a --serve run with --draft dflash2 against a target-only reference.

Starts the modified engine twice in serve mode - once WITH the compressed DFlash2 drafter, once
target-only (no drafter flags, same window) - and sends the same two greedy requests to both:
a fresh request and a continuation of that whole conversation (the conversation-cache restore
path).  Checked, in order:
  - READY, T lines and DONE for both requests; every id a valid vocabulary id, counts as asked,
  - the fresh request reuses NO prompt tokens (reuse 0) and reads the whole prompt,
  - the continuation reuses prompt tokens (the restore path ran) and reads only the remainder,
  - the drafter drafted on both requests: accepted/offered > 0 and < offered (partial rejection),
  - OUTPUT CORRECTNESS: the DFlash2 requests' ids match the target-only reference token for token.
    The reference is probed twice; if it does not reproduce, that arm is INCONCLUSIVE (exit 1) with
    the instability recorded - never a silent pass,
  - no MTP loaded: the --mtp flag is passed a NONEXISTENT sentinel directory (if the engine ever
    read it, the start would fail loudly) and the log says it is ignored,
  - --batch-mtp beside --draft dflash2 is refused.

Artifacts in --output (default /tmp/opencode/dflash2-serve/, outside the repository).
"""
import argparse
import os
import pathlib
import re
import select
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
SENTINEL_MTP = "/nonexistent-mtp-sentinel/rt"

def tokens_for(kind, tokenizer):
    r = subprocess.run([sys.executable, str(HERE / "dflash2_smoke_tokens.py"), kind,
                        "--tokenizer", tokenizer],
                       capture_output=True, text=True, check=True)
    return r.stdout.strip().split(",")

class Engine:
    def __init__(self, args, log_path, rocm_lib, evidence_dir=None):
        env = dict(os.environ)
        if rocm_lib:
            env["LD_LIBRARY_PATH"] = rocm_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        env.update(STRATA_EXL3_STAGE_INLINE="0", STRATA_EXL3_CPU_TIER="0", STRATA_PREFILL_CPU_SHARE="0")
        self.log = open(log_path, "w")
        self.evidence = pathlib.Path(evidence_dir) if evidence_dir else None
        self.p = subprocess.Popen([str(a) for a in args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, env=env, text=True, bufsize=1)

    def until(self, pattern, timeout, quiet=False):
        buf = ""
        deadline = time.time() + timeout
        while time.time() < deadline:
            ready, _, _ = select.select([self.p.stdout], [], [], max(0.0, deadline - time.time()))
            if not ready:
                break
            line = self.p.stdout.readline()
            if not line:
                break
            buf += line
            if not quiet:
                print("  >", line.rstrip())
            if re.search(pattern, line):
                return buf
        raise AssertionError(f"timed out waiting for /{pattern}/; got:\n{buf[-800:]}")

    def gen(self, max_new, prompt, tag):
        self.p.stdin.write(f"GEN {max_new} {prompt}\n")
        self.p.stdin.flush()
        out = self.until(r"^DONE", 600, quiet=True)
        toks = [int(x) for x in re.findall(r"^T (\d+)$", out, re.M)]
        done = next(l for l in out.splitlines() if l.startswith("DONE "))
        f = done.split()
        # DONE <generated> <prompt_tokens> <ms> <ms> <stop> <accepted> <offered> <reused> <hits>
        #     <look> <ram> <file> <fileMB> <read_n> <offload> [chain]
        assert len(f) >= 16, f"{tag}: short DONE line: {done!r}"
        if self.evidence:   # keep the stdout evidence the assertions ran on (the log is stderr only)
            (self.evidence / f"{tag}.txt").write_text(
                " ".join(str(t) for t in toks) + "\nDONE " + " ".join(f[1:]) + "\n")
        return toks, dict(generated=int(f[1]), prompt_tokens=int(f[2]),
                          accepted=int(f[6]), offered=int(f[7]), reused=int(f[8]),
                          read=int(f[14]))
    def stop(self):
        try:
            if self.p.poll() is None:
                self.p.stdin.write("STOP\n")
                self.p.stdin.flush()
            self.p.wait(timeout=90)
        except (subprocess.TimeoutExpired, BrokenPipeError):
            if self.p.poll() is None:
                self.p.terminate()
            self.p.wait(timeout=30)
        finally:
            self.log.close()

def serve_args(a, drafter):
    args = [a.engine, "--exl3", a.model, "--ple-exl3", f"{a.model}/ngram_embedding.safetensors",
            "--serve", "--gpu", "0", "--no-pool", "--adapt-swaps", "0",
            "--spec", "4", "--prefill", "1024", "--max-context", "8192", "--prompt-cache", "6"]
    if drafter:
        # the sentinel rides ONLY with --draft dflash2 (whose --mtp clearing is under test): a
        # nonexistent directory that the engine must never open - it would fail the start loudly
        args += ["--draft", "dflash2", "--draft-model", a.drafter, "--mtp", SENTINEL_MTP]
    return args

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--rocm-lib", help="the ROCm lib dir to prepend to LD_LIBRARY_PATH (default: inherit)")
    ap.add_argument("--output", default="/tmp/opencode/dflash2-serve")
    a = ap.parse_args()
    out = pathlib.Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    code = tokens_for("code", a.tokenizer)
    prompt1 = ",".join(code)

    def one_round(label):
        """Start the engine (DFlash2 when label says so), run the two requests, return the outputs."""
        print(f"[{label}] starting the engine ...")
        eng = Engine(serve_args(a, drafter=(label == "dflash2")), out / f"serve-{label}.log", a.rocm_lib,
                     evidence_dir=out)
        try:
            eng.until(r"^READY", 900, quiet=True)
            t1, d1 = eng.gen(24, prompt1, f"{label}-fresh")
            suffix = tokens_for("code", a.tokenizer)  # placeholder, replaced below by the real turn
            # the whole first conversation (prompt + every generated id) plus a real chat turn
            turn = subprocess.run([sys.executable, str(HERE / "dflash2_smoke_tokens.py"), "prose",
                                   "--tokenizer", a.tokenizer],
                                  capture_output=True, text=True, check=True).stdout.strip()
            prompt2 = prompt1 + "," + ",".join(str(x) for x in t1) + "," + turn
            t2, d2 = eng.gen(16, prompt2, f"{label}-restored")
            # an UNRELATED conversation in the SAME process: the ring must start over (the extended
            # stale rule) - asserted through the engine's own cold marker on the dflash2 round
            other = tokens_for("prose", a.tokenizer)
            t3, d3 = eng.gen(8, ",".join(other), f"{label}-unrelated") if label == "dflash2" else (None, None)
            return t1, d1, t2, d2, t3, d3, len(turn.split(","))
        finally:
            eng.stop()

    # the target-only reference, probed TWICE: identity claims need a reproducible reference
    r1, rd1, r2, rd2, _, _, turn_n = one_round("reference-1")
    print(f"[reference-1] fresh {len(r1)} tokens; restored {len(r2)} tokens")
    r1b, _, r2b, _, _, _, _ = one_round("reference-2")
    print(f"[reference-2] fresh {len(r1b)} tokens; restored {len(r2b)} tokens")
    reproducible = (r1 == r1b and r2 == r2b)
    print(f"[reference] {'reproduces' if reproducible else 'DOES NOT reproduce'}")

    t1, d1, t2, d2, t3, d3, _ = one_round("dflash2")
    print(f"[dflash2] fresh {len(t1)} tokens; restored {len(t2)} tokens; unrelated {len(t3)} tokens")

    blocked = []
    # structural: counts, read/reuse, drafting with partial rejection
    assert d1["generated"] == 24 and d1["prompt_tokens"] == len(code), f"fresh counts: {d1}"
    assert d1["reused"] == 0, f"the fresh request reused prompt tokens: {d1}"
    assert d1["read"] == len(code), f"the fresh request did not read the whole prompt: {d1}"
    assert d1["offered"] > 0 and 0 < d1["accepted"] < d1["offered"], f"fresh drafting: {d1}"
    print(f"[fresh] reuse 0, read {d1['read']}, drafts accepted {d1['accepted']} of {d1['offered']}")
    assert d2["generated"] == 16, f"restored counts: {d2}"
    assert d2["reused"] > 0, f"the continuation reused nothing (the restore path did not run): {d2}"
    assert d2["reused"] + d2["read"] == d2["prompt_tokens"], f"restored reuse+read != prompt: {d2}"
    assert d2["offered"] > 0 and 0 < d2["accepted"] < d2["offered"], f"restored drafting: {d2}"
    print(f"[restored] reused {d2['reused']}, read {d2['read']}, drafts accepted {d2['accepted']} of {d2['offered']}")
    assert t3 and d3["generated"] == 8, f"unrelated counts: {d3}"
    assert d3["offered"] > 0, f"the unrelated request drafted nothing (the cold ring is no excuse): {d3}"

    # output correctness against the reference
    if reproducible:
        if t1 != r1 or t2 != r2:
            for name, got, want in (("fresh", t1, r1), ("restored", t2, r2)):
                if got != want:
                    for i in range(min(len(got), len(want))):
                        if got[i] != want[i]:
                            print(f"[{name}] MISMATCH at {i}: reference {want[i]}, dflash2 {got[i]}")
                            break
                    blocked.append(f"{name}: identity mismatch")
            print(f"[identity] MISMATCH - blockers: {blocked}")
        else:
            print(f"[identity] OK - both requests match the target-only reference ({len(t1)} + {len(t2)} tokens)")
    else:
        print("[identity] INCONCLUSIVE: the target-only reference does not reproduce - recorded as a blocker")
        blocked.append("serve reference unstable")

    # no MTP: the sentinel was never read (the engine would have failed to start) and the log says so
    log = (out / "serve-dflash2.log").read_text()
    assert "--mtp is ignored" in log, "the inherited --mtp was not reported ignored"
    assert "dflash2: bound to the target's embedding" in log, "the drafter did not bind"
    for marker in ("mtp.bind", "512 experts", "mtp: the"):
        assert marker not in log, f"an MTP load path ran anyway ({marker!r} in the log)"
    print("[no-mtp] the sentinel --mtp dir was never read; the log reports it ignored; the drafter bound")
    # the extended cold rule: the unrelated request in a warm process must have started the ring over
    # (exactly once: the fresh and restored requests continue their own lineage)
    cold_n = log.count("the ring starts over for this request")
    assert cold_n == 1, f"the unrelated request did not start the ring cold ({cold_n} marker(s) in the log)"
    print("[cold-ring] the unrelated conversation started the ring over (1 marker); the restored request kept its lineage")

    # --batch-mtp beside --draft dflash2 must be refused
    env = dict(os.environ)
    if a.rocm_lib:
        env["LD_LIBRARY_PATH"] = a.rocm_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    r = subprocess.run([str(a.engine), "--exl3", a.model, "--ple-exl3", f"{a.model}/ngram_embedding.safetensors",
                        "--serve", "--gpu", "0", "--spec", "4", "--batch", "2", "--batch-mtp",
                        "--draft", "dflash2", "--draft-model", a.drafter],
                       capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode != 0 and "--batch" in r.stderr, \
        f"--batch-mtp with dflash2 was not refused (exit {r.returncode})"
    print("[refuse] --batch-mtp beside --draft dflash2 refused as documented")

    if blocked:
        print(f"INCONCLUSIVE / FAILED - blockers: {blocked} (artifacts in {out})")
        sys.exit(1)
    print(f"PASS (artifacts in {out})")

if __name__ == "__main__":
    main()
