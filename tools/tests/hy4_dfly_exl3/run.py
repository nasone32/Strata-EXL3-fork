#!/usr/bin/env python3
"""tools/tests/hy4_dfly_exl3/run.py - the Hy4 Flash DFly2 drafter over both of its weight sources
(src/program/hy4_dfly*.hpp/.cpp).  No GPU, no llama.cpp, no download.

What it does, and what each part proves:

  BUILD   dfly_exl3_check.cpp twice: as a GGUF-only runner sees the drafter (no STRATA_HY4_EXL3)
          and with the checkpoint reader.  The scalar reference kernel is compiled the way the
          runner's library builds it (no -mavx2/-mfma).
  1  numeric self-test    every BF16 / fp16 bit pattern through the widening kernels against the
          repo's own converters, the batched product against one row at a time, the float->fp16
          rounding against kernels::f16_from_f32.
  2  BF16 reference regression    the sidecar path against golden/ - the pristine sources' draft
          tokens and per-stage hashes (FNV-1a over every intermediate of a round) - on the
          synthetic sidecar of tools/test_hy4_dfly.py and, with --sidecar, on the real one.
  3  refusal paths    a GGUF-only build on a checkpoint directory; the HIP opt-in on one.
  4  EXL3, the real pack (--checkpoint)    load; invariant battery; every value of all 49 linears
          against the scalar reference kernel and against the numpy specification
          (tools/exl3/reconstruct.py); names, dtypes, shapes and bitrates against the official
          layout and the pack's own audit; the product against the native trellis's folded product.
  5  EXL3 against the BF16 sidecar (--sidecar)    every kept tensor bit for bit; every quantized
          linear a low-error image of the BF16 tensor of its name, and not of another one.
  6  draft parity    the C++ drafter against the independent NumPy oracle of tools/test_hy4_dfly.py:
          on the BF16 sidecar, and the same oracle over the numpy-spec reconstruction on EXL3 - the
          drafter's real draft outputs against an independent forward.
  7  what the quantization does    on the same inputs, by the oracle: how far the drafter's hidden on
          the EXL3 weights is from the BF16 one's, against an isotropic perturbation of the BF16
          weights of each linear's measured error (is the quantization just noise of its size?).
          Draft agreement under the fixture's synthetic head is reported, not judged: that head is a
          random projection in which a small change of the hidden flips a near-tie.
  8  a synthetic checkpoint    one built from the official layout with random trellis bytes: it
          loads, its reconstruction is the numpy specification's, and damaged copies of it are
          refused, each for its own reason.
  9  timings    per draft round, medians of interleaved runs.  One machine; not a claim.

    python tools/tests/hy4_dfly_exl3/run.py [--checkpoint DIR] [--sidecar PATH] [--quick] [-v]
                                            [--evidence DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import test_hy4_dfly as base  # noqa: E402  the BF16 fixture: sidecar writer, episodes, NumPy oracle
from exl3 import codebook as cb  # noqa: E402  the numpy specification of the EXL3 format
from exl3 import reconstruct as spec  # noqa: E402

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"
WORK = Path(os.environ.get("HY4_DFLY_TEST_WORK", "/tmp/opencode/hy4_dfly_exl3"))

# The official geometry: the sidecar header's, and hy4_dfly.hpp's constants.
H, L, HEADS, QLORA, NOPE, ROPE, VLO, VL, FFN, VOCAB = base.H, base.L, base.HEADS, base.QLORA, base.NOPE, base.ROPE, base.VLO, base.VL, base.FFN, base.VOCAB
PREFIX = "model.dfly_layers."
DTYPES = {"I16": "<u2", "F16": "<u2", "BF16": "<u2", "I32": "<i4", "F32": "<f4"}
MUL1 = -2082680531  # 0x83DCD12D as an int32: the marker every mul1 linear carries
AUDITED_SHARD_SHA256 = "5a6c44627df1538b416ec18c5ed493f433f2d23eced449326fe58be8ce71c1cc"  # the pack's quality/sha256.txt
EPISODES = [(4, 2048, 1, 11), (8, 256, 2, 22), (2, 1, 1, 33), (17, 96, 1, 44), (3, 512, 3, 55), (6, 64, 2, 66)]
QUICK_EPISODES = [e for e in EPISODES if e[0] != 17]  # the width-17 episode has the longest greedy walk
QUICK_LINEARS = ["0.self_attn.q_a_proj", "0.self_attn.q_b_proj", "0.self_attn.kv_a_proj_with_mqa", "0.self_attn.kv_b_proj",
                 "0.self_attn.o_proj", "4.mlp.down_proj", "mtp_fusion.eh_proj", "hidden_correction.down_proj"]

LOG_LINES: list[str] = []
CHECKS: list[tuple[str, bool, str]] = []


def log(msg: str) -> None:
    print(f"[dfly_exl3] {msg}", flush=True)
    LOG_LINES.append(msg)


def check(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS.append((name, bool(ok), detail))
    log(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" - {detail}" if detail else ""))
    return bool(ok)


# ---------------------------------------------------------------- the official layout, derived here

def linear_table() -> dict[str, tuple[int, int, bool]]:
    """exllamav3 base name after PREFIX -> (outputs, inputs, is an attention projection)."""
    t = {}
    for n in range(L):
        t[f"{n}.self_attn.q_a_proj"] = (QLORA, H, True)
        t[f"{n}.self_attn.q_b_proj"] = (HEADS * (NOPE + ROPE), QLORA, True)
        t[f"{n}.self_attn.kv_a_proj_with_mqa"] = (VLO + ROPE, H, True)
        t[f"{n}.self_attn.kv_b_proj"] = (HEADS * (NOPE + VL), VLO, True)
        t[f"{n}.self_attn.o_proj"] = (H, HEADS * VL, True)
        t[f"{n}.self_attn.linear_gate"] = (HEADS * VL, H, True)
        t[f"{n}.mlp.gate_proj"] = (FFN, H, False)
        t[f"{n}.mlp.up_proj"] = (FFN, H, False)
        t[f"{n}.mlp.down_proj"] = (H, FFN, False)
    t["mtp_fusion.eh_proj"] = (H, 2 * H, False)
    t["hidden_correction.gate_proj"] = (H, 2 * H, False)
    t["hidden_correction.up_proj"] = (H, 2 * H, False)
    t["hidden_correction.down_proj"] = (H, H, False)
    return t


def vector_table() -> dict[str, tuple[int, ...]]:
    v = {}
    for n in range(L):
        v[f"{n}.input_layernorm.weight"] = (H,)
        v[f"{n}.post_attention_layernorm.weight"] = (H,)
        v[f"{n}.self_attn.q_a_layernorm.weight"] = (QLORA,)
        v[f"{n}.self_attn.kv_a_layernorm.weight"] = (VLO,)
        v[f"{n}.self_attn.post_proj_norm.weight"] = (H,)
        v[f"{n}.self_attn.learnable_sink_param"] = (HEADS,)
    for name in ("final_norm.weight", "mtp_fusion.enorm.weight", "mtp_fusion.hnorm.weight", "mtp_fusion.gate",
                 "hidden_correction.hidden_norm.weight", "hidden_correction.embed_norm.weight"):
        v[name] = (H,)
    return v


def stored(out: int) -> int:
    """Whole 128-wide output tiles, at least the logical count."""
    return out if out % 128 == 0 else out + 128 - out % 128


LINEARS = linear_table()  # 49
VECTORS = vector_table()  # 36
SKIPPED = {"confidence_head.proj.weight": (1, H), "confidence_head.proj.bias": (1,)}  # present, never read
ARENA_BYTES = sum(stored(o) * k_in for o, k_in, _ in LINEARS.values()) * 2


def expected_k(name: str, config: dict) -> int:
    q = config.get("quantization_config", {})
    return int(q.get("head_bits", 5) if LINEARS[name][2] else q.get("mtp_bits", 3))


def expected_names() -> set[str]:
    return ({PREFIX + n + part for n in LINEARS for part in (".trellis", ".suh", ".svh", ".mul1")}
            | {PREFIX + n for n in VECTORS} | {PREFIX + n for n in SKIPPED})


# ---------------------------------------------------------------- building and running

def stale(target: Path, sources: list[Path]) -> bool:
    return not target.exists() or any(s.stat().st_mtime > target.stat().st_mtime for s in sources)


def build() -> dict[str, Path]:
    WORK.mkdir(parents=True, exist_ok=True)
    tool, drafter = HERE / "dfly_exl3_check.cpp", ROOT / "src/program/hy4_dfly.cpp"
    headers = [ROOT / "src/program/hy4_dfly.hpp", ROOT / "src/program/hy4_dfly_exl3.hpp",
               ROOT / "include/strata/artifact/safetensors.hpp", ROOT / "include/strata/artifact/exl3_model.hpp",
               ROOT / "include/strata/kernels/cpu/exl3.hpp", ROOT / "include/strata/kernels/f16_bits.hpp",
               ROOT / "include/strata/kernels/bf16_bits.hpp"]
    ref = WORK / "exl3_kernels.o"  # the reference kernel as the runner's library builds it
    if stale(ref, [ROOT / "src/kernels/cpu/exl3.cpp", ROOT / "include/strata/kernels/cpu/exl3.hpp"]):
        subprocess.run(["g++", "-std=c++20", "-O3", "-DNDEBUG", "-I", str(ROOT / "include"), "-c",
                        str(ROOT / "src/kernels/cpu/exl3.cpp"), "-o", str(ref)], check=True)
    common = ["g++", "-std=c++17", "-O2", "-mavx2", "-mfma", "-mf16c", "-fopenmp", "-Wall", "-Wextra",
              "-I", str(ROOT / "include"), "-I", str(ROOT / "src/program")]
    exes = {}
    for name, defines, with_exl3 in (("bf16", [], False), ("bf16_trace", ["-DHY4DFLY_TRACE_HOOK"], False),
                                     ("exl3", ["-DSTRATA_HY4_EXL3"], True),
                                     ("exl3_trace", ["-DSTRATA_HY4_EXL3", "-DHY4DFLY_TRACE_HOOK"], True)):
        exe = WORK / f"dfly_{name}"
        if stale(exe, [tool, drafter, *headers] + ([ref] if with_exl3 else [])):
            cmd = common + defines + [str(tool), str(drafter)] + ([str(ref)] if with_exl3 else []) + ["-o", str(exe)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 or r.stderr.strip():
                print(r.stdout + r.stderr)
            assert r.returncode == 0 and not r.stderr.strip(), "build failed or warned: " + " ".join(cmd)
        exes[name] = exe
    return exes


def run(cmd, env=None, timeout=3600) -> subprocess.CompletedProcess:
    e = os.environ.copy()
    e.update(env or {})
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=e, timeout=timeout)


def episode_id(ep) -> str:
    return "%d_%d_%d_%d" % ep


def episode_dir(ep) -> Path:
    return base.WORK / f"episode_gold_{episode_id(ep)}"


def ensure_episodes() -> None:
    for ep in EPISODES:
        if not (episode_dir(ep) / "kv.bin").exists():
            base.episode_files(episode_dir(ep), *ep)


def episode_inputs(ep):
    d = episode_dir(ep)
    w, c, r, s = ep
    return (np.fromfile(d / "tokens.bin", "<i8"), np.fromfile(d / "pos0s.bin", "<i8"),
            np.fromfile(d / "hidden.bin", "<f4").reshape(r, H), np.fromfile(d / "kv.bin", "<f4").reshape(r, L, c, VLO + ROPE))


def cxx_rounds(exe: Path, path, ep, trace: Path | None = None, threads: int | None = None, env=None):
    """{round: [draft tokens]} of the C++ drafter on an episode, and the per-round milliseconds."""
    w, c, r, s = ep
    e = dict(env or {})
    if trace:
        e["HY4DFLY_TRACE"] = str(trace)
    out = run([exe, path, "--width", w, "--count", c, "--rounds", r, "--data-dir", episode_dir(ep)]
              + (["--threads", str(threads)] if threads else []), env=e).stdout
    rounds = {int(l.split()[1]): [int(t) for t in l.split()[2:]] for l in out.splitlines() if l.startswith("DRAFT")}
    ms = [float(l.split()[2]) for l in out.splitlines() if l.startswith("MS")]
    return rounds, ms


# ---------------------------------------------------------------- the checkpoint, read here

class Checkpoint:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.config = json.loads((self.dir / "config.json").read_text())
        self.index = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._headers: dict[str, tuple[dict, int]] = {}
        self._spec: dict[str, np.ndarray] = {}

    def _header(self, shard: str):
        if shard not in self._headers:
            with open(self.dir / shard, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self._headers[shard] = (json.loads(fh.read(n)), 8 + n)
        return self._headers[shard]

    def meta(self, name: str):
        """(dtype, shape, shard) of a tensor, or None when the index does not have it."""
        shard = self.index.get(name)
        if shard is None:
            return None
        t = self._header(shard)[0].get(name)
        return (t["dtype"], tuple(t["shape"]), shard) if t else None

    def tensor(self, name: str) -> np.ndarray:
        dtype, shape, shard = self.meta(name)
        t = self._header(shard)[0][name]
        return np.memmap(self.dir / shard, dtype=DTYPES[dtype], mode="r",
                         offset=self._header(shard)[1] + t["data_offsets"][0], shape=shape, order="C")

    def dfly_names(self) -> list[str]:
        return sorted(n for n in self.index if n.startswith(PREFIX))

    def bf16(self, name: str) -> np.ndarray:
        """A kept BF16 vector as f32, exactly."""
        return (np.asarray(self.tensor(name)).astype(np.uint32) << 16).view(np.float32)

    def spec(self, name: str) -> np.ndarray:
        """The numpy specification's original-basis weight of a DFly2 linear, fp16 [in][stored] -
        called the way tools/exl3/check_real.py calls it."""
        if name not in self._spec:
            tr = np.asarray(self.tensor(PREFIX + name + ".trellis")).astype(np.int16)
            suh = np.asarray(self.tensor(PREFIX + name + ".suh")).view("<f2")
            svh = np.asarray(self.tensor(PREFIX + name + ".svh")).view("<f2")
            with np.errstate(over="ignore"):
                self._spec[name] = spec.reconstruct_weight(tr, suh, svh, cb.CB_MUL1)
        return self._spec[name]

    def spec_matrix(self, name: str) -> np.ndarray:
        """... as the drafter binds it: f32 [out][in]."""
        return np.ascontiguousarray(self.spec(name).T[: LINEARS[name][0]]).astype(np.float32)


def fnv1a(data: bytes) -> int:
    h = 1469598103934665603
    for x in data:
        h = ((h ^ x) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------- 1, 2, 3

def selftest(exes) -> None:
    for name in ("bf16", "exl3"):
        r = run([exes[name], "--selftest"])
        ok = r.returncode == 0 and r.stdout.rstrip().endswith("SELFTEST ok")
        check(f"numeric self-test ({name} build)", ok,
              f"{len(r.stdout.splitlines()) - 1} checks" if ok else r.stdout + r.stderr)


def bf16_regression(exes, sidecar: Path, label: str) -> None:
    tokens, compared, differing = [], 0, []
    for ep in EPISODES:
        rounds, _ = cxx_rounds(exes["bf16"], sidecar, ep)
        tokens += [f"EP {episode_id(ep)} DRAFT {r} " + " ".join(map(str, t)) for r, t in sorted(rounds.items())]
        trace = WORK / f"trace_{label}_{episode_id(ep)}.txt"
        if trace.exists():
            trace.unlink()
        cxx_rounds(exes["bf16_trace"], sidecar, ep, trace)
        got = sorted(trace.read_text().splitlines())
        want = sorted((GOLDEN / f"{label}_trace_{episode_id(ep)}.txt").read_text().splitlines())
        compared += len(want)
        if got != want:
            differing.append((episode_id(ep), len(want), sum(1 for a, b in zip(sorted(got), want) if a != b)))
    same_tokens = tokens == (GOLDEN / f"{label}_tokens.txt").read_text().splitlines()
    check(f"BF16 sidecar ({label}): draft tokens identical to the pristine sources", same_tokens, f"{len(tokens)} draft lines, 6 episodes")
    check(f"BF16 sidecar ({label}): every stage of every round bit-identical to the pristine sources", not differing,
          f"{compared} stage hashes" if not differing else f"differing episodes (id, stages, differing): {differing}")


def refusal_paths(exes, directory: Path) -> None:
    r = run([exes["bf16"], directory, "--load-only"])
    check("a GGUF-only build refuses a checkpoint directory, naming STRATA_HY4_EXL3",
          r.returncode != 0 and "LOADERR" in r.stdout and "STRATA_HY4_EXL3" in r.stdout, r.stdout.strip())
    r = run([exes["bf16"], "/nonexistent/model.safetensors", "--load-only"])
    check("a missing sidecar file is refused", r.returncode != 0 and "LOADERR" in r.stdout, r.stdout.strip()[:120])
    r = run([exes["exl3"], directory, "--load-only", "--hip-device", "0"])
    # Without the projections a build refuses the opt-in itself; with them, the checkpoint (fp16).
    check("the HIP opt-in on a checkpoint is refused", r.returncode != 0 and ("no HIP path" in r.stdout or "STRATA_HY4_DFLY_HIP" in r.stdout),
          r.stdout.strip())
    r = run([exes["exl3"], "/nonexistent", "--load-only"])
    check("a missing checkpoint directory is refused", r.returncode != 0 and "cannot open" in r.stdout, r.stdout.strip())
    r = run([exes["exl3"], os.devnull, "--load-only"])
    check("a file that is no sidecar and no directory is refused", r.returncode != 0 and "LOADERR" in r.stdout, r.stdout.strip()[:120])


# ---------------------------------------------------------------- 4: EXL3, the real pack

def exl3_load_and_battery(exes, ckpt: Checkpoint, directory: Path, label: str) -> str:
    r = run([exes["exl3"], directory, "--load-only"])
    source = next((l for l in r.stdout.splitlines() if l.startswith("SOURCE")), "")
    arena = int(source.split("reconstructed_bytes ")[1]) if "reconstructed_bytes " in source else -1
    check(f"{label}: loads through Drafter::load_exl3",
          r.returncode == 0 and "EXL3 checkpoint DFly2: 49 mul1 trellis linears" in source,
          source.replace("SOURCE ", "") or r.stdout.strip() + r.stderr.strip())
    check(f"{label}: the arena is 2 bytes per stored weight of the 49 linears", arena == ARENA_BYTES, f"{arena} bytes")
    r = run([exes["exl3"], directory, "--check"])
    widths = " ".join(l.split(":")[0].replace("CHECK ", "") for l in r.stdout.splitlines() if l.startswith("CHECK width"))
    check(f"{label}: invariant battery (block widths 2,3,4,8,17; determinism; input sensitivity; error paths)",
          r.returncode == 0 and "CHECK all" in r.stdout, widths or r.stdout.strip()[-160:])
    return source


def exl3_audit(exes, directory: Path, label: str, expect_hashes: bool) -> dict[str, str]:
    r = run([exes["exl3"], directory, "--audit"])
    audit = next((l for l in r.stdout.splitlines() if l.startswith("AUDIT")), "")
    mismatches = [l for l in r.stdout.splitlines() if l.endswith("MISMATCH")]
    check(f"{label}: all 49 linears bit-identical to the scalar reference kernel, every value",
          r.returncode == 0 and not mismatches and "49 of 49" in audit, audit.replace("AUDIT ", "") or r.stdout.strip() + r.stderr.strip())
    return {l.split()[1]: l.split()[8].split("=")[1] for l in r.stdout.splitlines() if l.startswith("LINEAR")}


def exl3_spec_and_layout(exes, ckpt: Checkpoint, directory: Path, label: str, names: list[str], canonical: dict[str, str]) -> None:
    # the loader's arena against the numpy specification, value for value
    arena_dir = WORK / "arena"
    arena_dir.mkdir(exist_ok=True)
    for old in arena_dir.glob("*.f16"):
        old.unlink()
    r = run([exes["exl3"], directory, "--dump-arena", arena_dir])
    dumped = {}
    for l in r.stdout.splitlines():
        if l.startswith("DUMP"):
            f = l.split()
            dumped[f[2]] = (int(f[4].split("=")[1]), int(f[5].split("=")[1]), f[7])  # in, stored, path
    equal, total, bad, ties = 0, 0, [], []
    for name in names:
        k_in, st, path = dumped[name]
        w = ckpt.spec(name)
        same = np.ascontiguousarray(w.T).view("<u2") == np.fromfile(path, "<u2").reshape(st, k_in)
        equal += int(same.sum())
        total += same.size
        if not same.all():
            bad.append((name, int((~same).sum())))
        if name in ("0.self_attn.q_a_proj", "hidden_correction.down_proj"):
            ties.append((name, "%016x" % fnv1a(np.ascontiguousarray(w, dtype="<f2").tobytes()), canonical.get(PREFIX + name)))
    shutil.rmtree(arena_dir, ignore_errors=True)
    check(f"{label}: the numpy specification reconstructs every linear to the loader's bytes", not bad,
          f"{equal} of {total} fp16 values over {len(names)} linears" + (f"; differing: {bad}" if bad else ""))
    check(f"{label}: two of them hash, in tools/exl3/check_real.py's convention, to the C++ audit's canonical values",
          len(ties) == 2 and all(a == b for _, a, b in ties), "; ".join(f"{n}: numpy {a}, C++ {b}" for n, a, b in ties))

    # names, dtypes, shapes and bitrates against the layout derived above
    cfg = ckpt.config
    problems = []
    names_in_index = ckpt.dfly_names()
    if names_in_index != sorted(expected_names()):
        problems.append(f"{len(names_in_index)} DFly2 tensors in the index, the layout has {len(expected_names())}")
    for name, (out, k_in, _) in LINEARS.items():
        k = expected_k(name, cfg)
        want = {".trellis": ("I16", (k_in // 16, stored(out) // 16, 16 * k)), ".suh": ("F16", (k_in,)),
                ".svh": ("F16", (stored(out),)), ".mul1": ("I32", ())}
        for part, w in want.items():
            m = ckpt.meta(PREFIX + name + part)
            if m is None or (m[0], m[1]) != w:
                problems.append(f"{name}{part} {m[0] if m else None} {m[1] if m else None}, expected {w}")
        if ckpt.meta(PREFIX + name + ".mul1") and int(ckpt.tensor(PREFIX + name + ".mul1")) != MUL1:
            problems.append(f"{name}.mul1 value")
        if ckpt.index.get(PREFIX + name + ".mcg") or ckpt.index.get(PREFIX + name + ".bias"):
            problems.append(f"{name}: an mcg or biased linear")
    for name, shape in {**VECTORS, **SKIPPED}.items():
        m = ckpt.meta(PREFIX + name)
        if m is None or m[1] != shape:
            problems.append(f"{name} {m[1] if m else None}")
    check(f"{label}: 234 DFly2 tensors with the official names, dtypes, shapes and bitrates", not problems,
          "the official layout" if not problems else "; ".join(problems[:3]))


def exl3_pack_audit(ckpt: Checkpoint) -> None:
    path = ckpt.dir / "quality" / "audit.json"
    if not path.exists():
        log("     the pack has no quality/audit.json: that cross-check was skipped")
        return
    bad, seen = [], 0
    for k in json.loads(path.read_text())["kinds"]:
        key = k["key"]
        if not key.startswith(PREFIX):
            continue
        leaves = [n for n in {**LINEARS, **VECTORS} if key[len(PREFIX):] in (n, "N." + n.split(".", 1)[1])]
        if not leaves:
            continue
        for n in leaves:
            seen += 1
            if k["kind"] == "exl3":
                out, k_in, _ = LINEARS[n]
                if k["shape"] != [out, k_in] or k["K"] != expected_k(n, ckpt.config):
                    bad.append((key, k["shape"], k["K"]))
            elif k["dtype"] != "BF16" or k["shape"] != list(VECTORS[n]):
                bad.append((key, k["dtype"], k["shape"]))
    check("the pack's own audit (quality/audit.json) lists the same logical shapes and bitrates", seen >= 49 and not bad,
          f"{seen} entries agree" if not bad else str(bad[:3]))


def exl3_real(exes, ckpt: Checkpoint, quick: bool) -> None:
    exl3_load_and_battery(exes, ckpt, ckpt.dir, "EXL3 pack")
    canonical = exl3_audit(exes, ckpt.dir, "EXL3 pack", True)
    shard = ckpt.index[PREFIX + "0.self_attn.q_a_proj.trellis"]
    digest = sha256(ckpt.dir / shard)
    if digest == AUDITED_SHARD_SHA256:
        want = {}
        for line in (GOLDEN / "exl3_audited_pack_hashes.txt").read_text().splitlines():
            if line and not line.startswith("#"):
                want[line.split()[0]] = line.split()[1]
        bad = [n for n, h in want.items() if canonical.get(n) != h]
        check("the 49 audited-pack reconstruction hashes (golden/exl3_audited_pack_hashes.txt) match", len(want) == 49 and not bad,
              f"{len(want) - len(bad)} of {len(want)}; shard sha256 {digest[:16]}")
    else:
        log(f"     not the audited pack (shard sha256 {digest[:16]}): the known-answer hashes were skipped")
    exl3_spec_and_layout(exes, ckpt, ckpt.dir, "EXL3 pack", QUICK_LINEARS if quick else sorted(LINEARS), canonical)
    exl3_pack_audit(ckpt)
    r = run([exes["exl3"], ckpt.dir, "--gemv-check"])
    line = next((l for l in r.stdout.splitlines() if l.startswith("GEMVCHECK")), "")
    ok = r.returncode == 0 and bool(line)
    max_rel = float(line.split("max_rel=")[1].split()[0]) if ok else 1.0
    control = float(line.split("min_reversed_rows_rel=")[1]) if ok else 0.0
    check("EXL3 pack: every reconstructed matrix is the native trellis's product (the folded reference product)",
          ok and max_rel < 1e-2 and control > 1e-1,
          f"largest relative error {max_rel:.3e} over 49 linears; the reversed-rows control is off by at least {control:.2f}")


# ---------------------------------------------------------------- 5: EXL3 against the BF16 sidecar

class Sidecar:
    def __init__(self, path: Path):
        with open(path, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            self.hdr = {k: v for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"}
            self.at = 8 + n
        self.path = path

    def raw(self, name: str) -> np.ndarray:
        d = self.hdr[PREFIX + name]["data_offsets"]
        with open(self.path, "rb") as fh:
            fh.seek(self.at + d[0])
            return np.frombuffer(fh.read(d[1] - d[0]), "<u2")

    def matrix(self, name: str) -> np.ndarray:
        return (self.raw(name + ".weight").astype(np.uint32) << 16).view(np.float32).reshape(self.hdr[PREFIX + name + ".weight"]["shape"])


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)) / np.linalg.norm(b.astype(np.float64)))


def exl3_vs_sidecar(ckpt: Checkpoint, sidecar: Path) -> None:
    side = Sidecar(sidecar)
    bad = [n for n in {**VECTORS, **SKIPPED}
           if not np.array_equal(np.asarray(ckpt.tensor(PREFIX + n)).reshape(-1), side.raw(n).reshape(-1))]
    check("the 38 kept tensors (norms, sinks, gates, the confidence head) are the sidecar's bytes, bit for bit", not bad,
          "38 of 38" if not bad else str(bad[:3]))

    def control(name: str) -> np.ndarray:
        """Another tensor of the same shape: the same role in the next layer, a same-shape sibling,
        or (for the one linear with neither) the same tensor with its input columns reversed."""
        head, rest = name.split(".", 1)
        if head.isdigit():
            return side.matrix(f"{(int(head) + 1) % L}.{rest}")
        sibling = {"mlp": None, "hidden_correction.gate_proj": "hidden_correction.up_proj",
                   "hidden_correction.up_proj": "hidden_correction.gate_proj", "mtp_fusion.eh_proj": "hidden_correction.gate_proj"}
        if name in sibling:
            return side.matrix(sibling[name])
        return side.matrix(name)[:, ::-1]

    per_k: dict[int, list[float]] = {}
    controls, worst, errors = [], ("", 0.0), {}
    for name in sorted(LINEARS):
        w = ckpt.spec_matrix(name)
        b = side.matrix(name)
        r = relative_error(w, b)
        errors[name] = r
        k = ckpt.meta(PREFIX + name + ".trellis")[1][2] // 16
        per_k.setdefault(k, []).append(r)
        worst = max(worst, (name, r), key=lambda t: t[1])
        controls.append(relative_error(w, control(name)))
    summary = "; ".join(f"K{k}: {min(v):.4f} to {max(v):.4f} over {len(v)} linears" for k, v in sorted(per_k.items()))
    check("every quantized linear is a low-error image of the sidecar's tensor of the same name (relative Frobenius error < 0.25)",
          len(controls) == 49 and max(max(v) for v in per_k.values()) < 0.25, summary + f"; the largest, {worst[0]}: {worst[1]:.4f}")
    check("and not of another tensor of the same shape (every control error > 0.5)", min(controls) > 0.5,
          f"the smallest control error is {min(controls):.3f}")
    return errors


# ---------------------------------------------------------------- 6, 7: drafts

class Exl3Oracle(base.Oracle):
    """The NumPy oracle over the checkpoint: linears through the numpy specification, vectors as stored."""
    def __init__(self, ckpt: Checkpoint):
        self.ckpt = ckpt
        self._persist: dict[str, np.ndarray] = {}
        self._cache: dict[str, np.ndarray] = {}
        self.recon_seconds = 0.0

    def w(self, name: str) -> np.ndarray:
        if name not in self._persist:
            t0 = time.time()
            v = self.ckpt.spec_matrix(name[:-len(".weight")]) if name.endswith(".weight") and name[:-len(".weight")] in LINEARS \
                else self.ckpt.bf16(PREFIX + name)
            self.recon_seconds += time.time() - t0
            self._persist[name] = v
        self._cache[name] = self._persist[name]
        return self._persist[name]


def oracle_rounds(oracle, ep) -> list[list[int]]:
    toks, pos0s, hid, kvv = episode_inputs(ep)
    return [oracle.propose(int(toks[r]), int(pos0s[r]), hid[r], [kvv[r, l] for l in range(L)], ep[0]) for r in range(ep[2])]


def compare_drafts(rounds: dict[int, list[int]], want: list[list[int]]):
    agree, total, mismatches = 0, 0, []
    for r, w in enumerate(want):
        got = rounds.get(r, [])
        agree += sum(a == b for a, b in zip(got, w))
        total += len(w)
        if got != w:
            mismatches.append((r, got, w))
    return agree, total, mismatches


def parity(exe: Path, path, oracle, label: str, episodes, note: str = "") -> None:
    agree, total, rounds, mismatches = 0, 0, 0, []
    for ep in episodes:
        rounds_cxx, _ = cxx_rounds(exe, path, ep)
        a, t, bad = compare_drafts(rounds_cxx, oracle_rounds(oracle, ep))
        agree, total, rounds = agree + a, total + t, rounds + ep[2]
        mismatches += [(episode_id(ep),) + b for b in bad]
    check(f"draft tokens: the C++ drafter equals the independent NumPy oracle ({label})", not mismatches,
          f"{agree} of {total} draft tokens over {rounds} rounds, {len(episodes)} episodes{note}"
          + (f"; differing rounds (episode, round, C++, oracle): {mismatches[:2]}" if mismatches else ""))


def final_hidden(oracle, anchor, pos0, target_hidden, kv, width):
    """The oracle's block up to its final norm: the rows the head reads ([width][H])."""
    rms, rope, silu = base.Oracle.rms, base.Oracle.rope, base._silu
    heads, nope, vlo, vl = base.HEADS, base.NOPE, base.VLO, base.VL
    emb = np.stack([oracle.embed(anchor)] + [oracle.embed(base.MASK)] * (width - 1))
    fused = oracle.w("mtp_fusion.eh_proj.weight") @ np.concatenate(
        [rms(emb[0], oracle.w("mtp_fusion.enorm.weight")), rms(target_hidden, oracle.w("mtp_fusion.hnorm.weight"))])
    emb[0] = emb[0] + oracle.w("mtp_fusion.gate") * fused
    A, B = emb.copy(), np.zeros_like(emb)
    for l in range(L):
        s = A + B
        x = rms(s, oracle.w(f"{l}.input_layernorm.weight"))
        kvrows = x @ oracle.w(f"{l}.self_attn.kv_a_proj_with_mqa.weight").T
        kvrows[:, :vlo] = rms(kvrows[:, :vlo], oracle.w(f"{l}.self_attn.kv_a_layernorm.weight"))
        own = kvrows.copy()
        for j in range(width):
            rope(own[j, vlo:], pos0 + j)
        ql = rms(x @ oracle.w(f"{l}.self_attn.q_a_proj.weight").T, oracle.w(f"{l}.self_attn.q_a_layernorm.weight"))
        q = (ql @ oracle.w(f"{l}.self_attn.q_b_proj.weight").T).reshape(width, heads, nope + ROPE)
        for j in range(width):
            for h in range(heads):
                rope(q[j, h, nope:], pos0 + j)
        kvb = oracle.w(f"{l}.self_attn.kv_b_proj.weight").reshape(heads, nope + vl, vlo)
        Wk, Wv = kvb[:, :nope, :], kvb[:, nope:, :]
        qlat = np.einsum("whd,hdc->whc", q[:, :, :nope], Wk, optimize=True)
        sinks = oracle.w(f"{l}.self_attn.learnable_sink_param")
        vals = np.zeros((width, heads * vl), np.float32)
        for j in range(width):
            rows = np.concatenate([kv[l], own[: j + 1]], axis=0)
            s_j = (qlat[j] @ rows[:, :vlo].T + q[j, :, nope:] @ rows[:, vlo:].T) * np.float32(1.0 / 16.0)
            m = np.maximum(s_j.max(axis=1), sinks)
            p = np.exp(s_j - m[:, None])
            denom = p.sum(axis=1) + np.exp(sinks - m)
            u = (p @ rows[:, :vlo]) / denom[:, None]
            vals[j] = np.einsum("hc,hvc->hv", u, Wv, optimize=True).reshape(-1)
        gate = x @ oracle.w(f"{l}.self_attn.linear_gate.weight").T
        vals = vals / (1.0 + np.exp(-gate))
        att = rms(vals @ oracle.w(f"{l}.self_attn.o_proj.weight").T, oracle.w(f"{l}.self_attn.post_proj_norm.weight"))
        B = s + att
        xm = rms(B, oracle.w(f"{l}.post_attention_layernorm.weight"))
        act = silu(xm @ oracle.w(f"{l}.mlp.gate_proj.weight").T) * (xm @ oracle.w(f"{l}.mlp.up_proj.weight").T)
        A = act @ oracle.w(f"{l}.mlp.down_proj.weight").T
    return rms(A + B, oracle.w("final_norm.weight"))


class NoisyOracle(base.Oracle):
    """The BF16 sidecar plus isotropic noise, linear by linear, of the size of that linear's own
    measured quantization error: what a quantization of this size does when its error has no structure."""
    def __init__(self, sidecar: Path, errors: dict[str, float], seed: int = 1):
        super().__init__(sidecar)
        self.errors, self.rng = errors, np.random.default_rng(seed)

    def w(self, name: str) -> np.ndarray:
        v = super().w(name)
        e = self.errors.get(name[:-len(".weight")]) if name.endswith(".weight") else None
        if e is not None:
            noise = self.rng.standard_normal(v.shape).astype(np.float32)
            v = v + (noise * np.float32(e * float(np.linalg.norm(v)) / np.sqrt(v.size))).astype(np.float32)
        return v


def quantization_effect(sidecar: Path, ckpt: Checkpoint, episodes, errors: dict[str, float]) -> None:
    """What the pack's quantization does to the drafter, measured on the same inputs."""
    bf, ex, noisy = base.Oracle(sidecar), Exl3Oracle(ckpt), NoisyOracle(sidecar, errors)
    e_exl3, e_noise, agree, total = [], [], 0, 0
    for ep in episodes:
        toks, pos0s, hid, kvv = episode_inputs(ep)
        for r in range(ep[2]):
            args = (int(toks[r]), int(pos0s[r]), hid[r], [kvv[r, l] for l in range(L)], ep[0])
            want = final_hidden(bf, *args)
            e_exl3.append(relative_error(final_hidden(ex, *args), want))
            e_noise.append(relative_error(final_hidden(noisy, *args), want))
            a, b = bf.propose(*args), ex.propose(*args)
            agree += sum(x == y for x, y in zip(a, b))
            total += len(a)
    m, n = statistics.mean(e_exl3), statistics.mean(e_noise)
    check("the drafter's final-normed hidden on the EXL3 weights stays within 0.6 of the BF16 one's (relative error)",
          0.02 < m < 0.6, f"mean {m:.3f}, largest {max(e_exl3):.3f} over {len(e_exl3)} rounds")
    check("an isotropic perturbation of the BF16 weights, of each linear's measured error, moves the hidden about as much",
          0.5 < m / n < 2.0, f"noise control: mean {n:.3f}, largest {max(e_noise):.3f}; EXL3 / noise {m / n:.2f}")
    log(f"     the two sources' draft tokens under the fixture's SYNTHETIC head, a random rank-64 projection in which a "
        f"quarter-again change of the hidden flips a near-tie: {agree} of {total} agree.  Informational: with the real "
        f"target head on real target state the two drafters agree far more (VALIDATION.md).")
    CHECKS.append(("EXL3 against BF16 drafts under the synthetic head (informational)", True, f"{agree} of {total} agree"))


# ---------------------------------------------------------------- 8: a synthetic checkpoint

MINIMAL_CONFIG = {
    "model_type": "hy_v4_flash",
    "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "head_bits": 5, "mtp_bits": 3},
    "text_config": {"hidden_size": H, "q_lora_rank": QLORA, "kv_lora_rank": VLO, "qk_rope_head_dim": ROPE,
                    "qk_nope_head_dim": NOPE, "v_head_dim": VL, "num_attention_heads": HEADS, "vocab_size": VOCAB,
                    "rms_norm_eps": 1e-05, "rope_parameters": {"deepseek_sparse_attention": {"rope_theta": 10000000}}},
    "dfly_num_hidden_layers": L, "dfly_target_index_topk": 2048, "dfly_target_kv_layers": [25, 29, 33, 37, 41],
    "dfly_mtp_fusion": "slot0", "dfly_enable_hidden_correction": True, "dfly_context_local_window": None,
    "dfly_mask_token_id": base.MASK,
}
SHARD = "model-00001-of-00001.safetensors"


def synthetic_tensors(seed: int = 20261128) -> dict[str, tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    t = {}
    for name, (out, k_in, _) in LINEARS.items():
        k = expected_k(name, MINIMAL_CONFIG)
        t[PREFIX + name + ".trellis"] = ("I16", rng.integers(0, 65536, size=(k_in // 16, stored(out) // 16, 16 * k), dtype="<u2"))
        # The mul1 codebook's values spread over about +-3.5, and the two Hadamards keep that
        # spread, so scales near 0.1 give weights of the order of the BF16 synthetic sidecar's
        # N(0, 0.02): a network whose residual stream no single path swamps.
        t[PREFIX + name + ".suh"] = ("F16", rng.uniform(0.08, 0.12, k_in).astype("<f2").view("<u2"))
        t[PREFIX + name + ".svh"] = ("F16", rng.uniform(0.08, 0.12, stored(out)).astype("<f2").view("<u2"))
        t[PREFIX + name + ".mul1"] = ("I32", np.array(MUL1, "<i4"))
    for name, (n,) in VECTORS.items():
        if name.endswith("learnable_sink_param"):
            f = rng.normal(0, 0.1, n)          # as tools/test_hy4_dfly.py draws them
        elif name == "mtp_fusion.gate":
            f = rng.normal(0, 1, n)
        else:
            f = 1.0 + rng.normal(0, 0.02, n)   # RMSNorm gammas near one
        t[PREFIX + name] = ("BF16", (f.astype("<f4").view("<u4") >> 16).astype("<u2"))
    t[PREFIX + "confidence_head.proj.weight"] = ("BF16", (rng.normal(0, 0.02, H).astype("<f4").view("<u4") >> 16).astype("<u2").reshape(1, H))
    t[PREFIX + "confidence_head.proj.bias"] = ("BF16", np.zeros(1, "<u2"))
    return t


def write_checkpoint(directory: Path, config: dict, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    header, payload = {}, bytearray()
    for name, (dtype, arr) in tensors.items():
        b = arr.tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [len(payload), len(payload) + len(b)]}
        payload += b
    js = json.dumps(header, separators=(",", ":")).encode()
    (directory / SHARD).write_bytes(len(js).to_bytes(8, "little") + js + payload)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: SHARD for n in header}}))
    (directory / "config.json").write_text(json.dumps(config))


def read_checkpoint(directory: Path) -> tuple[dict, dict[str, tuple[str, np.ndarray]]]:
    with open(directory / SHARD, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        hdr = json.loads(fh.read(n))
        payload = fh.read()
    tensors = {}
    for name, d in hdr.items():
        a, b = d["data_offsets"]
        tensors[name] = (d["dtype"], np.frombuffer(payload[a:b], DTYPES[d["dtype"]]).reshape(d["shape"]).copy())
    return json.loads((directory / "config.json").read_text()), tensors


def synthetic_checkpoint(exes, config: dict) -> Path:
    good = WORK / "ckpt_synthetic"
    if not (good / SHARD).exists():
        write_checkpoint(good, config, synthetic_tensors())
    exl3_load_and_battery(exes, Checkpoint(good), good, "synthetic checkpoint")
    canonical = exl3_audit(exes, good, "synthetic checkpoint (random trellis bytes)", False)
    exl3_spec_and_layout(exes, Checkpoint(good), good, "synthetic checkpoint", QUICK_LINEARS, canonical)
    return good


def refusals(exes, good: Path) -> None:
    q_a = PREFIX + "0.self_attn.q_a_proj"

    def edit_config(**changes):
        return lambda cfg: {**cfg, **changes}

    def edit_quant(**changes):
        return lambda cfg: {**cfg, "quantization_config": {**cfg["quantization_config"], **changes}}

    zeros = np.zeros
    cases = [  # (label, replaced or dropped tensors, config edit, the reason the loader must give)
        ("an unknown tensor", {PREFIX + "bogus.trellis": ("I16", zeros((8, 8, 16), "<u2"))}, None, "unexpected tensor"),
        ("a missing tensor", {q_a + ".mul1": None}, None, "DFly2 tensors where the official layout has 234"),
        ("a trellis in F16", {q_a + ".trellis": ("F16", zeros((192, 64, 80), "<u2"))}, None, ".trellis is F16"),
        ("a transposed trellis", {q_a + ".trellis": ("I16", zeros((64, 192, 80), "<u2"))}, None, "expected [192, 64, 16*K]"),
        ("an suh in BF16", {q_a + ".suh": ("BF16", zeros(3072, "<u2"))}, None, ".suh is BF16"),
        ("a short svh", {q_a + ".svh": ("F16", zeros(1023, "<u2"))}, None, ".svh is F16 of shape [1023]"),
        ("a wrong marker", {q_a + ".mul1": ("I32", np.array(MUL1 + 1, "<i4"))}, None, "not the mul1 codebook"),
        ("a vector in I16", {PREFIX + "final_norm.weight": ("I16", zeros(H, "<u2"))}, None, "final_norm.weight is I16"),
        ("a wrong bitrate class", None, edit_quant(mtp_bits=4), "stored at K3 where quantization_config declares 4"),
        ("a wrong layer count", None, edit_config(dfly_num_hidden_layers=4), "dfly_num_hidden_layers is 4"),
        ("other target KV layers", None, edit_config(dfly_target_kv_layers=[25, 29, 33, 37, 40]), "dfly_target_kv_layers"),
        ("a mask token outside the vocabulary", None, edit_config(dfly_mask_token_id=VOCAB), "dfly_mask_token_id"),
        ("another fusion", None, edit_config(dfly_mtp_fusion="slot1"), "dfly_mtp_fusion"),
        ("no hidden correction", None, edit_config(dfly_enable_hidden_correction=False), "dfly_enable_hidden_correction"),
        ("a local context window", None, edit_config(dfly_context_local_window=512), "dfly_context_local_window"),
        ("another quantization method", None, edit_quant(quant_method="awq"), "quant_method"),
        ("another codebook", None, edit_quant(codebook="mcg"), "codebook"),
        ("another target width", None, edit_config(text_config={**MINIMAL_CONFIG["text_config"], "hidden_size": 4096}),
         "text_config.hidden_size is 4096"),
    ]
    config, tensors = read_checkpoint(good)
    failed = []
    for label, replaced, edit, reason in cases:
        d = WORK / "refusals" / label.replace(" ", "_")
        out = dict(tensors)
        for name, v in (replaced or {}).items():
            if v is None:
                out.pop(name, None)
            else:
                out[name] = v
        write_checkpoint(d, edit(config) if edit else config, out)
        r = run([exes["exl3"], d, "--load-only"])
        if not (r.returncode != 0 and "LOADERR" in r.stdout and reason in r.stdout):
            failed.append((label, r.stdout.strip() or r.stderr.strip()))
    check(f"{len(cases) - len(failed)} damaged copies of it are refused, each for its own reason", not failed,
          "every refusal names its reason" if not failed else str(failed[:3]))

    good_ckpt = Checkpoint(good)
    r = run([exes["exl3"], good, "--load-only", "--mask-token", str(VOCAB - 1)])
    check("a mask token forced against the checkpoint's is refused", r.returncode != 0 and "is not the checkpoint's dfly_mask_token_id" in r.stdout,
          r.stdout.strip()[:140])
    r = run([exes["exl3"], good, "--load-only", "--max-arena", str(ARENA_BYTES - 1)])
    check("an arena above the host limit is refused before anything is allocated",
          r.returncode != 0 and "above the limit" in r.stdout, r.stdout.strip()[:140])
    # F16 and F32 vectors are accepted: every float format widens exactly
    for dtype, values in (("F16", np.ones(H, "<u2")), ("F32", np.ones(H, "<f4"))):
        d = WORK / "refusals" / f"vector_{dtype}"
        write_checkpoint(d, config, {**tensors, PREFIX + "final_norm.weight": (dtype, values)})
        r = run([exes["exl3"], d, "--load-only"])
        check(f"a kept vector stored as {dtype} is accepted (it widens exactly)", r.returncode == 0, r.stdout.strip() or "loaded")
    shutil.rmtree(WORK / "refusals", ignore_errors=True)
    # the synthetic pack drafts like the oracle says: random weights, the same independent forward
    parity(exes["exl3"], good, Exl3Oracle(good_ckpt), "EXL3, synthetic checkpoint", QUICK_EPISODES)


# ---------------------------------------------------------------- 9: timings

def timings(exes, sidecar: Path, ckpt_dir: Path, ep) -> None:
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    arms = (("BF16 sidecar", exes["bf16"], sidecar), ("EXL3 checkpoint", exes["exl3"], ckpt_dir))
    # One thread a core and pinned, as the runner's own regressions run (OMP_PROC_BIND=close
    # OMP_PLACES=cores): with the default two threads a core on this SMT machine the placement of a
    # short-lived OpenMP team decided more than the code did (0.1 to 0.6 s a round for one binary).
    pinned = {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}
    half = max(1, (os.cpu_count() or 2) // 2)
    for _, exe, path in arms:
        cxx_rounds(exe, path, ep)  # a cold mapping costs a page fault per weight page: warm it, as a
        cxx_rounds(exe, path, ep)  # session's later rounds are warm
    samples = {label: [] for label, _, _ in arms}
    for _ in range(9):
        for label, exe, path in arms:
            samples[label] += cxx_rounds(exe, path, ep, threads=half, env=pinned)[1]
    text = "; ".join(f"{label}: median {statistics.median(v):.0f} ms, min {min(v):.0f}" for label, v in samples.items()) + (
        f" - per draft round at block width 4 with 2048 selected rows, {half} threads pinned one a core, one process a "
        f"round, weights page-cached ({cpu}, {os.cpu_count()} logical CPUs, 9 interleaved runs each; one shared machine)")
    log("     timings: " + text)
    CHECKS.append(("timings (informational, one machine)", True, text))


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, help="the real Hy4 Flash EXL3 checkpoint directory")
    ap.add_argument("--sidecar", type=Path, help="the real BF16 sidecar shard, model-00148-of-00148.safetensors")
    ap.add_argument("--quick", action="store_true", help="fewer episodes and linears on the real pack")
    ap.add_argument("--evidence", type=Path, help="write the log and a summary JSON here")
    args = ap.parse_args()

    t0 = time.time()
    exes = build()
    log("built dfly_exl3_check as a GGUF-only runner sees the drafter, and with the checkpoint reader")
    ensure_episodes()
    episodes = QUICK_EPISODES if args.quick else EPISODES
    synthetic_sidecar = base.synthetic_sidecar()

    selftest(exes)  # 1
    bf16_regression(exes, synthetic_sidecar, "synthetic")  # 2
    if args.sidecar:
        assert args.sidecar.stat().st_size == base.SIDEAR_BYTES, f"{args.sidecar} is not the official sidecar"
        bf16_regression(exes, args.sidecar, "real")
    else:
        log("     no --sidecar: the BF16 regression ran on the synthetic sidecar only")

    ckpt = Checkpoint(args.checkpoint) if args.checkpoint else None
    errors = {}
    if ckpt:
        exl3_real(exes, ckpt, args.quick)  # 4
        if args.sidecar:
            errors = exl3_vs_sidecar(ckpt, args.sidecar)  # 5
    else:
        log("     no --checkpoint: the real-pack checks were skipped")

    log(f"     the NumPy oracle on the BF16 sidecar: {len(episodes)} episodes (the slow part)")
    parity(exes["bf16"], synthetic_sidecar, base.Oracle(synthetic_sidecar), "BF16, synthetic sidecar", episodes)  # 6
    if args.sidecar:
        parity(exes["bf16"], args.sidecar, base.Oracle(args.sidecar), "BF16, real sidecar", episodes)
    if ckpt:
        parity(exes["exl3"], ckpt.dir, Exl3Oracle(ckpt), "EXL3, the numpy-spec reconstruction of the pack", episodes,
               note="")
        if args.sidecar:  # 7
            quantization_effect(args.sidecar, ckpt, [e for e in episodes if e[0] <= 8], errors)

    good = synthetic_checkpoint(exes, ckpt.config if ckpt else MINIMAL_CONFIG)  # 8
    refusal_paths(exes, good)  # 3
    refusals(exes, good)
    timings(exes, synthetic_sidecar, ckpt.dir if ckpt else good, EPISODES[0])  # 9

    failed = [c for c in CHECKS if not c[1]]
    log(f"{'ALL OK' if not failed else 'FAILURES'}: {len(CHECKS) - len(failed)} of {len(CHECKS)} checks passed in {time.time() - t0:.0f} s")
    if args.evidence:
        args.evidence.mkdir(parents=True, exist_ok=True)
        (args.evidence / "run.log").write_text("\n".join(LOG_LINES) + "\n")
        (args.evidence / "summary.json").write_text(json.dumps(
            {"checks": [{"name": n, "ok": o, "detail": d} for n, o, d in CHECKS], "seconds": time.time() - t0,
             "checkpoint": str(args.checkpoint), "sidecar": str(args.sidecar), "quick": args.quick,
             "numpy": np.__version__, "python": platform.python_version()}, indent=1))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
