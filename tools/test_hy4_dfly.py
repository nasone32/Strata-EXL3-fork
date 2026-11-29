#!/usr/bin/env python3
"""Standalone fixture for the Hy4 Flash DFly2 CPU/reference drafter (src/program/hy4_dfly.*).

What it does, with no GPU, no llama.cpp and no model download:

  1. writes a synthetic DFly2 sidecar with the EXACT official tensor names, dtypes and shapes of
     tencent/Hy4-flash's model-00148-of-00148.safetensors (87 BF16 tensors, 1,691,383,434 bytes),
     cached under /tmp/opencode;
  2. compiles tools/test_hy4_dfly_check.cpp + src/program/hy4_dfly.cpp directly (no CMake);
  3. runs the invariant battery (vocab bounds, determinism, input sensitivity, block widths 2..17,
     option and checkpoint rejection);
  4. checks that corrupted sidecars are refused (unknown tensor, wrong dtype, wrong shape, a
     required tensor missing);
  5. runs draft episodes and compares every draft token against an independent NumPy oracle that
     re-implements the official SGLang math (hy4_flash_squash, PR #51159) from the source text;
  6. mutation-tests the layer residual skip: a mutant that adds the NORMED input around attention
     (a discrepancy found by independent review) must produce different drafts than the correct
     build, so a shared misreading in oracle+drafter cannot hide behind parity.

With --sidecar PATH (or --download-sidecar, which fetches ONLY model-00148-of-00148.safetensors
into /tmp/opencode after checking free disk and that no other shards are present) steps 3-5 also
run against the real Tencent BF16 weights, and the synthetic spec table is checked to equal the
real header exactly.

    python tools/test_hy4_dfly.py [--sidecar PATH] [--download-sidecar] [--keep] [-v]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/tmp/opencode/hy4_dfly_fixture")
SIDEAR_NAME = "model-00148-of-00148.safetensors"
SIDEAR_BYTES = 1_691_383_434
SIDEAR_URL = "https://huggingface.co/tencent/Hy4-flash/resolve/main/" + SIDEAR_NAME

# The official DFly2 geometry (tencent/Hy4-flash config.json + the real sidecar header):
H, L, HEADS, QLORA, NOPE, ROPE, VLO = 3072, 5, 32, 1024, 192, 64, 512
VL, FFN, VOCAB, MASK = 256, 9216, 120832, 120009
EPS, THETA, TOPK = 1e-5, 1e7, 2048

# (name after "model.dfly_layers.", rows, cols, count) - cols 1 means a 1-D tensor.  Read from the
# real header; kSpecs in src/program/hy4_dfly.cpp mirrors this table.
SPECS = []
for n in range(L):
    SPECS += [
        (f"{n}.input_layernorm.weight", (H,), None),
        (f"{n}.post_attention_layernorm.weight", (H,), None),
        (f"{n}.self_attn.q_a_proj.weight", (QLORA, H), None),
        (f"{n}.self_attn.q_a_layernorm.weight", (QLORA,), None),
        (f"{n}.self_attn.q_b_proj.weight", (HEADS * (NOPE + ROPE), QLORA), None),
        (f"{n}.self_attn.kv_a_proj_with_mqa.weight", (VLO + ROPE, H), None),
        (f"{n}.self_attn.kv_a_layernorm.weight", (VLO,), None),
        (f"{n}.self_attn.kv_b_proj.weight", (HEADS * (NOPE + VL), VLO), None),
        (f"{n}.self_attn.o_proj.weight", (H, HEADS * VL), None),
        (f"{n}.self_attn.linear_gate.weight", (HEADS * VL, H), None),
        (f"{n}.self_attn.learnable_sink_param", (HEADS,), None),
        (f"{n}.self_attn.post_proj_norm.weight", (H,), None),
        (f"{n}.mlp.gate_proj.weight", (FFN, H), None),
        (f"{n}.mlp.up_proj.weight", (FFN, H), None),
        (f"{n}.mlp.down_proj.weight", (H, FFN), None),
    ]
SPECS += [
    ("final_norm.weight", (H,), None),
    ("mtp_fusion.enorm.weight", (H,), None),
    ("mtp_fusion.hnorm.weight", (H,), None),
    ("mtp_fusion.eh_proj.weight", (H, 2 * H), None),
    ("mtp_fusion.gate", (H,), None),
    ("hidden_correction.hidden_norm.weight", (H,), None),
    ("hidden_correction.embed_norm.weight", (H,), None),
    ("hidden_correction.gate_proj.weight", (H, 2 * H), None),
    ("hidden_correction.up_proj.weight", (H, 2 * H), None),
    ("hidden_correction.down_proj.weight", (H, H), None),
    # skipped by the official loader, present in the checkpoint
    ("confidence_head.proj.weight", (1, H), None),
    ("confidence_head.proj.bias", (1,), None),
]
PREFIX = "model.dfly_layers."
# tensors the fixture fills with near-unity values (they are RMSNorm gammas) instead of noise
_NORMS = ("layernorm.weight", "post_proj_norm.weight", "final_norm.weight",
          "mtp_fusion.enorm.weight", "mtp_fusion.hnorm.weight",
          "hidden_correction.hidden_norm.weight", "hidden_correction.embed_norm.weight")


def log(msg: str) -> None:
    print(f"[test_hy4_dfly] {msg}", flush=True)


def write_safetensors(path: Path, seed: int = 20261121) -> None:
    """Write a BF16 safetensors file: deterministic values, shapes from SPECS.

    Matrices get N(0, 0.02) noise (truncated to BF16), norm gammas 1 + N(0, 0.02), sinks N(0, 0.1).
    """
    rng = np.random.default_rng(seed)
    header, offset = {}, 0
    payload = bytearray()
    for leaf, shape, _ in SPECS:
        n = int(np.prod(shape))
        if any(leaf.endswith(s) for s in _NORMS):
            f = 1.0 + rng.standard_normal(n).astype(np.float32) * 0.02
        elif leaf.endswith("learnable_sink_param"):
            f = rng.standard_normal(n).astype(np.float32) * 0.1
        elif leaf == "mtp_fusion.gate":
            # a trained fusion gate is O(1); noise scale here would make the fusion's effect on
            # the drafts unobservably small for the sensitivity battery
            f = rng.standard_normal(n).astype(np.float32)
        else:
            f = rng.standard_normal(n).astype(np.float32) * 0.02
        bf = (f.view(np.uint32) >> 16).astype(np.uint16)  # truncate to bf16 (exact on load)
        name = PREFIX + leaf
        header[name] = {"dtype": "BF16", "shape": list(shape),
                        "data_offsets": [offset, offset + 2 * n]}
        payload += bf.tobytes()
        offset += 2 * n
    js = json.dumps(header, separators=(",", ":")).encode()
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        fh.write(len(js).to_bytes(8, "little"))
        fh.write(js)
        fh.write(payload)
    tmp.rename(path)


def synthetic_sidecar() -> Path:
    path = WORK / "synthetic_sidecar.safetensors"
    if path.exists():
        hdr, _ = header_of(path)
        want = {PREFIX + leaf for leaf, _s, _c in SPECS}
        if set(hdr) == want:
            return path
    WORK.mkdir(parents=True, exist_ok=True)
    log(f"writing the synthetic sidecar (~{SIDEAR_BYTES:,} bytes, cached at {path}) ...")
    t0 = time.time()
    write_safetensors(path)
    hdr, _ = header_of(path)
    assert set(hdr) == {PREFIX + leaf for leaf, _s, _c in SPECS}
    log(f"synthetic sidecar written in {time.time() - t0:.1f} s")
    return path


def compile_check(verbose: bool) -> Path:
    exe = WORK / "test_hy4_dfly_check"
    src = [str(ROOT / "tools/test_hy4_dfly_check.cpp")]
    cmd = ["g++", "-std=c++17", "-O2", "-mavx2", "-mfma", "-mf16c", "-fopenmp",
           "-I", str(ROOT / "include"), "-I", str(ROOT / "src/program"),
           *src, str(ROOT / "src/program/hy4_dfly.cpp"), "-o", str(exe)]
    log("compiling the check binary: " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or verbose:
        print(r.stdout + r.stderr)
    assert r.returncode == 0, "compile failed"
    return exe


def run(exe: Path, sidecar: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(exe), str(sidecar), *args], capture_output=True, text=True)


# ---------------------------------------------------------------- corrupt variants

def header_of(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n)), 8 + n


def tiny_sidecar(name: str, dtype: str, shape: list[int]) -> Path:
    """A one-tensor file that is consistent at the safetensors level."""
    p = WORK / f"corrupt_{name}.safetensors"
    n = int(np.prod(shape))
    hdr = {PREFIX + name: {"dtype": dtype, "shape": shape, "data_offsets": [0, 2 * n]}}
    js = json.dumps(hdr, separators=(",", ":")).encode()
    with open(p, "wb") as fh:
        fh.write(len(js).to_bytes(8, "little"))
        fh.write(js)
        fh.write(np.zeros(n, np.uint16).tobytes())
    return p


def missing_tensor_sidecar(base: Path) -> Path:
    """The full synthetic file with final_norm.weight removed from the header (payload kept)."""
    p = WORK / "corrupt_missing.safetensors"
    hdr, data_at = header_of(base)
    del hdr[PREFIX + "final_norm.weight"]
    js = json.dumps(hdr, separators=(",", ":")).encode()
    with open(base, "rb") as src, open(p, "wb") as dst:
        dst.write(len(js).to_bytes(8, "little"))
        dst.write(js)
        src.seek(data_at)
        shutil.copyfileobj(src, dst, 1 << 24)
    return p


def rejection_tests(exe: Path, base: Path) -> bool:
    ok = True
    cases = [
        ("unknown tensor", tiny_sidecar("bogus.weight", "BF16", [4])),
        ("wrong dtype", tiny_sidecar("0.self_attn.q_a_proj.weight", "F16", [QLORA, H])),
        ("wrong shape", tiny_sidecar("final_norm.weight", "BF16", [H - 1])),
        ("missing tensor", missing_tensor_sidecar(base)),
    ]
    for what, path in cases:
        r = run(exe, path, "--load-only")
        good = r.returncode != 0 and "LOADERR" in r.stdout
        ok &= good
        log(f"rejected {what}: {'ok' if good else 'FAILED'} ({r.stdout.strip().splitlines()[0] if r.stdout.strip() else r.stderr.strip().splitlines()[0] if r.stderr.strip() else 'no output'})")
    return ok


# ---------------------------------------------------------------- the oracle

def _mix64(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def _unit(h: np.ndarray) -> np.ndarray:
    return ((h & np.uint64(0xFFFF)).astype(np.int32) - 32768).astype(np.float32) / np.float32(32768.0)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


class Oracle:
    """An independent NumPy transcription of the official DFly2 math (SGLang hy4_flash_squash:
    hunyuan_v4_flash_dfly.py's HYV4FlashDFly.propose/_greedy, HYV4FlashDFlyLayer.forward,
    HYV4FlashDFlyFusion/HiddenCorrection, dfly_utils.build_draft_topk's row order, and the gated
    sparse MLA of hunyuan_v4.py + triton_sparse_mla.py with the learnable sink in the denominator).
    """

    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            self.hdr = {k: v for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"}
            self.data_at = 8 + n
        self._cache: dict[str, np.ndarray] = {}

    def raw(self, name: str) -> np.ndarray:
        d = self.hdr[PREFIX + name]
        with open(self.path, "rb") as fh:
            fh.seek(self.data_at + d["data_offsets"][0])
            return np.frombuffer(fh.read(d["data_offsets"][1] - d["data_offsets"][0]),
                                 dtype="<u2").copy()

    def w(self, name: str) -> np.ndarray:
        """The BF16 tensor widened to f32, with its official shape."""
        if name not in self._cache:
            shape = self.hdr[PREFIX + name]["shape"]
            u = self.raw(name)
            self._cache = {name: (u.astype(np.uint32) << 16).view(np.float32).reshape(shape)}
        return self._cache[name]

    # -- the synthetic target side, bit-identical to tools/test_hy4_dfly_check.cpp
    def embed(self, token: int) -> np.ndarray:
        i = np.arange(H, dtype=np.uint64)
        t = np.full(H, np.uint64(token) & np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        h = _mix64(t * np.uint64(0x9E3779B97F4A7C15)
                   ^ (i * np.uint64(0xC2B2AE3D27D4EB4F)))
        return _unit(h)

    def greedy(self, h: np.ndarray) -> int:
        hs = h[np.arange(64, dtype=np.int64) * 48]
        j = np.arange(VOCAB, dtype=np.uint64)
        tj = j * np.uint64(0x9E3779B97F4A7C15)
        scores = np.zeros(VOCAB, np.float32)
        with np.errstate(over="ignore"):  # uint64 wraparound is the intended arithmetic
            for k in range(64):
                scores += hs[k] * _unit(_mix64(tj ^ np.uint64(k) * np.uint64(0xC2B2AE3D27D4EB4F)))
        return int(np.argmax(scores))

    # -- the official math
    @staticmethod
    def rms(x: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        d = np.float32(1.0) / np.sqrt(np.mean(x.astype(np.float32) ** 2, axis=-1,
                                              keepdims=True, dtype=np.float32) + np.float32(EPS))
        return (x * d).astype(np.float32) * gamma

    @staticmethod
    def rope(tail: np.ndarray, pos: int) -> None:
        j = np.arange(ROPE // 2)
        t = np.float64(pos) * np.float64(THETA) ** (-j / np.float64(ROPE // 2))
        c, s = np.cos(t).astype(np.float32), np.sin(t).astype(np.float32)
        a, b = tail[0::2].copy(), tail[1::2].copy()
        tail[0::2] = a * c - b * s
        tail[1::2] = b * c + a * s

    def propose(self, anchor: int, pos0: int, target_hidden: np.ndarray,
                kv: list[np.ndarray], width: int) -> list[int]:
        emb = np.stack([self.embed(anchor)] + [self.embed(MASK)] * (width - 1))
        fused = self.w("mtp_fusion.eh_proj.weight") @ np.concatenate(
            [self.rms(emb[0], self.w("mtp_fusion.enorm.weight")),
             self.rms(target_hidden, self.w("mtp_fusion.hnorm.weight"))])
        emb[0] = emb[0] + self.w("mtp_fusion.gate") * fused
        A, B = emb.copy(), np.zeros_like(emb)
        for l in range(L):
            # HYV4FlashDFlyLayer.forward, statement by statement: the residual keeps the RAW sum
            # s = A + B; input_layernorm(s) feeds only attention (and its output gate); B = s + o.
            s = A + B
            x = self.rms(s, self.w(f"{l}.input_layernorm.weight"))
            kvrows = x @ self.w(f"{l}.self_attn.kv_a_proj_with_mqa.weight").T
            kvrows[:, :VLO] = self.rms(kvrows[:, :VLO], self.w(f"{l}.self_attn.kv_a_layernorm.weight"))
            own = kvrows.copy()
            for j in range(width):
                self.rope(own[j, VLO:], pos0 + j)
            ql = self.rms(x @ self.w(f"{l}.self_attn.q_a_proj.weight").T,
                          self.w(f"{l}.self_attn.q_a_layernorm.weight"))
            q = ql @ self.w(f"{l}.self_attn.q_b_proj.weight").T
            q = q.reshape(width, HEADS, NOPE + ROPE)
            for j in range(width):
                for h in range(HEADS):
                    self.rope(q[j, h, NOPE:], pos0 + j)
            kvb = self.w(f"{l}.self_attn.kv_b_proj.weight").reshape(HEADS, NOPE + VL, VLO)
            Wk, Wv = kvb[:, :NOPE, :], kvb[:, NOPE:, :]
            qlat = np.einsum("whd,hdc->whc", q[:, :, :NOPE], Wk, optimize=True)
            sinks = self.w(f"{l}.self_attn.learnable_sink_param")
            vals = np.zeros((width, HEADS * VL), np.float32)
            for j in range(width):
                rows = np.concatenate([kv[l], own[: j + 1]], axis=0)  # history, then slots 0..j
                s_j = (qlat[j] @ rows[:, :VLO].T
                       + q[j, :, NOPE:] @ rows[:, VLO:].T) * np.float32(1.0 / 16.0)
                m = np.maximum(s_j.max(axis=1), sinks)
                p = np.exp(s_j - m[:, None])
                denom = p.sum(axis=1) + np.exp(sinks - m)
                u = (p @ rows[:, :VLO]) / denom[:, None]
                vals[j] = np.einsum("hc,hvc->hv", u, Wv, optimize=True).reshape(-1)
            gate = x @ self.w(f"{l}.self_attn.linear_gate.weight").T
            vals = vals / (1.0 + np.exp(-gate))
            o = self.rms(vals @ self.w(f"{l}.self_attn.o_proj.weight").T,
                         self.w(f"{l}.self_attn.post_proj_norm.weight"))
            B = s + o
            xm = self.rms(B, self.w(f"{l}.post_attention_layernorm.weight"))
            act = _silu(xm @ self.w(f"{l}.mlp.gate_proj.weight").T) * (
                xm @ self.w(f"{l}.mlp.up_proj.weight").T)
            A = act @ self.w(f"{l}.mlp.down_proj.weight").T
        hidden = self.rms(A + B, self.w("final_norm.weight"))
        prev, drafts = anchor, []
        for step in range(width - 1):
            pe = self.embed(prev)
            cat = np.concatenate([self.rms(hidden[step + 1],
                                           self.w("hidden_correction.hidden_norm.weight")),
                                  self.rms(pe, self.w("hidden_correction.embed_norm.weight"))])
            delta = (_silu(cat @ self.w("hidden_correction.gate_proj.weight").T)
                     * (cat @ self.w("hidden_correction.up_proj.weight").T)) \
                @ self.w("hidden_correction.down_proj.weight").T
            corrected = hidden[step + 1] + delta
            prev = self.greedy(corrected)
            drafts.append(prev)
        self._cache.clear()
        return drafts


def episode_files(dirname: Path, width: int, count: int, rounds: int, seed: int) -> None:
    dirname.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    (dirname / "tokens.bin").write_bytes(
        rng.integers(0, VOCAB, size=rounds, dtype=np.int64).astype("<i8").tobytes())
    (dirname / "pos0s.bin").write_bytes(
        (1000 + np.arange(rounds, dtype=np.int64) * width).astype("<i8").tobytes())
    hid = (rng.standard_normal((rounds, H), dtype=np.float32) * 0.05)
    (dirname / "hidden.bin").write_bytes(hid.astype("<f4").tobytes())
    kvv = (rng.standard_normal((rounds, L, count, VLO + ROPE), dtype=np.float32) * 0.04)
    (dirname / "kv.bin").write_bytes(kvv.astype("<f4").tobytes())


def residual_skip_mutation(exe: Path, sidecar: Path, label: str, verbose: bool) -> bool:
    """Regression test for the residual skip (found by independent review): the residual must add
    the RAW pre-norm sum s = A + B around attention, never the normed input.  Compiles a mutant
    that adds the normed input instead and requires its drafts to differ from the correct build's
    on the same episode - so a shared misreading in oracle+drafter cannot hide behind parity.
    """
    src = (ROOT / "src/program/hy4_dfly.cpp").read_text()
    good = "for (int i = 0; i < kHidden; ++i) b[i] = s[i] + o[i];"
    assert good in src, "the residual-skip marker line is gone from src/program/hy4_dfly.cpp"
    bad = good.replace("s[i]", "xn[i]")
    msrc = WORK / "hy4_dfly_mutant.cpp"
    msrc.write_text(src.replace(good, bad))
    exe_m = WORK / "test_hy4_dfly_check_mutant"
    cmd = ["g++", "-std=c++17", "-O2", "-mavx2", "-mfma", "-mf16c", "-fopenmp",
           "-I", str(ROOT / "include"), "-I", str(ROOT / "src/program"),
           str(ROOT / "tools/test_hy4_dfly_check.cpp"), str(msrc), "-o", str(exe_m)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, "mutant compile failed: " + r.stderr
    # the widest episode: 16 greedy draws, the most argmax chances to diverge
    width, count, rounds, seed = 17, 96, 1, 44
    d = WORK / f"episode_{label}_{width}_{count}"
    episode_files(d, width, count, rounds, seed)
    good_out = run(exe, sidecar, "--width", str(width), "--count", str(count),
                   "--rounds", str(rounds), "--data-dir", str(d))
    mut_out = run(exe_m, sidecar, "--width", str(width), "--count", str(count),
                  "--rounds", str(rounds), "--data-dir", str(d))
    assert good_out.returncode == 0 and mut_out.returncode == 0, \
        good_out.stdout + good_out.stderr + mut_out.stdout + mut_out.stderr
    g = [l for l in good_out.stdout.splitlines() if l.startswith("DRAFT")]
    b = [l for l in mut_out.stdout.splitlines() if l.startswith("DRAFT")]
    differs = g != b
    if verbose:
        log(f"[{label}] correct: {g[0] if g else '?'}")
        log(f"[{label}] mutant : {b[0] if b else '?'}")
    log(f"[{label}] residual-skip mutation "
        f"{'distinguished (drafts differ)' if differs else 'NOT DISTINGUISHED'}")
    return differs


def parity(exe: Path, sidecar: Path, label: str) -> bool:
    """Draft-token parity against the oracle over several widths/counts."""
    ok = True
    for width, count, rounds, seed in [(4, 2048, 1, 11), (8, 256, 2, 22), (2, 1, 1, 33), (17, 96, 1, 44)]:
        d = WORK / f"episode_{label}_{width}_{count}"
        episode_files(d, width, count, rounds, seed)
        r = run(exe, sidecar, "--width", str(width), "--count", str(count),
                "--rounds", str(rounds), "--data-dir", str(d))
        assert r.returncode == 0, r.stdout + r.stderr
        cxx = {}
        for line in r.stdout.splitlines():
            if line.startswith("MS"):
                _, rd, ms = line.split()
                log(f"[{label}] round {rd}: {float(ms):.0f} ms per draft round (C++, width {width}, count {count})")
            if line.startswith("DRAFT"):
                _, rd, *toks = line.split()
                cxx[int(rd)] = [int(t) for t in toks]
        oracle = Oracle(sidecar)
        hid = np.fromfile(d / "hidden.bin", "<f4").reshape(rounds, H)
        kvv = np.fromfile(d / "kv.bin", "<f4").reshape(rounds, L, count, VLO + ROPE)
        toks = np.fromfile(d / "tokens.bin", "<i8")
        pos0s = np.fromfile(d / "pos0s.bin", "<i8")
        for rd in range(rounds):
            kv = [kvv[rd, l] for l in range(L)]
            t0 = time.time()
            want = oracle.propose(int(toks[rd]), int(pos0s[rd]), hid[rd], kv, width)
            got = cxx[rd]
            good = want == got
            ok &= good
            log(f"[{label}] width {width} count {count} round {rd}: "
                f"{'match' if good else 'MISMATCH'} ({time.time() - t0:.1f} s oracle)"
                f" drafts={got}" + ("" if good else f" oracle={want}"))
    return ok


def real_header_check(sidecar: Path) -> bool:
    hdr, _ = header_of(sidecar)
    real = {k: (v["dtype"], tuple(v["shape"])) for k, v in hdr.items() if k != "__metadata__"}
    spec = {}
    for leaf, shape, _c in SPECS:
        spec[PREFIX + leaf] = ("BF16", shape)
    if real == spec:
        log("real header equals the fixture spec exactly (87 tensors)")
        return True
    log(f"real header mismatch: only-real={sorted(set(real) - set(spec))[:4]} "
        f"only-spec={sorted(set(spec) - set(real))[:4]}")
    diff = [k for k in set(real) & set(spec) if real[k] != spec[k]]
    log(f"differing entries: {[(k, real[k], spec[k]) for k in sorted(diff)[:4]]}")
    return False


def download_sidecar(dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size == SIDEAR_BYTES:
        return dest
    others = [p.name for p in dest.parent.glob("model-*-of-*.safetensors")
              if p.name != SIDEAR_NAME]
    assert not others, f"other model shards already present in {dest.parent}: {others}"
    free = shutil.disk_usage(dest.parent).free
    assert free > 4 * (1 << 30), f"only {free >> 30} GiB free in {dest.parent}"
    log(f"downloading {SIDEAR_URL} ({SIDEAR_BYTES:,} bytes) ...")
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(SIDEAR_URL) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh, 1 << 22)
    assert tmp.stat().st_size == SIDEAR_BYTES, tmp.stat().st_size
    tmp.rename(dest)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar", type=Path, help="the real BF16 sidecar to also test against")
    ap.add_argument("--download-sidecar", action="store_true",
                    help=f"fetch ONLY {SIDEAR_NAME} into /tmp/opencode and test it")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    exe = compile_check(args.verbose)
    base = synthetic_sidecar()

    ok = True
    r = run(exe, base, "--check")
    print(r.stdout, end="")
    if r.returncode != 0 and not r.stdout:
        print(r.stderr, end="")
    ok &= r.returncode == 0 and "CHECK all" in r.stdout
    log(f"invariant battery on the synthetic sidecar: {'ok' if ok else 'FAILED'}")

    ok &= rejection_tests(exe, base)
    ok &= parity(exe, base, "synthetic")
    ok &= residual_skip_mutation(exe, base, "synthetic", args.verbose)

    if args.download_sidecar:
        args.sidecar = download_sidecar(Path("/tmp/opencode") / SIDEAR_NAME)
    if args.sidecar:
        real = args.sidecar
        assert real.stat().st_size == SIDEAR_BYTES, f"{real}: {real.stat().st_size:,} bytes"
        ok &= real_header_check(real)
        r = run(exe, real, "--check")
        print(r.stdout, end="")
        if r.returncode != 0 and not r.stdout:
            print(r.stderr, end="")
        good = r.returncode == 0 and "CHECK all" in r.stdout
        ok &= good
        log(f"invariant battery on the real sidecar: {'ok' if good else 'FAILED'}")
        ok &= parity(exe, real, "real")
        ok &= residual_skip_mutation(exe, real, "real", args.verbose)

    log("ALL OK" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
