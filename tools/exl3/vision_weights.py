"""tools/exl3/vision_weights.py - the vision encoder of a bundled-EXL3 Qwen4 / Qwen3.8 model, as HF tensors in memory.

The EXL3 checkpoints keep the vision tower either inside the model shards (`model.visual.*` in the shard index,
Qwen4-35B) or in a standalone file (`vision_k6.safetensors`, Qwen3.8-Flash-Next).  Most of its linears are EXL3
(`.trellis` + `.suh` + `.svh` + a `.mul1` marker), the rest is dense F16/BF16.  This module finds them, reconstructs
the EXL3 ones on the CPU with the numpy reference in `tools/exl3` (numpy only: no torch, no GPU, nothing written)
and returns a dict of numpy arrays under the HF names with `model.visual.` stripped:

    from exl3.vision_weights import load_vision_weights, vision_sources, vision_config
    print(vision_sources(model_dir).describe())            # dry run: files, which tensors are EXL3
    w = load_vision_weights(model_dir)                     # {"blocks.0.attn.qkv.weight": (3456, 1152), ...}
    cfg = vision_config(model_dir)                         # config.json's vision_config

Shapes are what the HF `Qwen3VLVisionModel` modules expect: linear weights `(out, in)`, patch embedding
`(hidden, 3, 2, 16, 16)`, `pos_embed.weight` `(2304, hidden)`.

Three things in the checkpoints are decided here:

* **Orientation.**  EXL3 stores `W = diag(suh).H.W_hat.H.diag(svh)` as `(in, out)`; HF wants `(out, in)`, so every
  reconstructed linear is transposed once.  (Without the transpose the error against the dense original is 100 %;
  with it 0.5 %, see below.)
* **Q, K, V.**  The checkpoints hold the attention input projection twice: the original dense
  `blocks.N.attn.qkv.weight` `(3*hidden, hidden)` AND the quantized model as `attn.{q,k,v}_proj` EXL3 linears.
  The returned `attn.qkv.weight` is the concatenation q|k|v of the three RECONSTRUCTED tensors, i.e. the weights the
  quantized model runs with; the dense original is returned beside it as `attn.qkv.weight.dense`.  The bias is the
  dense `attn.qkv.bias` (it equals the concatenation of the q/k/v biases to 3e-8, checked at load).  So besides
  the `*.qkv.weight.dense` copies the dict is exactly the HF state dict of the tower (333 tensors).
  `fuse_qkv=False` leaves the attention tensors as stored: the split `attn.{q,k,v}_proj.{weight,bias}` (decoded)
  beside the dense `attn.qkv.{weight,bias}`.
* **Padding.**  The MLP's first linear is padded to a multiple of 32 outputs (4304 -> 4352 in these towers), and
  the second one to as many inputs.  The padding is exact and is removed: fc1's padded weight rows AND bias are
  exactly 0 (checked, load refuses otherwise), so the padded activations are 0 and `gelu(0) = 0`; fc2's padded
  columns carry a small trellis residue (EXL3 has no all-zero tile) but multiply that exact 0, here and in the
  original runtime alike, so they are cropped without a zero test.

Measured on the local checkpoints (numpy, one CPU core): the reconstructed q|k|v match the dense original beside them
with 0.47-0.62 % mean relative error at 8 bits (Qwen4-35B 4.5 bpw, `vision_bits` 8) and 1.76-2.18 % at 6 bits
(Qwen3.8-Flash-Next `vision_k6`), which is the quantization error; the Uncensored build (333 dense tensors) passes
through widened exactly.  A whole tower loads in about 35 s.
"""
from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:                                                   # imported as a package (tools on sys.path) ...
    from .codebook import CB_3INST, CB_MCG, CB_MUL1
    from .reconstruct import weight_from_what, decode_weight_hat
except ImportError:                                    # ... or run as a script from inside tools/exl3
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from exl3.codebook import CB_3INST, CB_MCG, CB_MUL1                 # noqa: E402
    from exl3.reconstruct import weight_from_what, decode_weight_hat    # noqa: E402

VISUAL_PREFIX = "model.visual."
EXL3_PARTS = ("trellis", "suh", "svh", "mul1", "mcg")
_FC1, _FC2 = "mlp.linear_fc1", "mlp.linear_fc2"

_DTYPES = {"F16": np.float16, "BF16": np.uint16, "F32": np.float32, "I16": np.int16, "I32": np.int32, "U8": np.uint8}
_DENSE = ("F16", "BF16", "F32")


class VisionWeightsError(RuntimeError):
    """The model directory does not hold a vision tower this module can read."""


# ---------------------------------------------------------------------------- safetensors, read only, mmap

class _Safetensors:
    """One safetensors file: the header is parsed once, tensors are memory-mapped on demand."""

    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if n <= 0 or n > (64 << 20):
                raise VisionWeightsError("%s: not a safetensors file" % path)
            self.header: dict[str, Any] = json.loads(f.read(n))
        self._data = 8 + n
        self._maps: dict[str, np.ndarray] = {}

    def names(self) -> list[str]:
        return [k for k in self.header if k != "__metadata__"]

    def info(self, name: str) -> tuple[str, tuple[int, ...]]:
        m = self.header.get(name)
        if m is None:
            raise VisionWeightsError("%s has no tensor %s" % (self.path.name, name))
        return m["dtype"], tuple(m["shape"])

    def raw(self, name: str) -> np.ndarray:
        """The stored array in its stored dtype (BF16 stays uint16; `dense` widens it)."""
        m = self._maps.get(name)
        if m is None:
            dtype, shape = self.info(name)
            if dtype not in _DTYPES:
                raise VisionWeightsError("%s: unsupported dtype %s" % (name, dtype))
            lo, hi = self.header[name]["data_offsets"]
            m = np.memmap(self.path, dtype=_DTYPES[dtype], mode="r", offset=self._data + lo, shape=shape)
            self._maps[name] = m
        return m

    def dense(self, name: str) -> np.ndarray:
        """A dense float tensor as float32 in memory (F16 and BF16 are widened exactly)."""
        dtype, _ = self.info(name)
        if dtype not in _DENSE:
            raise VisionWeightsError("%s is %s, not a dense float tensor" % (name, dtype))
        a = np.asarray(self.raw(name))
        return (a.astype(np.uint32) << 16).view(np.float32) if dtype == "BF16" else a.astype(np.float32)


# ---------------------------------------------------------------------------- discovery

@dataclass(frozen=True)
class VisionSource:
    """Where the vision tower lives.  `location` maps an HF name (prefix stripped) to (file, stored name);
    `exl3` lists the HF base names of the EXL3 linears; `padded` maps an HF name to the axis that is padded."""
    files: dict[str, _Safetensors]
    location: dict[str, tuple[str, str]]
    exl3: tuple[str, ...]
    padded: dict[str, int]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self.location))

    def bits(self, base: str) -> int:
        """Bits per weight of the EXL3 linear `base`, from its trellis: 16 words per 256 weights per bit."""
        fname, sname = self.location[base + ".trellis"]
        return self.files[fname].info(sname)[1][2] * 16 // 256

    def tensor(self, name: str) -> tuple[str, np.ndarray]:
        """Return the stored dtype and a view of the tensor without expanding its weights."""
        file, stored = self.location[name]
        shard = self.files[file]
        return shard.info(stored)[0], shard.raw(stored)

    def codebook(self, name: str) -> int:
        if name + ".mul1" in self.location:
            return CB_MUL1
        if name + ".mcg" in self.location:
            return CB_MCG
        return CB_3INST

    def describe(self) -> str:
        parts = {b + "." + p for b in self.exl3 for p in EXL3_PARTS}
        dense = sum(1 for n in self.location if n not in parts)
        widths = sorted({self.bits(b) for b in self.exl3})
        kinds: dict[str, int] = {}
        for n, axis in self.padded.items():
            k = "%s (axis %d)" % (re.sub(r"blocks\.\d+\.", "blocks.N.", n), axis)
            kinds[k] = kinds.get(k, 0) + 1
        lines = ["vision tower: %d tensors in %s" % (len(self.location), ", ".join(sorted(self.files))),
                 "  EXL3 linears: %d at %s bit(s)   dense tensors: %d"
                 % (len(self.exl3), "/".join(map(str, widths)) or "-", dense)]
        lines += ["  padded: %s x%d" % (k, c) for k, c in sorted(kinds.items())]
        return "\n".join(lines)


def _shard_files(model_dir: Path) -> list[Path]:
    idx = model_dir / "model.safetensors.index.json"
    out: list[Path] = []
    if idx.is_file():
        wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
        out += [model_dir / s for s in sorted(set(wm.values()))]
    out += sorted(model_dir.glob("vision*.safetensors"))
    seen, uniq = set(), []
    for p in out:
        if p not in seen and p.is_file():
            seen.add(p)
            uniq.append(p)
    return uniq


def vision_config(model_dir: Path) -> dict[str, Any]:
    """`config.json`'s `vision_config` (the Qwen3-VL ViT: hidden_size, intermediate_size, depth, num_heads, ...)."""
    cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    for c in (cfg.get("vision_config"), cfg.get("thinker_config", {}).get("vision_config")):
        if isinstance(c, dict) and c.get("hidden_size"):
            return c
    raise VisionWeightsError("%s: no vision_config in config.json" % model_dir)


def vision_sources(model_dir: Path) -> VisionSource:
    """Dry run: which files hold the vision tower, which tensors are EXL3, which are padded.  Decodes nothing."""
    model_dir = Path(model_dir)
    files: dict[str, _Safetensors] = {}
    location: dict[str, tuple[str, str]] = {}
    for p in _shard_files(model_dir):
        st = _Safetensors(p)
        hit = False
        for k in st.names():
            if k.startswith(VISUAL_PREFIX):
                location[k[len(VISUAL_PREFIX):]] = (p.name, k)
                hit = True
        if hit:
            files[p.name] = st
    if not location:
        raise VisionWeightsError("%s: no %s* tensors in the shard index or a standalone vision*.safetensors"
                                 % (model_dir, VISUAL_PREFIX))
    bases = {n[: -len(part) - 1] for n in location for part in EXL3_PARTS if n.endswith("." + part)}
    for b in sorted(bases):
        for need in ("trellis", "suh", "svh"):
            if (b + "." + need) not in location:
                raise VisionWeightsError("EXL3 linear %s has no .%s" % (b, need))
            dtype, _ = files[location[b + "." + need][0]].info(location[b + "." + need][1])
            if need != "trellis" and dtype not in _DENSE:
                raise VisionWeightsError("%s.%s is %s: only the unpacked suh/svh form is supported" % (b, need, dtype))
    inter = int(vision_config(model_dir)["intermediate_size"])
    padded: dict[str, int] = {}
    for b in sorted(bases):
        fname, sname = location[b + ".trellis"]
        ki, nj, _ = files[fname].info(sname)[1]
        if b.endswith(_FC1) and nj * 16 > inter:
            padded[b + ".weight"] = 0
        if b.endswith(_FC2) and ki * 16 > inter:
            padded[b + ".weight"] = 1
    for n, (fname, sname) in sorted(location.items()):
        if n.endswith(_FC1 + ".bias") and files[fname].info(sname)[1][0] > inter:
            padded[n] = 0
    return VisionSource(files, location, tuple(sorted(bases)), padded)


# ---------------------------------------------------------------------------- reconstruction

def _exl3_weight(source: VisionSource, base: str) -> np.ndarray:
    """One EXL3 linear as HF `(out, in)` float32."""
    _, trellis = source.tensor(base + ".trellis")
    file, stored = source.location[base + ".suh"]
    suh = source.files[file].dense(stored)
    file, stored = source.location[base + ".svh"]
    svh = source.files[file].dense(stored)
    ki, nj, _ = trellis.shape
    if suh.shape != (ki * 16,) or svh.shape != (nj * 16,):
        raise VisionWeightsError("%s: suh %s / svh %s do not match trellis %s" % (base, suh.shape, svh.shape, trellis.shape))
    w = weight_from_what(decode_weight_hat(trellis, source.codebook(base)), suh, svh)        # (in, out)
    return np.ascontiguousarray(w.T, dtype=np.float32)


def _crop(a: np.ndarray, axis: int, size: int) -> np.ndarray:
    return np.ascontiguousarray(np.take(a, range(size), axis=axis))


def _pad_is_zero(name: str, a: np.ndarray, axis: int, size: int) -> bool:
    n = a.shape[axis]
    if n <= size:
        return True
    pad = np.take(a, range(size, n), axis=axis)
    return pad.size == 0 or float(np.abs(pad).max()) == 0.0


def load_vision_weights(model_dir: Path, *, source: VisionSource | None = None,
                        dtype: Any = np.float32, fuse_qkv: bool = True) -> dict[str, np.ndarray]:
    """The whole vision tower as `{HF name: array}` (prefix `model.visual.` stripped), decoded on the CPU.

    dtype     np.float32 (default) or np.float16, for every array (numpy has no bfloat16)
    fuse_qkv  True: `blocks.N.attn.qkv.weight` = the reconstructed q|k|v, the dense original beside it (if any) as
              `attn.qkv.weight.dense`.  False: the split `attn.{q,k,v}_proj.{weight,bias}` and no fused tensor
              from them (a dense `attn.qkv.weight` stored in the file is still returned).
    Returns C-contiguous arrays; linear weights are `(out, in)`.  Raises VisionWeightsError on anything unexpected.
    """
    model_dir = Path(model_dir)
    dtype = np.dtype(np.float32 if dtype is None else dtype)
    if dtype not in (np.float32, np.float16):
        raise ValueError("dtype must be float32 or float16")
    src = source if source is not None else vision_sources(model_dir)
    inter = int(vision_config(model_dir)["intermediate_size"])
    exl3 = set(src.exl3)
    parts = {b + "." + p for b in exl3 for p in EXL3_PARTS}       # the biases beside an EXL3 linear are dense
    out: dict[str, np.ndarray] = {}
    for n in src.names:                                            # dense tensors
        if n in parts:
            continue
        fname, sname = src.location[n]
        a = src.files[fname].dense(sname)
        if n in src.padded and not _pad_is_zero(n, a, src.padded[n], inter):
            raise VisionWeightsError("%s: its padding is not zero, refusing to crop it" % n)
        out[n] = _crop(a, src.padded[n], inter) if n in src.padded else a
    for b in src.exl3:                                             # EXL3 linears
        w = _exl3_weight(src, b)
        if (b + ".weight") in src.padded:
            axis = src.padded[b + ".weight"]
            if b.endswith(_FC1):                                   # what makes the fc2 crop exact
                if not _pad_is_zero(b + ".weight", w, axis, inter) or not _pad_is_zero(b + ".bias", out[b + ".bias"], 0, inter):
                    raise VisionWeightsError("%s: the padded neurons are not exactly zero, refusing to crop" % b)
            w = _crop(w, axis, inter)
        out[b + ".weight"] = w
    attns = sorted({n[: -len(".q_proj.weight")] for n in out if n.endswith(".q_proj.weight")})
    for a in attns:
        q, k, v = (out.pop(a + p) for p in (".q_proj.weight", ".k_proj.weight", ".v_proj.weight"))
        if not fuse_qkv:
            out.update({a + ".q_proj.weight": q, a + ".k_proj.weight": k, a + ".v_proj.weight": v})
            continue
        bs = [out.pop(a + p) for p in (".q_proj.bias", ".k_proj.bias", ".v_proj.bias") if (a + p) in out]
        if bs and (a + ".qkv.bias") in out:
            gap = np.abs(np.concatenate(bs) - out[a + ".qkv.bias"]).max()
            if float(gap) > 1e-5:                   # measured 0 .. 3e-8 on the local checkpoints
                raise VisionWeightsError("%sqkv.bias does not match the q/k/v biases beside it (max %g)" % (a, float(gap)))
        elif bs:
            out[a + ".qkv.bias"] = np.concatenate(bs)
        if a + ".qkv.weight" in out:
            out[a + ".qkv.weight.dense"] = out[a + ".qkv.weight"]
        out[a + ".qkv.weight"] = np.concatenate([q, k, v], axis=0)
    for k in list(out):
        out[k] = np.ascontiguousarray(out[k].astype(dtype))
    return out


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser(description="whole-load check of a bundled vision tower (CPU only, writes nothing)")
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--dtype", default="float32", choices=("float32", "float16"))
    a = ap.parse_args()
    print(vision_sources(a.model_dir).describe())
    t0 = time.time()
    w = load_vision_weights(a.model_dir, dtype=a.dtype)
    bad = sorted(k for k, v in w.items() if not np.isfinite(v).all())
    print("loaded %d tensors, %.1f MiB %s, %.1f s, non-finite: %s"
          % (len(w), sum(v.nbytes for v in w.values()) / 2**20, a.dtype, time.time() - t0, bad or "none"))
    for k in ("patch_embed.proj.weight", "pos_embed.weight", "blocks.0.attn.qkv.weight", "blocks.0.mlp.linear_fc1.weight",
              "blocks.0.mlp.linear_fc2.weight", "merger.linear_fc1.weight", "merger.linear_fc2.weight"):
        if k in w:
            print("  %-32s %s" % (k, w[k].shape))
