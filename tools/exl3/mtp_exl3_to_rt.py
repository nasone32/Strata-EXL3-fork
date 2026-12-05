#!/usr/bin/env python3
"""Build a Strata MTP rt/ directory directly from an EXL3 checkpoint containing bundled mtp.* tensors.

Usage:
    .venv/bin/python tools/exl3/mtp_exl3_to_rt.py --model-dir <exl3_dir> --out <rt_dir>
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import struct
import sys
import threading
import time
from pathlib import Path
import numpy as np


def _mul1_lut() -> np.ndarray:
    w = np.arange(65536, dtype=np.uint64)
    x = (w * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    s = ((x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)).astype(np.uint16)
    h = (np.uint16(0x6400) + s).view(np.float16).astype(np.float32)
    return (h * np.float32(0.00676727294921875) - np.float32(10.3828125)).astype(np.float16)


LUT = _mul1_lut()


def _build_perm():
    perm = []
    for t in range(32):
        r0 = (t % 4) * 2
        c0 = t // 4
        perm.extend([
            (r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0),
            (r0, c0 + 8), (r0 + 1, c0 + 8), (r0 + 8, c0 + 8), (r0 + 9, c0 + 8),
        ])
    return np.array([p[0] for p in perm], dtype=np.int32), np.array([p[1] for p in perm], dtype=np.int32)


PERM_R, PERM_C = _build_perm()


def _fwht128_mat() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0).astype(np.float32)


H128 = _fwht128_mat()


def decode_exl3_linear_f32_transposed(trellis_u16: np.ndarray, suh_f16: np.ndarray, svh_f16: np.ndarray) -> np.ndarray:
    """Decode EXL3 [ki, nj, P] (integer K = P/16 or half-integer K+0.5 = P/16, mul1) -> float32 [out, in]."""
    ki, nj, P = trellis_u16.shape
    if P % 8 != 0 or P < 16 or P > 128:
        raise ValueError(f"expected integer or half-integer EXL3 K (P=16*K), got P={P}")
    two_k = P // 8
    nw = 4 * two_k
    ring_bits = 128 * two_k
    p32 = np.ascontiguousarray(trellis_u16).view(np.uint32).reshape(ki * nj, nw)

    v = np.arange(256, dtype=np.int32)
    if two_k % 2 == 0:
        K = two_k // 2
        b_end = (v + 1) * K
    else:
        K = two_k // 2
        # Half-integer EXL3 trellis alternates K+1 and K bits per value.
        b_end = ((v + 1) // 2) * (K + 1) + (v + 1 - (v + 1) // 2) * K
    b0 = b_end - 16 + ring_bits
    b2 = b0 + 16
    i0 = (b0 >> 5) % nw
    i1 = ((b2 - 1) >> 5) % nw
    s1 = (((b2 - 1) | 31) + 1 - b2).astype(np.uint64)

    w0 = p32[:, i0].astype(np.uint64)
    w1 = p32[:, i1].astype(np.uint64)
    win = (((w0 << np.uint64(32)) | w1) >> s1[None, :]).astype(np.uint16)
    vals = LUT[win].astype(np.float32)

    tiles = np.empty((ki, nj, 16, 16), dtype=np.float32)
    tiles[:, :, PERM_R, PERM_C] = vals.reshape(ki, nj, 256)
    w_hat = tiles.transpose(0, 2, 1, 3).reshape(ki * 16, nj * 16)
    k_dim, n_dim = ki * 16, nj * 16
    w1 = np.einsum("ab,ibjn->iajn", H128, w_hat.reshape(k_dim // 128, 128, n_dim // 128, 128), optimize=True)
    w2 = np.einsum("iajb,bc->iajc", w1, H128, optimize=True).reshape(k_dim, n_dim)
    w2 *= suh_f16.astype(np.float32)[:, None]
    w2 *= svh_f16.astype(np.float32)[None, :]
    return np.ascontiguousarray(w2.T)


def q8_0(x: np.ndarray) -> bytes:
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def q2_0_blocks(w: np.ndarray) -> np.ndarray:
    x = w.reshape(-1, 64).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    best_err = np.full((x.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(x * inv), -1, 2)
        err = ((q * d - x) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(x * inv), -1, 2) + 1).astype(np.uint8)
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32).view(np.uint32)
    r = (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    return r.astype(np.uint16)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    H = tc["hidden_size"]
    FF = tc["moe_intermediate_size"]
    NE = tc["num_experts"]
    blob_bytes = 3 * (H * FF * 18 // 64)

    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shards = {}
    io_lock = threading.Lock()
    for k, fn in idx.items():
        if k.startswith("mtp.") and fn not in shards:
            p = model_dir / fn
            f = open(p, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            shards[fn] = (f, 8 + hlen, hdr)

    def read_raw(name: str):
        fn = idx[name]
        f, dstart, hdr = shards[fn]
        meta = hdr[name]
        off0 = dstart + meta["data_offsets"][0]
        sz = meta["data_offsets"][1] - meta["data_offsets"][0]
        if hasattr(os, "pread"):
            raw = os.pread(f.fileno(), sz, off0)
        else:
            with io_lock:
                f.seek(off0)
                raw = f.read(sz)
        dt = meta["dtype"]
        sh = meta["shape"]
        if dt == "I16":
            return np.frombuffer(raw, dtype="<u2").reshape(sh), dt
        if dt == "F16":
            return np.frombuffer(raw, dtype="<f2").reshape(sh), dt
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").reshape(sh)
            return (u16.astype(np.uint32) << 16).view(np.float32), dt
        if dt == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(sh), dt
        raise ValueError(f"unsupported dtype {dt} for {name}")

    def decode_linear(base: str) -> np.ndarray:
        tr, _ = read_raw(base + ".trellis")
        suh, _ = read_raw(base + ".suh")
        svh, _ = read_raw(base + ".svh")
        return decode_exl3_linear_f32_transposed(tr, suh, svh)

    def pack_one_expert(e: int) -> bytes:
        stem = f"mtp.layers.0.mlp.experts.{e}"
        gw = decode_linear(f"{stem}.gate_proj")
        uw = decode_linear(f"{stem}.up_proj")
        dw = decode_linear(f"{stem}.down_proj")
        gb = q2_0_blocks(gw).reshape(FF, H // 64, 18)
        ub = q2_0_blocks(uw).reshape(FF, H // 64, 18)
        inter = np.empty((2 * FF, H // 64, 18), dtype=np.uint8)
        inter[0::2] = gb
        inter[1::2] = ub
        db = q2_0_blocks(dw).reshape(H, FF // 64, 18)
        raw_exp = b"".join([
            inter[:, :, 2:].tobytes(),
            db[:, :, 2:].tobytes(),
            inter[:, :, :2].tobytes(),
            db[:, :, :2].tobytes(),
        ])
        assert len(raw_exp) == blob_bytes
        return raw_exp

    t0 = time.time()
    workers = min(8, os.cpu_count() or 4)
    print(f"Packing {NE} bundled EXL3 MTP experts -> {out_dir} ({workers} workers) ...", flush=True)
    with open(out_dir / "experts.bin", "wb") as ef, ThreadPoolExecutor(max_workers=workers) as ex:
        for e, raw_exp in enumerate(ex.map(pack_one_expert, range(NE))):
            ef.write(raw_exp)
            if (e + 1) % 64 == 0:
                print(f"  experts {e + 1}/{NE} ({time.time() - t0:.1f}s)", flush=True)

    dense_specs = [
        ("fc_embedding.weight", "mtp.fc_embedding", "exl3_q8"),
        ("fc_hidden.weight", "mtp.fc_hidden", "exl3_q8"),
        ("hyper_connection_mixer.hc_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", "norm1"),
        ("hyper_connection_mixer.input_mix_weight_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", "bf16"),
        ("hyper_connection_mixer.input_mix_weight_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", "bf16"),
        ("attn_hyper_connection.block_inject_weight.weight", "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "bf16"),
        ("attn_hyper_connection.hc_norm.weight", "mtp.layers.0.attn_hyper_connection.hc_norm.weight", "norm1"),
        ("attn_hyper_connection.input_mix_weight_down.weight", "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "bf16"),
        ("attn_hyper_connection.input_mix_weight_up.weight", "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "bf16"),
        ("mlp.gate.weight", "mtp.layers.0.mlp.gate.weight", "bf16"),
        ("mlp.shared_expert.down_proj.weight", "mtp.layers.0.mlp.shared_expert.down_proj", "exl3_q8"),
        ("mlp.shared_expert.gate_proj.weight", "mtp.layers.0.mlp.shared_expert.gate_proj", "exl3_q8"),
        ("mlp.shared_expert.up_proj.weight", "mtp.layers.0.mlp.shared_expert.up_proj", "exl3_q8"),
        ("mlp.shared_expert_gate.weight", "mtp.layers.0.mlp.shared_expert_gate.weight", "bf16"),
        ("mlp_hyper_connection.block_inject_weight.weight", "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", "bf16"),
        ("mlp_hyper_connection.hc_norm.weight", "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "norm1"),
        ("mlp_hyper_connection.input_mix_weight_down.weight", "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", "bf16"),
        ("mlp_hyper_connection.input_mix_weight_up.weight", "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", "bf16"),
        ("self_attn.indexer.index_qk_proj.weight", "mtp.layers.0.self_attn.indexer.index_qk_proj", "exl3_q8"),
        ("self_attn.indexer.k_layernorm.weight", "mtp.layers.0.self_attn.indexer.k_layernorm.weight", "norm1"),
        ("self_attn.indexer.q_layernorm.weight", "mtp.layers.0.self_attn.indexer.q_layernorm.weight", "norm1"),
        ("self_attn.k_norm.weight", "mtp.layers.0.self_attn.k_norm.weight", "norm1"),
        ("self_attn.k_proj.weight", "mtp.layers.0.self_attn.k_proj", "exl3_q8"),
        ("self_attn.o_proj.weight", "mtp.layers.0.self_attn.o_proj", "exl3_q8"),
        ("self_attn.q_norm.weight", "mtp.layers.0.self_attn.q_norm.weight", "norm1"),
        ("self_attn.q_proj.weight", "mtp.layers.0.self_attn.q_proj", "exl3_q8"),
        ("self_attn.v_proj.weight", "mtp.layers.0.self_attn.v_proj", "exl3_q8"),
        ("pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding.weight", "norm1"),
        ("pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight", "norm1"),
    ]

    lines = []
    off = 0
    with open(out_dir / "dense.bin", "wb") as df:
        for short, hf_name, mode in dense_specs:
            if mode == "exl3_q8":
                w = decode_linear(hf_name)
                rows, cols = w.shape
                raw, kind = q8_0(w), "q8_0"
            elif mode == "norm1":
                arr, _ = read_raw(hf_name)
                f32 = arr.astype(np.float32).reshape(-1) + np.float32(1.0)
                rows, cols = 1, f32.size
                raw, kind = f32.tobytes(), "f32"
            elif mode == "bf16":
                arr, _ = read_raw(hf_name)
                f32 = arr.astype(np.float32).reshape(arr.shape[0], -1)
                rows, cols = f32.shape
                raw, kind = f32_to_bf16_u16(f32).tobytes(), "bf16"
            pad = (-off) % 256
            df.write(b"\0" * pad)
            off += pad
            df.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)

    root = Path(__file__).resolve().parents[2]
    dv = root / "data/draft_vocab.bin"
    if dv.is_file() and not (out_dir / "draft_vocab.bin").exists():
        shutil.copyfile(dv, out_dir / "draft_vocab.bin")
    (out_dir / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for f, _, _ in shards.values():
        f.close()
    print(f"Done in {time.time() - t0:.1f}s -> experts.bin {NE * blob_bytes / 1048576:.1f} MiB, dense.bin {off / 1048576:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
