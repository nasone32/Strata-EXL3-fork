"""Packed EXL3 linear projections for the ROCm image encoder.

Keep the int16 trellis resident and decode one strip of columns of W_hat at a
time. As in reconstruct.py, fold the Hadamard transforms into the activations:
    x @ W = ((x * suh) @ H @ W_hat @ H) * svh
"""
from __future__ import annotations

try:                                                   # imported as a package (tools on sys.path) ...
    from .codebook import codebook_lut
    from .reconstruct import HAD_BLOCK, had128, tile_perm_inv
except ImportError:                                    # ... or as a script from inside tools/exl3
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from exl3.codebook import codebook_lut                            # noqa: E402
    from exl3.reconstruct import HAD_BLOCK, had128, tile_perm_inv    # noqa: E402

import numpy as np
import torch

TILE = 16
VALUES = 256                                           # weights per tile
DEFAULT_COLUMNS = 512                                  # decoded output columns per strip


def _round_up(n: int, m: int) -> int:
    return (n + m - 1) // m * m


class PackedVisionOps:
    """EXL3 linears from a resident int16 trellis, with bounded decode scratch."""

    def __init__(self, device="cuda:0", columns: int = DEFAULT_COLUMNS):
        if columns < HAD_BLOCK or columns % HAD_BLOCK:
            raise ValueError("columns must be a positive multiple of 128")
        self.device = torch.device(device)
        self.columns = columns
        self._had = torch.from_numpy(had128()).to(self.device)
        self._perm = torch.from_numpy(np.ascontiguousarray(tile_perm_inv(), dtype=np.int64)).to(self.device)
        self._luts = {}                                # codebook id -> fp16 LUT
        self._windows = {}                             # bits -> (word, shift, mask) int32 metadata

    def _lut(self, codebook: int):
        lut = self._luts.get(codebook)
        if lut is None:
            lut = torch.from_numpy(codebook_lut(codebook)).to(self.device)
            self._luts[codebook] = lut
        return lut

    def _window_meta(self, bits: int):
        """Indices and shifts for the reference 64-bit funnel, split into int32 halves."""
        meta = self._windows.get(bits)
        if meta is None:
            v = np.arange(VALUES, dtype=np.int64)
            end = v * bits + bits + VALUES * bits
            words = bits * VALUES // 32
            i0, i1 = (end - 16) // 32, (end - 1) // 32
            right = (i1 + 1) * 32 - end
            low_mask = 0xFFFF >> np.maximum(right - 16, 0)
            meta = tuple(torch.from_numpy(a.astype(np.int32)).to(self.device) for a in (
                i0 % words, i1 % words, 31 - right, right, low_mask))
            self._windows[bits] = meta
        return meta

    def _strip(self, trellis, lut, first: int, count: int, bits: int):
        """Columns [first, first + count) of W_hat (in, count), decoded from the trellis."""
        i0, i1, left, right, low_mask = self._window_meta(bits)
        tiles = trellis[:, first // TILE:(first + count) // TILE, :]
        pairs = tiles.view(torch.int32)
        # Mask sign extension; split the high word's 32-bit shift into 31 + 1 when right is zero.
        low = (pairs.index_select(-1, i1) >> right) & low_mask
        high = (pairs.index_select(-1, i0) << left) << 1
        windows = (low | high) & 0xFFFF
        values = lut[windows]                          # (in/16, count/16, 256) fp16, stored tile order
        del windows, low, high, pairs
        rows, cols = values.shape[0], values.shape[1]
        values = values[:, :, self._perm].reshape(rows, cols, TILE, TILE).transpose(1, 2)
        return values.reshape(rows * TILE, cols * TILE)

    def linear(self, x, trellis, suh, svh, codebook, out_features, bias=None):
        """`x @ W (+ bias)` for the packed EXL3 linear, see the module docstring."""
        dtype = x.dtype
        if dtype not in (torch.float16, torch.float32):
            raise TypeError("x must be float16 or float32")
        if trellis.dtype != torch.int16 or trellis.dim() != 3:
            raise ValueError("trellis must be an int16 (in/16, out/16, 16*bits) tensor")
        tiles_in, tiles_out, words = trellis.shape
        bits, rem = divmod(words * 16, VALUES)
        if bits < 1 or rem or words % 2:
            raise ValueError("bad trellis tail dim %d (not 256*K/16)" % words)
        stored_in, stored_out = tiles_in * TILE, tiles_out * TILE
        if not 0 < out_features <= stored_out:
            raise ValueError("out_features %d is not in 1..%d" % (out_features, stored_out))
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        rows, inputs = x.shape
        if inputs > stored_in:
            raise ValueError("x has %d inputs, the trellis %d" % (inputs, stored_in))
        suh = torch.as_tensor(suh, device=self.device).reshape(-1)
        svh = torch.as_tensor(svh, device=self.device).reshape(-1)
        if suh.numel() != stored_in or svh.numel() != stored_out:
            raise ValueError("suh %d / svh %d do not match trellis %s"
                             % (suh.numel(), svh.numel(), (stored_in, stored_out)))
        lut = self._lut(codebook)
        had = self._had

        # activations: scale by suh, zero-pad to whole Hadamard blocks, transform
        pad_in = _round_up(stored_in, HAD_BLOCK) - stored_in
        act = x.new_zeros((rows, stored_in + pad_in), dtype=torch.float32)
        act[:, :inputs] = x.float() * suh[:inputs].float()
        act = (act.reshape(rows, -1, HAD_BLOCK) @ had).reshape(rows, -1)[:, :stored_in].to(dtype)

        if bias is not None:
            bias = torch.as_tensor(bias, device=self.device).reshape(-1)
            if bias.numel() != out_features:
                raise ValueError("bias has %d entries, out_features is %d" % (bias.numel(), out_features))
        # strips of output columns: decode, multiply, transform back, scale by svh, add bias, store in x.dtype
        out = torch.empty((rows, out_features), dtype=dtype, device=self.device)
        for first in range(0, out_features, self.columns):
            count = min(self.columns, stored_out - first)
            what = self._strip(trellis, lut, first, count, bits).to(dtype)
            strip = (act @ what).float()
            padded = _round_up(count, HAD_BLOCK)
            if padded != count:
                strip = torch.nn.functional.pad(strip, (0, padded - count))
            strip = strip.reshape(rows, -1, HAD_BLOCK).matmul(had).reshape(rows, padded)
            last = min(first + count, out_features)
            part = strip[:, :last - first] * svh[first:last].float()
            if bias is not None:
                part = part + bias[first:last].float()
            out[:, first:last] = part.to(dtype)
            del what, strip, part
        return out.reshape(*shape[:-1], out_features)
