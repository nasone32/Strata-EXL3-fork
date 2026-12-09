"""Packed EXL3 linear projections for the ROCm image encoder.

Keep the int16 trellis resident and decode one strip of columns of W_hat at a
time. As in reconstruct.py, fold the Hadamard transforms into the activations:
    x @ W = ((x * suh) @ H @ W_hat @ H) * svh

On a HIP GPU one `vision_hip.hip` kernel decodes a strip procedurally into a reused scratch buffer (no 64K lookup
table), one kernel applies the input Hadamard and one the output Hadamard, scale and bias; torch.matmul does the
GEMM.  Without the compiled kernels the pure-PyTorch path below gives the same result (a 64K fp16 LUT and
512-column strips), and it is the reference for the tests.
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

import os

import numpy as np
import torch

TILE = 16
VALUES = 256                                           # weights per tile
DEFAULT_COLUMNS = 4608                                 # decoded output columns per strip (one per layer)
FALLBACK_COLUMNS = 512                                 # the same for the PyTorch path, whose strips are costlier
SCRATCH_ELEMENTS = 4608 * 2304                         # the HIP scratch holds at most this many fp16 (20.3 MiB)


def _round_up(n: int, m: int) -> int:
    return (n + m - 1) // m * m


class PackedVisionOps:
    """EXL3 linears from a resident int16 trellis, with bounded decode scratch."""

    def __init__(self, device="cuda:0", columns: int | None = None):
        """`columns`: decoded output columns per strip.  Default 4608 with the HIP kernels (every layer of the
        Qwen towers is one strip) and 512 with the PyTorch path: wider strips decode faster there but reserve
        more VRAM (measured on an RX 7900 XTX after a 1,024-token warm-up, Qwen4 35B: 970 MiB at 512, 1,002 MiB
        at 1,024, 1,174 MiB at 2,048)."""
        self.device = torch.device(device)
        self._had = torch.from_numpy(had128()).to(self.device)
        self._order = {}                               # strip tile columns -> (1, 16, cols, 16) gather order
        self._luts = {}                                # codebook id -> fp16 LUT
        self._windows = {}                             # (bits, frac) -> (word, shift, mask) int32 metadata
        self._scratch = None                           # reused fp16 W_hat scratch (in, strip columns)
        self._acts, self._acts_key = None, None        # reused transformed input (rows, stored_in) and its key
        self._stream = None                            # HIP stream handle, see set_stream
        self._hip = None
        if self.device.type == "cuda" and os.environ.get("STRATA_VISION_HIP", "1") != "0":
            try:
                from .vision_hip import load
            except ImportError:                        # run as a script from inside tools/exl3
                from vision_hip import load            # noqa: E402
            try:
                self._hip = load(torch.cuda.get_device_properties(self.device).gcnArchName, str(self.device))
            except Exception:                          # noqa: BLE001 - any setup problem: use PyTorch
                self._hip = None
        if columns is None:
            columns = DEFAULT_COLUMNS if self._hip is not None else FALLBACK_COLUMNS
        if columns < HAD_BLOCK or columns % HAD_BLOCK:
            raise ValueError("columns must be a positive multiple of 128")
        self.columns = columns

    def _lut(self, codebook: int):
        lut = self._luts.get(codebook)
        if lut is None:
            lut = torch.from_numpy(codebook_lut(codebook)).to(self.device)
            self._luts[codebook] = lut
        return lut

    def _window_meta(self, bits: int, frac: int):
        """Indices and shifts for the reference 64-bit funnel, split into int32 halves."""
        meta = self._windows.get((bits, frac))
        if meta is None:
            v = np.arange(VALUES, dtype=np.int64)
            m = v % 16
            # exl3.cpp window_end: at a half-integer rate odd positions in each group of 16 take one extra bit
            end = ((v + 1) * bits if not frac else
                   (v // 16) * (16 * bits + 8) + bits * (m + 1) + (m + 1) // 2) + VALUES * bits + 128 * frac
            words = (16 * bits + 8 * frac) // 2
            i0, i1 = (end - 16) // 32, (end - 1) // 32
            right = (i1 + 1) * 32 - end
            low_mask = 0xFFFF >> np.maximum(right - 16, 0)
            meta = tuple(torch.from_numpy(a.astype(np.int32)).to(self.device) for a in (
                i0 % words, i1 % words, 31 - right, right, low_mask))
            self._windows[(bits, frac)] = meta
        return meta

    def _strip(self, trellis, lut, first: int, count: int, bits: int, frac: int = 0):
        """Columns [first, first + count) of W_hat (in, count), decoded from the trellis."""
        i0, i1, left, right, low_mask = self._window_meta(bits, frac)
        tiles = trellis[:, first // TILE:(first + count) // TILE, :]
        pairs = tiles.view(torch.int32)
        # Mask sign extension; split the high word's 32-bit shift into 31 + 1 when right is zero.
        low = (pairs.index_select(-1, i1) >> right) & low_mask
        high = (pairs.index_select(-1, i0) << left) << 1
        windows = (low | high) & 0xFFFF
        values = lut[windows]                          # (in/16, count/16, 256) fp16, stored tile order
        del windows, low, high, pairs
        rows, cols = values.shape[0], values.shape[1]
        # one gather straight into row-major W_hat, (rows, 16, cols, 16): out[ti, r, tj, c] = tc[perm_inv[r*16+c]]
        wide = values.unsqueeze(1).expand(rows, TILE, cols, VALUES)
        order = self._tile_order(cols).expand(rows, TILE, cols, TILE)
        return torch.gather(wide, 3, order).view(rows * TILE, cols * TILE)

    def _tile_order(self, cols: int):
        """(1, 16, cols, 16) int64: for tile row r and tile column c, the stored index of that tile entry."""
        order = self._order.get(cols)
        if order is None:
            order = torch.from_numpy(tile_perm_inv().reshape(1, TILE, 1, TILE).astype(np.int64)).to(self.device)
            order = self._order[cols] = order.expand(1, TILE, cols, TILE).contiguous()
        return order

    def linear(self, x, trellis, suh, svh, codebook, out_features, bias=None):
        """`x @ W (+ bias)` for the packed EXL3 linear, see the module docstring."""
        dtype = x.dtype
        if dtype not in (torch.float16, torch.float32):
            raise TypeError("x must be float16 or float32")
        if trellis.dtype != torch.int16 or trellis.dim() != 3:
            raise ValueError("trellis must be an int16 (in/16, out/16, 16*bits) tensor")
        tiles_in, tiles_out, words = trellis.shape
        bits, frac = self._bits(trellis)
        stored_in, stored_out = tiles_in * TILE, tiles_out * TILE
        if not 0 < out_features <= stored_out:
            raise ValueError("out_features %d is not in 1..%d" % (out_features, stored_out))
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        if not x.is_contiguous():
            x = x.contiguous()
        rows, inputs = x.shape
        if inputs > stored_in:
            raise ValueError("x has %d inputs, the trellis %d" % (inputs, stored_in))
        suh = torch.as_tensor(suh, device=self.device).reshape(-1)
        svh = torch.as_tensor(svh, device=self.device).reshape(-1)
        if suh.numel() != stored_in or svh.numel() != stored_out:
            raise ValueError("suh %d / svh %d do not match trellis %s"
                             % (suh.numel(), svh.numel(), (stored_in, stored_out)))
        if bias is not None:
            bias = torch.as_tensor(bias, device=self.device).reshape(-1)
            if bias.numel() != out_features:
                raise ValueError("bias has %d entries, out_features is %d" % (bias.numel(), out_features))
        if self._hip is not None and self._hip_usable(x, trellis, suh, svh, bias):
            return self._linear_hip(x, trellis, suh, svh, codebook, out_features, bias, bits, frac,
                                   dtype == torch.float32)
        return self._linear_torch(x, trellis, suh, svh, codebook, out_features, bias, bits, frac, dtype,
                                  shape, rows, inputs)

    def _bits(self, trellis):
        """(bits, frac) of a trellis: its tail is 16*bits + 8*frac int16 words (frac: the half of 1.5..3.5 bpw)."""
        words = trellis.shape[2]
        k2, rem = divmod(words * 16, 128)              # half-bit units
        bits, frac = k2 // 2, k2 % 2
        if bits < 1 or rem or words % 2 or (frac and not 1 <= bits <= 3):
            raise ValueError("bad trellis tail dim %d (not 256*K/16, K = 1..8 or 1.5..3.5)" % words)
        return bits, frac

    # ---- pure PyTorch: a 64K fp16 LUT per codebook, strips of `columns` output columns.

    def _linear_torch(self, x, trellis, suh, svh, codebook, out_features, bias, bits, frac, dtype, shape, rows,
                      inputs):
        stored_in = trellis.shape[0] * TILE
        lut = self._lut(codebook)
        had = self._had

        # activations: scale by suh, zero-pad to whole Hadamard blocks, transform
        pad_in = _round_up(stored_in, HAD_BLOCK) - stored_in
        act = x.new_zeros((rows, stored_in + pad_in), dtype=torch.float32)
        act[:, :inputs] = x.float() * suh[:inputs].float()
        act = (act.reshape(rows, -1, HAD_BLOCK) @ had).reshape(rows, -1)[:, :stored_in].to(dtype)

        # strips of output columns: decode, multiply, transform back, scale by svh, add bias, store in x.dtype
        out = torch.empty((rows, out_features), dtype=dtype, device=self.device)
        for first in range(0, out_features, self.columns):
            count = min(self.columns, trellis.shape[1] * TILE - first)
            what = self._strip(trellis, lut, first, count, bits, frac).to(dtype)
            strip = (act @ what).float()              # fp16 GEMM output, widened, as the encoder always ran it
            last = min(first + count, out_features)
            part = self._had_cols(strip, had)[:, :last - first] * svh[first:last].float()
            if bias is not None:
                part = part + bias[first:last].float()
            out[:, first:last] = part.to(dtype)
            del what, strip, part
        return out.reshape(*shape[:-1], out_features)

    @staticmethod
    def _had_cols(strip, had):
        """H128 over blocks of columns, zero-padding a partial last block."""
        rows, count = strip.shape
        padded = _round_up(count, HAD_BLOCK)
        if padded != count:
            strip = torch.nn.functional.pad(strip, (0, padded - count))
        return strip.reshape(rows, -1, HAD_BLOCK).matmul(had).reshape(rows, padded)

    # ---- HIP path (vision_hip.hip): one kernel launch per input transform, per strip decode and per output
    # transform, with the same arithmetic in the same precision (fp32 Hadamard, fp16 GEMM inputs).

    def _hip_usable(self, x, trellis, suh, svh, bias) -> bool:
        """The kernels read fp16 scales and bias, a contiguous trellis and an input on their own device."""
        return (x.is_cuda and x.device == self.device and trellis.is_cuda and trellis.is_contiguous()
                and suh.dtype == svh.dtype == torch.float16
                and (bias is None or bias.dtype == torch.float16))

    @staticmethod
    def _launch(fn, stream, *args):
        """Call one vision_hip entry point: device pointers first, then ints, the stream handle last."""
        status = fn(*args, stream)
        if status:
            raise RuntimeError("vision HIP kernel %s failed with HIP error %d" % (fn.__name__, status))

    def set_stream(self):
        """Launch on the current PyTorch stream of `device` from now on.  The handle is looked up once here, not
        per kernel; an encoder calls this at the start of every image (QwenVision.encode does)."""
        self._stream = torch.cuda.current_stream(self.device).cuda_stream
        return self._stream

    def _buffers(self, rows, stored_in, count, dtype):
        """Reused work buffers: the transformed input (rows, stored_in) and the fp16 W_hat strip
        (stored_in, count).  Both are consumed before the next linear writes them again; the strip is bounded
        by SCRATCH_ELEMENTS, so a 4608 -> 4608 layer takes two strips instead of a 40.5 MiB buffer."""
        key = (rows, stored_in, dtype)
        if self._acts_key != key:
            self._acts = torch.empty(key[:2], dtype=dtype, device=self.device)
            self._acts_key = key
        need = stored_in * count
        if self._scratch is None or self._scratch.numel() < need:
            self._scratch = torch.empty(need, dtype=torch.float16, device=self.device)
        return self._acts, self._scratch[:need].view(stored_in, count)

    def _linear_hip(self, x, trellis, suh, svh, codebook, out_features, bias, bits, frac, f32):
        """`x` (rows, inputs) contiguous on the device; returns (rows, out_features) in x.dtype."""
        hip = self._hip
        tiles_in, tiles_out, words = trellis.shape
        stored_in, stored_out = tiles_in * TILE, tiles_out * TILE
        rows, inputs = x.shape
        launch, f32i = self._launch, int(f32)
        stream = self._stream if self._stream is not None else self.set_stream()
        out = torch.empty((rows, out_features), dtype=x.dtype, device=self.device)
        x_ptr, out_ptr = x.data_ptr(), out.data_ptr()
        trellis_ptr, svh_ptr = trellis.data_ptr(), svh.data_ptr()
        suh_ptr = suh.data_ptr()
        bias_ptr = 0 if bias is None else bias.data_ptr()
        first = 0
        while first < out_features:
            # up to `columns` per strip, and never more than the scratch allows
            count = min(self.columns, stored_out - first,
                        SCRATCH_ELEMENTS // stored_in // HAD_BLOCK * HAD_BLOCK)
            act, what = self._buffers(rows, stored_in, count, x.dtype)
            launch(hip.had_in, stream, x_ptr, suh_ptr, act.data_ptr(), inputs, stored_in, rows, f32i)
            launch(hip.unpack, stream, trellis_ptr, what.data_ptr(), tiles_in, tiles_out, first // TILE,
                   count // TILE, words // 2, bits, frac, codebook)
            if f32:
                what = what.float()
            # as the PyTorch path: a GEMM in x.dtype (fp16 with fp16 in), widened for the transform
            strip = torch.matmul(act, what)
            launch(hip.had_out, stream, strip.data_ptr(), svh_ptr, bias_ptr, out_ptr, count, first, out_features,
                   count, rows, f32i)
            first += count
        return out
