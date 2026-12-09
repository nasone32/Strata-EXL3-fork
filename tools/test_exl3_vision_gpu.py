"""Check the packed vision projection math without requiring a GPU or model files, and the HIP kernels with one."""
import os
import unittest

import numpy as np

from exl3.codebook import CB_3INST, CB_MCG, CB_MUL1, codebook_lut
from exl3.reconstruct import decode_weight_hat, tile_perm_inv, weight_from_what
from exl3.vision import image_size, warmup_image_size

try:
    import torch
except ImportError:
    torch = None

try:
    from exl3.vision_gpu import PackedVisionOps, SCRATCH_ELEMENTS
except ImportError:                                    # no PyTorch
    PackedVisionOps = None


class VisionWarmup(unittest.TestCase):
    def test_workspace_covers_non_square_token_cap(self):
        size = warmup_image_size(32, 128)
        width, height = image_size(max(size), max(size), 32, 1, 128)
        self.assertEqual((width // 32) * (height // 32), 121)
        self.assertEqual(image_size(512, 256, 32, 1, 128), (512, 256))
        self.assertGreaterEqual((size[0] // 32) * (size[1] // 32), 128)
        self.assertEqual(warmup_image_size(32, 1024), (1024, 1024))


def _decode_weight_hat(words, codebook, bits, frac):
    """decode_weight_hat for integer and half-integer rates (the numpy one takes integer rates only):
    window v is the 16 bits ending at exl3.cpp's window_end(v), read with the 64-bit funnel shift."""
    tiles, words_per_tile = words.shape[0] * words.shape[1], words.shape[2]
    if not frac:
        return decode_weight_hat(words, codebook)
    p32 = np.ascontiguousarray(words).view(np.uint32).reshape(tiles, words_per_tile // 2)
    v, m = np.arange(256), np.arange(256) % 16
    end = (v // 16) * (16 * bits + 8) + bits * (m + 1) + (m + 1) // 2 + 256 * bits + 128
    b0 = end - 16 + words_per_tile * 16
    ring = p32.shape[1]
    low = (p32[:, ((b0 + 15) >> 5) % ring].astype(np.int64) >> (31 - ((b0 + 15) & 31))) & 0xFFFF
    high = p32[:, (b0 >> 5) % ring].astype(np.int64) << (1 + ((b0 + 15) & 31))
    values = codebook_lut(codebook)[((low | high) & 0xFFFF).astype(np.uint32)]
    rows, cols = words.shape[0], words.shape[1]
    tiles_ = values[:, tile_perm_inv()].reshape(tiles, 16, 16)
    return tiles_.reshape(rows, cols, 16, 16).transpose(0, 2, 1, 3).reshape(rows * 16, cols * 16)


def _case(rng, codebook, bits, frac, inputs=240, out_features=368):
    """One packed linear with a random trellis, a padded input (256 stored) and padded outputs (384 stored)."""
    words = rng.integers(0, 65536, size=(16, 24, 16 * bits + 8 * frac), dtype=np.uint16).view(np.int16)
    x = rng.normal(size=(3, inputs)).astype(np.float32)
    suh = rng.uniform(0.1, 0.4, size=256).astype(np.float16)
    svh = rng.uniform(0.1, 0.4, size=384).astype(np.float16)
    bias = rng.normal(size=out_features).astype(np.float16)
    weight = weight_from_what(_decode_weight_hat(words, codebook, bits, frac), suh, svh)
    expected = x @ weight[:inputs, :out_features] + bias
    return [torch.from_numpy(a) for a in (x, words, suh, svh, bias)], expected


def _check(test, actual, expected, dtype):
    """HIP and PyTorch paths may differ from the fp32 reference by fp16 GEMM/Hadamard rounding only."""
    scale = float(np.abs(expected).max())
    tolerance = 1e-2 if dtype == torch.float16 else 1e-4            # relative to the largest output
    np.testing.assert_allclose(actual.numpy(), expected, atol=scale * tolerance, rtol=tolerance)


@unittest.skipIf(torch is None, "packed vision requires PyTorch")
class PackedVision(unittest.TestCase):
    """The pure-PyTorch path (64K LUT) against the numpy reference, for every codebook and rate."""

    def _ops(self, columns=128):
        ops = PackedVisionOps("cpu", columns=columns)
        self.assertIsNone(ops._hip)
        return ops

    def test_strip_decode_matches_dense_with_padding_and_bias(self):
        rng = np.random.default_rng(42)
        ops = self._ops()
        for bits in (6, 8):
            with self.subTest(bits=bits):
                tensors, expected = _case(rng, CB_MUL1, bits, 0)
                _check(self, ops.linear(*tensors[:4], CB_MUL1, 368, bias=tensors[4]), expected, torch.float32)

    def test_codebooks_bitrates_and_dtypes(self):
        rng = np.random.default_rng(7)
        for codebook in (CB_3INST, CB_MCG, CB_MUL1):
            for bits, frac in ((6, 0), (8, 0), (2, 1)):             # 2.5 bpw: 40 words per tile
                for dtype in (torch.float16, torch.float32):
                    with self.subTest(codebook=codebook, bits=bits, frac=frac, dtype=dtype):
                        tensors, expected = _case(rng, codebook, bits, frac)
                        x = tensors[0].to(dtype)
                        actual = self._ops().linear(x, *tensors[1:4], codebook, 368, bias=tensors[4])
                        self.assertEqual(actual.dtype, dtype)
                        _check(self, actual, expected, dtype)

    def test_wide_strips_and_3d_input_match_narrow_strips(self):
        """Leading dims are kept, and a strip width is only a blocking choice: 384 is one strip, 4608 wider than
        the layer.  Strip widths select different GEMM kernels, so allow fp32 rounding (a misplaced column
        would be off by the size of the outputs)."""
        rng = np.random.default_rng(11)
        tensors, _ = _case(rng, CB_MUL1, 8, 0)
        x = tensors[0].reshape(1, 3, 240)
        narrow = self._ops(columns=128).linear(x, *tensors[1:4], CB_MUL1, 368, bias=tensors[4])
        for columns in (256, 384, 4608):
            wide = self._ops(columns=columns).linear(x, *tensors[1:4], CB_MUL1, 368, bias=tensors[4])
            self.assertEqual(wide.shape, (1, 3, 368))
            _check(self, wide.reshape(3, 368), narrow.reshape(3, 368).numpy(), torch.float32)

    def test_rejects_bad_shapes(self):
        rng = np.random.default_rng(3)
        tensors, _ = _case(rng, CB_MUL1, 8, 0)
        ops = self._ops()
        with self.assertRaisesRegex(ValueError, "out_features"):
            ops.linear(*tensors[:4], CB_MUL1, 400)
        with self.assertRaisesRegex(ValueError, "bad trellis tail"):
            ops.linear(tensors[0], torch.zeros(16, 24, 17, dtype=torch.int16), tensors[2], tensors[3],
                       CB_MUL1, 368)
        with self.assertRaisesRegex(TypeError, "float16 or float32"):
            ops.linear(tensors[0].to(torch.bfloat16), *tensors[1:4], CB_MUL1, 368)
        with self.assertRaisesRegex(ValueError, "inputs"):
            ops.linear(torch.zeros(3, 512), *tensors[1:4], CB_MUL1, 368)


def _hip_ops():
    """PackedVisionOps on the first HIP GPU with its compiled kernels, or (None, why not)."""
    if not torch.cuda.is_available() or os.environ.get("STRATA_VISION_HIP") == "0":
        return None, "no CUDA device or STRATA_VISION_HIP=0"
    ops = PackedVisionOps("cuda:0")
    if ops._hip is None:
        return None, "no HIP compiler or kernel library for this GPU"
    return ops, None



@unittest.skipIf(torch is None, "packed vision requires PyTorch")
class PackedVisionHip(unittest.TestCase):
    """The compiled vision_hip.hip kernels (procedural decode, fused Hadamard) against the CPU reference."""

    def setUp(self):
        self.ops, why = _hip_ops()
        if self.ops is None:
            self.skipTest("HIP kernels not built: " + why)

    def test_procedural_decode_matches_lut_reference(self):
        rng = np.random.default_rng(5)
        reference = PackedVisionOps("cpu", columns=128)            # the LUT path is the reference
        worst = 0.0
        for codebook in (CB_3INST, CB_MCG, CB_MUL1):
            for bits, frac in ((6, 0), (8, 0), (2, 1)):
                for dtype in (torch.float16, torch.float32):
                    with self.subTest(codebook=codebook, bits=bits, frac=frac, dtype=dtype):
                        tensors, expected = _case(rng, codebook, bits, frac)
                        gpu = [t.to("cuda:0") for t in tensors[:4]]
                        gpu[0] = gpu[0].to(dtype)
                        actual = self.ops.linear(gpu[0], *gpu[1:4], codebook, 368, bias=tensors[4].cuda())
                        self.assertEqual(actual.dtype, dtype)
                        _check(self, actual.cpu(), expected, dtype)
                        lut = reference.linear(tensors[0].to(dtype), *tensors[1:4], codebook, 368,
                                               bias=tensors[4]).numpy()
                        # against the LUT path itself: one fp16 GEMM rounding, 1e-5 in fp32
                        gap = float(np.abs(actual.cpu().numpy() - lut).max()) / float(np.abs(lut).max())
                        limit = 1e-2 if dtype == torch.float16 else 1e-5
                        self.assertLess(gap, limit, "HIP vs LUT relative gap %.2e" % gap)
                        worst = max(worst, gap)
        print("\n    HIP vs LUT path, worst relative gap over 18 cases: %.2e" % worst, end="")

    def test_two_strips_cover_a_layer_wider_than_the_scratch(self):
        """The merger's 4608 -> 4608 layer needs two strips of 2304: every output column is written once, in
        order, and equals the LUT path's."""
        rng = np.random.default_rng(9)
        words = rng.integers(0, 65536, size=(288, 288, 96), dtype=np.uint16).view(np.int16)
        suh = rng.uniform(0.1, 0.4, size=4608).astype(np.float16)
        svh = rng.uniform(0.1, 0.4, size=4608).astype(np.float16)
        bias = rng.normal(size=4608).astype(np.float16)
        x = torch.from_numpy(rng.normal(size=(3, 4608)).astype(np.float32)).to(torch.float16).cuda()
        trellis, suh, svh, bias = (torch.from_numpy(a).cuda() for a in (words, suh, svh, bias))
        self.assertGreater(4608 * 4608, SCRATCH_ELEMENTS)
        actual = self.ops.linear(x, trellis, suh, svh, CB_MUL1, 4608, bias=bias)
        narrow = PackedVisionOps("cuda:0", columns=128)
        narrow._hip = None
        expected = narrow.linear(x, trellis, suh, svh, CB_MUL1, 4608, bias=bias)
        self.assertEqual(actual.shape, (3, 4608))
        np.testing.assert_allclose(actual.cpu().numpy(), expected.cpu().numpy(),
                                   atol=float(expected.float().abs().max()) * 1e-2, rtol=1e-2)
        # the two halves come from different strips: corrupt the second half's tile columns only
        broken = trellis.clone()
        broken[:, 144:] = 0
        changed = self.ops.linear(x, broken, suh, svh, CB_MUL1, 4608, bias=bias)
        self.assertFalse(torch.equal(changed[:, 2304:], actual[:, 2304:]))
        self.assertTrue(torch.equal(changed[:, :2304], actual[:, :2304]))

    def test_padded_layer_shapes(self):
        """The real tower's shapes: 1152 -> 4304 of 4352 (fc1), 4352 -> 1152 (fc2), both rows counts."""
        rng = np.random.default_rng(13)
        for rows in (84, 1024):
            for tiles_in, tiles_out, out_features in ((72, 72, 1152), (72, 272, 4304), (272, 72, 1152)):
                with self.subTest(rows=rows, shape=(tiles_in, tiles_out)):
                    words = torch.randint(-32768, 32768, (tiles_in, tiles_out, 96), dtype=torch.int16).cuda()
                    x = torch.randn(rows, tiles_in * 16, device="cuda", dtype=torch.float16)
                    suh = torch.randn(tiles_in * 16, device="cuda", dtype=torch.float16)
                    svh = torch.rand(tiles_out * 16, device="cuda", dtype=torch.float16) + 0.5
                    bias = torch.randn(out_features, device="cuda", dtype=torch.float16)
                    actual = self.ops.linear(x, words, suh, svh, CB_MUL1, out_features, bias=bias)
                    # reference: decode on the GPU with the LUT path in narrow strips
                    narrow = PackedVisionOps("cuda:0", columns=128)
                    narrow._hip = None
                    expected = narrow.linear(x, words, suh, svh, CB_MUL1, out_features, bias=bias)
                    self.assertEqual(actual.shape, (rows, out_features))
                    gap = float((actual.float() - expected.float()).abs().max() / expected.float().abs().max())
                    self.assertLess(gap, 1e-2)

    def test_work_buffers_are_reused_and_bounded(self):
        """The transformed input and the fp16 strip are allocated for the largest shape seen and kept."""
        rng = np.random.default_rng(17)
        tensors, _ = _case(rng, CB_MUL1, 8, 0)
        x = tensors[0].cuda().to(torch.float16)
        gpu = [t.cuda() for t in tensors[1:4]]
        self.ops.linear(x, *gpu, CB_MUL1, 368)
        acts, scratch = self.ops._acts, self.ops._scratch
        self.assertEqual(tuple(acts.shape), (3, 256))              # rows x stored_in
        for _ in range(5):
            self.ops.linear(x, *gpu, CB_MUL1, 368)
        self.assertIs(self.ops._acts, acts)
        self.assertIs(self.ops._scratch, scratch)
        self.assertEqual(scratch.numel(), 256 * 384)              # stored_in x strip columns
        # a 4608-wide layer grows the strip to its bound (20.3 MiB) and no further
        big = torch.randint(-32768, 32767, (288, 288, 96), dtype=torch.int16).cuda()
        ones = torch.ones(4608, device="cuda", dtype=torch.float16)
        self.ops.linear(torch.zeros(2, 4608, device="cuda", dtype=torch.float16), big, ones, ones, CB_MUL1, 4608)
        self.assertEqual(self.ops._scratch.numel(), SCRATCH_ELEMENTS)
        self.assertLess(self.ops._scratch.numel() * 2, 21 * 1024 ** 2)
        # a kernel error is reported, not ignored
        real = self.ops._hip.unpack
        try:
            self.ops._hip.unpack = lambda *a: 999
            with self.assertRaisesRegex(RuntimeError, "HIP error 999"):
                self.ops.linear(x, *gpu, CB_MUL1, 368)
        finally:
            self.ops._hip.unpack = real


if __name__ == "__main__":
    unittest.main()
