"""Check the packed vision projection math without requiring a GPU or model files."""
import unittest

import numpy as np

from exl3.codebook import CB_MUL1
from exl3.reconstruct import decode_weight_hat, weight_from_what
from exl3.vision import image_size, warmup_image_size

try:
    import torch
except ImportError:
    torch = None


class VisionWarmup(unittest.TestCase):
    def test_workspace_covers_non_square_token_cap(self):
        size = warmup_image_size(32, 128)
        width, height = image_size(max(size), max(size), 32, 1, 128)
        self.assertEqual((width // 32) * (height // 32), 121)
        self.assertEqual(image_size(512, 256, 32, 1, 128), (512, 256))
        self.assertGreaterEqual((size[0] // 32) * (size[1] // 32), 128)
        self.assertEqual(warmup_image_size(32, 1024), (1024, 1024))


@unittest.skipIf(torch is None, "packed vision requires PyTorch")
class PackedVision(unittest.TestCase):
    def test_strip_decode_matches_dense_with_padding_and_bias(self):
        from exl3.vision_gpu import PackedVisionOps

        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 240)).astype(np.float32)
        suh = rng.uniform(0.1, 0.4, size=256).astype(np.float16)
        svh = rng.uniform(0.1, 0.4, size=384).astype(np.float16)
        bias = rng.normal(size=368).astype(np.float16)
        # Exercise multiple strips as well as padded input and output.
        ops = PackedVisionOps("cpu", columns=128)
        tx, tsuh, tsvh, tbias = map(torch.from_numpy, (x, suh, svh, bias))
        for bits in (6, 8):
            with self.subTest(bits=bits):
                words = rng.integers(0, 65536, size=(16, 24, 16 * bits), dtype=np.uint16).view(np.int16)
                weight = weight_from_what(decode_weight_hat(words, CB_MUL1), suh, svh)
                expected = x @ weight[:240, :368] + bias
                actual = ops.linear(tx, torch.from_numpy(words), tsuh, tsvh, CB_MUL1, 368, bias=tbias)
                np.testing.assert_allclose(actual.numpy(), expected, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
