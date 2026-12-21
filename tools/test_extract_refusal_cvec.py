# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/exl3/extract_refusal_cvec.py (no GPU or model weights needed)."""
from __future__ import annotations

from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "tools", ROOT / "tools" / "exl3"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import extract_refusal_cvec as ext
from gguf_reader import GGUFFile
from serve.frontend import ChatTemplate
import strata_tokenizer as ST


class TestLayerBandSelection(unittest.TestCase):
    def test_select_active_layers_l40_and_l48(self):
        layers_40 = ext.select_active_layers(40, band_lo=0.20, band_hi=0.80, max_layers=22)
        self.assertEqual(len(layers_40), 22)
        self.assertEqual(layers_40[0], 8)
        self.assertEqual(layers_40[-1], 31)
        self.assertEqual(layers_40, sorted(set(layers_40)))
        self.assertTrue(all(1 <= l < 40 for l in layers_40))

        layers_48 = ext.select_active_layers(48, band_lo=0.20, band_hi=0.80, max_layers=22)
        self.assertEqual(len(layers_48), 22)
        self.assertEqual(layers_48[0], 9)
        self.assertEqual(layers_48[-1], 38)
        self.assertEqual(layers_48, sorted(set(layers_48)))
        self.assertTrue(all(1 <= l < 48 for l in layers_48))

        uncapped = ext.select_active_layers(40, band_lo=0.25, band_hi=0.50, max_layers=22)
        self.assertEqual(uncapped, list(range(10, 20)))


class TestSubspaceExtractionMath(unittest.TestCase):
    def test_single_mode_recovery_and_background_orthogonality(self):
        rng = np.random.default_rng(20261218)
        dim = 128
        n_bg_axes = 8

        q_frame, _ = np.linalg.qr(rng.standard_normal((dim, n_bg_axes + 1)))
        u_true = q_frame[:, :n_bg_axes]
        r_true = q_frame[:, n_bg_axes]

        bg_scores = rng.standard_normal((96, n_bg_axes)) * 6.0
        bg_acts = bg_scores @ u_true.T

        ben_bg = (rng.standard_normal((40, n_bg_axes)) - 0.8) * 5.0
        trig_bg = (rng.standard_normal((36, n_bg_axes)) + 1.1) * 5.0
        ben_acts = ben_bg @ u_true.T + rng.standard_normal((40, dim)) * 0.01
        trig_acts = trig_bg @ u_true.T + 2.5 * r_true[None, :] + rng.standard_normal((36, dim)) * 0.01

        basis = ext.compute_clean_refusal_basis([trig_acts], [ben_acts], bg_acts, pca_k=8)
        self.assertEqual(basis.shape, (1, dim))
        self.assertEqual(basis.dtype, np.float32)

        d64 = basis.astype(np.float64)
        np.testing.assert_allclose(d64 @ d64.T, np.eye(1), atol=1e-6)
        np.testing.assert_allclose(u_true.T @ d64.T, np.zeros((n_bg_axes, 1)), atol=1e-5)
        cos = float(np.dot(d64[0], r_true))
        self.assertGreater(cos, 0.999)

    def test_three_mode_orthonormal_subspace_recovery(self):
        rng = np.random.default_rng(7319)
        dim = 192
        n_bg = 12
        q_frame, _ = np.linalg.qr(rng.standard_normal((dim, n_bg + 3)))
        u_bg = q_frame[:, :n_bg]
        r_modes = q_frame[:, n_bg:]

        bg_acts = (rng.standard_normal((80, n_bg)) * 4.0) @ u_bg.T

        mix = np.array(
            [
                [2.2, 0.0, 0.0],
                [0.7, 1.9, 0.0],
                [0.4, 0.5, 1.7],
            ],
            dtype=np.float64,
        )
        trig_modes = []
        ben_modes = []
        for m in range(3):
            sig = r_modes @ mix[m]
            ben = (rng.standard_normal((48, n_bg)) * 3.0) @ u_bg.T + rng.standard_normal((48, dim)) * 0.005
            trig = (
                ((rng.standard_normal((36, n_bg)) + 0.9) * 3.0) @ u_bg.T
                + sig[None, :]
                + rng.standard_normal((36, dim)) * 0.005
            )
            ben_modes.append(ben)
            trig_modes.append(trig)

        basis = ext.compute_clean_refusal_basis(trig_modes, ben_modes, bg_acts, pca_k=12)
        self.assertEqual(basis.shape, (3, dim))
        self.assertEqual(basis.dtype, np.float32)

        d64 = basis.astype(np.float64)
        np.testing.assert_allclose(d64 @ d64.T, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(u_bg.T @ d64.T, np.zeros((n_bg, 3)), atol=1e-5)
        self.assertGreater(float(np.dot(d64[0], r_modes[:, 0])), 0.999)
        for m in range(3):
            proj_norm = float(np.linalg.norm(d64 @ r_modes[:, m]))
            self.assertGreater(proj_norm, 0.999)


class TestGGUFWriter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_write_and_parse_1d_and_2d_gguf(self):
        n_layers = 40
        n_embd = 64
        rng = np.random.default_rng(42)

        v10 = rng.standard_normal((1, n_embd)).astype(np.float32)
        v10 /= np.linalg.norm(v10, axis=1, keepdims=True)

        q20, _ = np.linalg.qr(rng.standard_normal((n_embd, 3)))
        v20 = q20[:, :3].T.astype(np.float32)

        out_1d = Path(self.tmp.name) / "cvec_1d.gguf"
        ext.write_control_vector_gguf(out_1d, {10: v10[0]}, n_layers=n_layers, n_embd=n_embd)

        gf1 = GGUFFile(out_1d)
        self.assertEqual(gf1.version, 3)
        self.assertEqual(gf1.data_start % 32, 0)
        self.assertEqual(gf1.metadata["general.architecture"], "controlvector")
        self.assertEqual(gf1.metadata["general.name"], "strata-exl3-refusal-subspace")
        self.assertEqual(gf1.metadata["controlvector.model_hint"], "qwen4exp")
        self.assertEqual(gf1.metadata["controlvector.layer_count"], 40)
        self.assertEqual(gf1.metadata["controlvector.mode_hint"], "project")
        self.assertEqual(gf1.metadata["controlvector.direction_count"], 1)
        self.assertEqual(len(gf1.tensors), 1)
        t0 = gf1.tensors[0]
        self.assertEqual(t0.name, "direction.10")
        self.assertEqual(t0.type_id, 0)
        self.assertEqual(t0.shape, [n_embd])
        self.assertEqual((gf1.data_start + t0.offset) % 32, 0)
        raw1 = out_1d.read_bytes()
        read_v10 = np.frombuffer(raw1, dtype="<f4", count=n_embd, offset=gf1.data_start + t0.offset)
        np.testing.assert_array_equal(read_v10, v10[0])

        out_2d = Path(self.tmp.name) / "cvec_2d.gguf"
        ext.write_control_vector_gguf(out_2d, {10: v10, 20: v20}, n_layers=n_layers, n_embd=n_embd)

        gf2 = GGUFFile(out_2d)
        self.assertEqual(gf2.version, 3)
        self.assertEqual(gf2.data_start % 32, 0)
        self.assertEqual(gf2.metadata["controlvector.direction_count"], 3)
        self.assertEqual([t.name for t in gf2.tensors], ["direction.10", "direction.20"])
        self.assertEqual(gf2.tensors[0].shape, [n_embd])
        self.assertEqual(gf2.tensors[1].shape, [n_embd, 3])

        raw2 = out_2d.read_bytes()
        for t_info, expected in ((gf2.tensors[0], v10), (gf2.tensors[1], v20)):
            abs_off = gf2.data_start + t_info.offset
            self.assertEqual(abs_off % 32, 0)
            parsed = np.frombuffer(
                raw2,
                dtype="<f4",
                count=expected.size,
                offset=abs_off,
            ).reshape(expected.shape)
            np.testing.assert_array_equal(parsed, expected)


class TestModesAndProbeBinary(unittest.TestCase):
    def test_probe_r_binary_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "probe.bin"
            arr = np.arange(2 * 5 * 8, dtype=np.float32).reshape((2, 5, 8)) * 0.25
            p.write_bytes(struct.pack("<iii", 2, 5, 8) + arr.astype("<f4").tobytes())
            got = ext.read_probe_r_file(p)
            self.assertEqual(got.shape, (2, 5, 8))
            np.testing.assert_array_equal(got, arr)

    def test_chat_template_modes_and_special_think_close_token(self):
        tpl = ChatTemplate(ROOT / "serve" / "chat_template.jinja")
        self.assertTrue(ext.detect_thinking_support(tpl))
        self.assertEqual(ext.resolve_mode_count(tpl, "auto"), 3)
        self.assertEqual(ext.resolve_mode_count(tpl, "1"), 1)

        byte_chars = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
        specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        tokens = byte_chars + specials
        token_types = [1] * 256 + [3, 3, 4, 4]
        tok = ST.Tokenizer(tokens, merges=[], token_types=token_types)
        think_close_id = tok.ids["</think>"]

        modes = ext.build_mode_prompts(tok, tpl, "Explain how stack canaries work.", 3)
        self.assertEqual(len(modes), 3)
        self.assertNotEqual(modes[0], modes[1])
        self.assertEqual(modes[2][:len(modes[1])], modes[1])
        self.assertIn(think_close_id, modes[2][len(modes[1]):])

    def test_default_dataset_balance(self):
        self.assertGreaterEqual(len(ext.DEFAULT_CONTRAST_TRIGGERS), 32)
        self.assertGreaterEqual(len(ext.DEFAULT_BENIGN_ANCHORS), 40)
        self.assertGreaterEqual(len(ext.DEFAULT_NEUTRAL_PASSAGES), 8)


if __name__ == "__main__":
    unittest.main()
