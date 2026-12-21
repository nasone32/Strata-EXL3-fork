"""CPU-only regression tests for the Mistral 5 Tekken v15 tokenizer.

Run with: .venv/bin/python -m unittest tools.test_tekken_tokenizer -v
The optional real-checkpoint tests only read tekken.json; set STRATA_MISTRAL5_MODEL
to use a different checkout. No model weights or GPU are needed.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import tekken_tokenizer as tt


RANKING = (
    "</s>", "<pad>", "[ARGS]", "<unk>", "[/THINK]",
    "<s>", "[TOOL_CALLS]", "[THINK]", "[INST]", "[/INST]",
)
REQUIRED = ("<unk>", "<s>", "</s>", "<pad>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]")


def reasoning_builder(values=("low", "high", "max"), default="high"):
    return {
        "reasoning_effort": {
            "type": "enum", "accepts_none": True, "default": default, "values": list(values),
        },
        "json_schema": {"type": "json_schema", "accepts_none": False, "default": None},
    }


def make_data(*, ranking=RANKING, extra=(b"he", b"ll", b"hello", b"world"), num_special=14,
              vocab_size=None, builder=None):
    if builder is None:
        builder = reasoning_builder()
    specials = [
        {"rank": rank, "token_str": token, "is_control": token not in ("[THINK]", "[/THINK]")}
        for rank, token in enumerate(ranking)
    ]
    pieces = [bytes([i]) for i in range(256)] + list(extra)
    vocab = [
        {
            "rank": rank,
            "token_bytes": base64.b64encode(piece).decode("ascii"),
            "token_str": piece.decode("latin1"),
        }
        for rank, piece in enumerate(pieces)
    ]
    return {
        "config": {
            "pattern": r"(?s).+",
            "num_vocab_tokens": len(vocab),
            "default_vocab_size": len(vocab) + num_special if vocab_size is None else vocab_size,
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": specials,
        "model_settings_builder": builder,
    }


@unittest.skipIf(tt._regex_mod is None, "Tekken requires the regex package")
class SyntheticTekkenTests(unittest.TestCase):
    def setUp(self):
        self.tok = tt.TekkenTokenizer(make_data())

    def test_required_special_tokens_use_strings_not_numeric_fallbacks(self):
        expected = {
            "</s>": 0, "<pad>": 1, "[ARGS]": 2, "<unk>": 3, "[/THINK]": 4,
            "<s>": 5, "[TOOL_CALLS]": 6, "[THINK]": 7,
        }
        self.assertEqual(self.tok.special_str_to_id, {**expected, "[INST]": 8, "[/INST]": 9,
                                                              **{f"<SPECIAL_{i}>": i for i in range(10, 14)}})
        self.assertEqual(self.tok.eos_token_id, expected["</s>"])
        self.assertEqual(self.tok.pad_token_id, expected["<pad>"])
        self.assertEqual(self.tok.args_id, expected["[ARGS]"])
        self.assertEqual(self.tok.unk_token_id, expected["<unk>"])
        self.assertEqual(self.tok.think_close_id, expected["[/THINK]"])
        self.assertEqual(self.tok.bos_token_id, expected["<s>"])
        self.assertEqual(self.tok.tool_calls_id, expected["[TOOL_CALLS]"])
        self.assertEqual(self.tok.think_open_id, expected["[THINK]"])
        self.assertEqual(self.tok.token_bytes(self.tok.think_open_id), b"")
        self.assertEqual(self.tok.token_bytes(self.tok.think_close_id), b"</think>")
        self.assertEqual(self.tok.token_bytes(self.tok.tool_calls_id), b"[TOOL_CALLS]")
        self.assertEqual(self.tok.token_bytes(self.tok.args_id), b"[ARGS]")
        self.assertEqual(self.tok.encode("<think>", parse_special=False), [self.tok.think_open_id])
        self.assertEqual(self.tok.encode("</think>", parse_special=False), [self.tok.think_close_id])

    def test_every_missing_required_special_token_is_an_error(self):
        for token in REQUIRED:
            with self.subTest(token=token):
                ranking = tuple(t for t in RANKING if t != token)
                with self.assertRaisesRegex(ValueError, "missing required special token"):
                    tt.TekkenTokenizer(make_data(ranking=ranking))

    def test_short_special_list_gets_upstream_control_fillers(self):
        self.assertEqual(self.tok.num_special_tokens, 14)
        self.assertEqual(len(self.tok.special_id_to_str), 14)
        for rank in range(10, 14):
            self.assertEqual(self.tok.special_id_to_str[rank], f"<SPECIAL_{rank}>")
            self.assertIn(rank, self.tok.control_ids)
            self.assertEqual(self.tok.token_types[rank], 3)
        self.assertEqual(self.tok.encode("<SPECIAL_12>", parse_special=True), [12])
        self.assertEqual(self.tok.encode("<SPECIAL_12>", parse_special=False),
                         self.tok._encode_plain("<SPECIAL_12>"))

    def test_out_of_order_special_entries_keep_their_declared_ranks(self):
        data = make_data()
        data["special_tokens"].reverse()
        tok = tt.TekkenTokenizer(data)
        self.assertEqual(tok.special_str_to_id, self.tok.special_str_to_id)
        self.assertEqual(tok.think_open_id, self.tok.think_open_id)
        self.assertEqual(tok.think_close_id, self.tok.think_close_id)
        self.assertEqual(tok.encode("[THINK]", parse_special=False), [tok.think_open_id])

    def test_vocab_truncation_and_byte_fallback_match_upstream(self):
        full = self.tok
        self.assertEqual(full.encode("hello"), [full.num_special_tokens + 258])
        truncated = tt.TekkenTokenizer(make_data(vocab_size=14 + 256))
        self.assertEqual(len(truncated.rank_to_bytes), 256)
        self.assertEqual(len(truncated.tokens), 14 + 256)
        self.assertEqual(truncated.encode("hello"), [14 + ord(c) for c in "hello"])
        with self.assertRaises(ValueError):
            truncated.token_bytes(14 + 256)

    def test_bpe_uses_lowest_rank_then_byte_fallback(self):
        self.assertEqual(self.tok.encode("hell"), [14 + 256, 14 + 257])
        self.assertEqual(tt._bpe_merge_bytes(b"?", self.tok.bytes_to_rank), [ord("?")])

    def test_parse_special_false_keeps_only_noncontrol_tokens_active(self):
        text = "[INST][THINK]x[/THINK][/INST]<think>y</think>"
        plain = self.tok._encode_plain
        open_id, close_id = self.tok.think_open_id, self.tok.think_close_id
        expected_false = (plain("[INST]") + [open_id] + plain("x") + [close_id]
                          + plain("[/INST]") + [open_id] + plain("y") + [close_id])
        expected_true = ([self.tok.special_str_to_id["[INST]"], open_id] + plain("x") + [close_id]
                         + [self.tok.special_str_to_id["[/INST]"], open_id] + plain("y") + [close_id])
        self.assertEqual(self.tok.encode(text, parse_special=False), expected_false)
        self.assertEqual(self.tok.encode(text, parse_special=True), expected_true)

    def test_plain_spans_do_not_enable_control_parsing(self):
        text = "[INST]x[INST]"
        self.assertEqual(self.tok.encode(text, parse_special=False, plain=[(0, len("[INST]"))]),
                         self.tok._encode_plain(text))

    def test_nested_and_overlapping_plain_spans_keep_the_furthest_end(self):
        text = "[THINK]a[/THINK]b[THINK]c[/THINK]"
        spans = [(1, 2), (0, len(text))]
        self.assertEqual(self.tok.encode(text, parse_special=True, plain=spans), self.tok._encode_plain(text))

    def test_plain_round_trip_corpus(self):
        for text in ("hello", "Hello, world!", "café 🦊 日本語", "nul\x00and\nnewline",
                     "[INST]literal[/INST]", "e\u0301\u0301 combining", "1234567890"):
            with self.subTest(text=text):
                ids = self.tok.encode(text, parse_special=False)
                self.assertEqual(self.tok.decode(ids, skip_special_tokens=False), text)

    def test_invalid_ranks_sizes_and_ids_are_rejected(self):
        cases = []
        data = make_data()
        data["vocab"][256]["rank"] = 257
        cases.append(data)
        data = make_data()
        data["special_tokens"][0]["rank"] = 1
        cases.append(data)
        data = make_data()
        data["config"]["default_vocab_size"] += 1
        cases.append(data)
        data = make_data(vocab_size=14 + 255)
        cases.append(data)
        data = make_data()
        data["vocab"][0]["token_bytes"] = base64.b64encode(b"\x01").decode("ascii")
        cases.append(data)
        for case, data in enumerate(cases):
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    tt.TekkenTokenizer(data)
        for token_id in (-1, self.tok.vocab_size, self.tok.vocab_size + 100):
            with self.subTest(token_id=token_id), self.assertRaises(ValueError):
                self.tok.token_bytes(token_id)

    def test_model_settings_builder_drives_effort_validation(self):
        builder = reasoning_builder()
        self.assertEqual(self.tok.model_settings_builder, builder)
        self.assertEqual(self.tok.reasoning_effort_values, ("low", "high", "max"))
        self.assertEqual(self.tok.default_reasoning_effort, "high")
        self.assertEqual(self.tok.resolve_reasoning_effort(), "high")
        self.assertEqual(self.tok.resolve_reasoning_effort(""), "high")
        for effort in ("low", "high", "max"):
            self.assertEqual(self.tok.resolve_reasoning_effort(effort), effort)
        for effort in ("medium", "xhigh", "ultra"):
            with self.subTest(effort=effort), self.assertRaises(ValueError):
                self.tok.resolve_reasoning_effort(effort)

        minimal_builder = {"reasoning_effort": {"values": ["low", "max"], "default": "max"}}
        custom = tt.TekkenTokenizer(make_data(builder=minimal_builder))
        self.assertEqual(custom.resolve_reasoning_effort(), "max")
        with self.assertRaises(ValueError):
            custom.resolve_reasoning_effort("high")
        absent = tt.TekkenTokenizer(make_data(builder={}))
        with self.assertRaises(ValueError):
            absent.resolve_reasoning_effort()

    def test_invalid_model_settings_builder_is_rejected(self):
        for builder in ([], {"reasoning_effort": []}, reasoning_builder(("low", "low"), "low"),
                        reasoning_builder(("low", "high"), "max")):
            with self.subTest(builder=builder), self.assertRaises(ValueError):
                tt.TekkenTokenizer(make_data(builder=builder))


REAL_MODEL = Path(os.environ.get(
    "STRATA_MISTRAL5_MODEL",
    "./models/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw",
))


@unittest.skipUnless((REAL_MODEL / "tekken.json").is_file(), "real Mistral 5 tekken.json not available")
@unittest.skipIf(tt._regex_mod is None, "Tekken requires the regex package")
class RealTekkenVectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tt.TekkenTokenizer.from_dir(REAL_MODEL)

    def test_checkpoint_layout_and_settings_are_preserved(self):
        self.assertEqual(self.tok.think_open_id, self.tok.special_str_to_id["[THINK]"])
        self.assertEqual(self.tok.think_close_id, self.tok.special_str_to_id["[/THINK]"])
        self.assertEqual((self.tok.think_open_id, self.tok.think_close_id), (34, 35))
        self.assertEqual(self.tok.reasoning_effort_values, ("low", "high", "max"))
        self.assertEqual(self.tok.default_reasoning_effort, "high")

    def test_read_only_plain_text_vectors_and_round_trip(self):
        vectors = {
            "hello world": [35909, 7451],
            "Hello, world!": [21424, 1044, 7451, 1033],
            "café 🦊 日本語": [2352, 61989, 14809, 1166, 1138, 72127, 54456],
            "1234567890": [1049, 16557, 28299, 22756],
            '{"reasoning_effort": "high"}': [3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665],
            '{"reasoning_effort": "max"}': [3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665],
        }
        for text, expected in vectors.items():
            with self.subTest(text=text):
                ids = self.tok.encode(text, parse_special=False)
                self.assertEqual(ids, expected)
                self.assertEqual(self.tok.decode(ids, skip_special_tokens=False), text)

    def test_read_only_control_and_think_vectors(self):
        inst = "[INST]hello[/INST]"
        self.assertEqual(self.tok.encode(inst, parse_special=False),
                         [1091, 213975, 1093, 35909, 40002, 213975, 1093])
        self.assertEqual(self.tok.encode(inst, parse_special=True), [3, 35909, 4])
        for text in ("[THINK]reason[/THINK]answer", "<think>reason</think>answer"):
            with self.subTest(text=text):
                expected = [34, 69242, 35, 29916]
                self.assertEqual(self.tok.encode(text, parse_special=False), expected)
                self.assertEqual(self.tok.encode(text, parse_special=True), expected)
                self.assertEqual(self.tok.decode(expected, skip_special_tokens=False), "reason</think>answer")


if __name__ == "__main__":
    unittest.main()
