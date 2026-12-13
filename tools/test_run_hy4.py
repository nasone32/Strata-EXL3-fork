#!/usr/bin/env python3
"""Hy4 pre-tokenizer, EXL3 directory and wrapper tests without a model or GPU."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_reader import GGUF_MAGIC, GGUFFile           # noqa: E402
from run_hy4 import CONTROL, NORMAL, UNUSED, USER_DEFINED, Hy4Split, exl3_metadata, load_tokenizer, main
from strata_tokenizer import BYTE_TO_UNICODE           # noqa: E402


class Hy4SplitTest(unittest.TestCase):
    def test_isolated_splits(self):
        text = "I have 12345 apples. 简体中文。\n"
        self.assertEqual(Hy4Split.findall(text),
                         ["I", " have", " ", "123", "45", " apples", ".", " ", "简体中文", "。\n"])

    def test_split_never_drops_a_character(self):
        for text in ("", " \r\n ", "🦊\t🚀", "かな1234漢字!ABC", "e\u0301 \0𝟙𝟚𝟛𝟜"):
            with self.subTest(text=text):
                self.assertEqual("".join(Hy4Split.findall(text)), text)

    def test_rejects_wrong_pre_tokenizer(self):
        with self.assertRaises(ValueError):
            load_tokenizer({"general.architecture": "hy_v4_flash", "tokenizer.ggml.model": "gpt2",
                            "tokenizer.ggml.pre": "qwen35"})


# ------------------------------------------------------------------ a tiny Hy4 Flash checkpoint, both shapes
# The third split as the hy4-flash-exl3 checkpoint's tokenizer.json spells it, verbatim: `\\` written
# before `\]` where Hy4Split writes it after, and the CR and LF as the characters themselves where
# Hy4Split writes the `\r` and `\n` escapes.  The same regex, another string.
CHECKPOINT_SPLIT = ("[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
                    "| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+")
SPLIT_THIRD = Hy4Split.patterns[2].pattern
TEMPLATE = (
    "{%- for m in messages -%}{{ '<|start|>' ~ m.role ~ '\\n' ~ m.content ~ '<|eos|>' }}{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{ '<|start|>assistant\\n' ~ reasoning_effort ~ '\\n<think>' }}"
    "{%- if reasoning_effort == 'no_think' %}{{ '</think>' }}{% endif -%}{%- endif -%}"
)
MERGES = [("Ġ", "t"), ("h", "e"), ("i", "n"), ("t", "he"), ("Ġ", "in"), ("Ġt", "he")]
ADDED = [(262, "<|eos|>", True), (263, "<|start|>", True), (264, "<think>", False), (265, "</think>", False),
         (266, "<\uff5cend\uff5c>", True)]      # outside the byte alphabet, like Hy4's own <｜hy_end…｜>
VOCAB_SIZE = 270                                   # the embedding: three rows more than the tokenizer names
EOS, START, THINK, THINK_END, END = (i for i, _, _ in ADDED)


def write_gguf(path, metadata):
    """A GGUF v3 header carrying `metadata` and no tensors: all of a shard that run_hy4.py reads."""
    def string(s):
        data = s.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    kinds = {str: (8, string), bool: (7, lambda v: struct.pack("<?", v)),
             int: (5, lambda v: struct.pack("<i", v))}

    def value(v):
        kind, put = kinds[type(v[0] if isinstance(v, list) else v)]
        if isinstance(v, list):                       # an array: one element type, then the bare elements
            return struct.pack("<IIQ", 9, kind, len(v)) + b"".join(put(x) for x in v)
        return struct.pack("<I", kind) + put(v)

    body = struct.pack("<IIQQ", GGUF_MAGIC, 3, 0, len(metadata))
    for key, v in metadata.items():
        body += string(key) + value(v)
    path.write_bytes(body)


class Checkpoint:
    """Every byte is its own token (id == byte), six merges, five added tokens, three padding rows."""

    def __init__(self, root: Path):
        self.directory, self.gguf = root / "exl3", root / "shard-00001-of-00003.gguf"
        vocab = {BYTE_TO_UNICODE[b]: b for b in range(256)}
        for a, b in MERGES:
            vocab[a + b] = len(vocab)
        self.tokens, self.types = [""] * VOCAB_SIZE, [UNUSED] * VOCAB_SIZE
        for piece, i in vocab.items():
            self.tokens[i], self.types[i] = piece, NORMAL
        for i, piece, special in ADDED:
            self.tokens[i], self.types[i] = piece, CONTROL if special else USER_DEFINED
        for i in range(END + 1, VOCAB_SIZE):                 # padding rows, named as a directory pads them
            self.tokens[i] = "<|reserved_%d|>" % i
        def split(pattern):
            return {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}
        self.files = {
            "config.json": {
                "architectures": ["HYV4FlashForConditionalGeneration"], "model_type": "hy_v4_flash",
                "quantization_config": {"quant_method": "exl3", "bits": 3.08},
                "text_config": {"model_type": "hy_v4_flash", "vocab_size": VOCAB_SIZE, "eos_token_id": EOS}},
            "generation_config.json": {"bos_token_id": START, "eos_token_id": EOS, "pad_token_id": EOS},
            "tokenizer_config.json": {"eos_token": "<|eos|>", "bos_token": "<|start|>"},
            "tokenizer.json": {
                "version": "1.0", "truncation": None, "padding": None,
                "added_tokens": [dict(id=i, content=p, special=s, single_word=False, lstrip=False, rstrip=False,
                                      normalized=False) for i, p, s in ADDED],
                "normalizer": {"type": "Sequence", "normalizers": []},
                "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                    *(split(p.pattern) for p in Hy4Split.patterns[:2]), split(CHECKPOINT_SPLIT),
                    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
                "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False,
                                   "use_regex": True},
                "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
                "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                          "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                          "ignore_merges": False, "vocab": vocab, "merges": [list(m) for m in MERGES]}},
        }
        self.chat_template = TEMPLATE
        self.write()
        write_gguf(self.gguf, {
            "general.architecture": "hy_v4_flash", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "hy_v4",
            "tokenizer.ggml.tokens": self.tokens, "tokenizer.ggml.merges": [" ".join(m) for m in MERGES],
            "tokenizer.ggml.token_type": self.types, "tokenizer.ggml.eos_token_id": EOS,
            "tokenizer.chat_template": TEMPLATE})

    def write(self):
        """(Re)write the directory: a test edits `files` or `chat_template` (None: no file) and calls this."""
        self.directory.mkdir(exist_ok=True)
        for name, data in self.files.items():
            (self.directory / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        template = self.directory / "chat_template.jinja"
        if self.chat_template is None:
            template.unlink(missing_ok=True)
        else:
            template.write_text(self.chat_template, encoding="utf-8")


class Exl3DirectoryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ckpt = Checkpoint(self.root)

    def metadata(self):
        return exl3_metadata(self.ckpt.directory)

    def test_directory_is_the_tokenizer_the_gguf_carries(self):
        self.assertNotEqual(CHECKPOINT_SPLIT, SPLIT_THIRD)                   # spelled differently...
        self.assertEqual(self.metadata(), GGUFFile(self.ckpt.gguf).metadata)  # ...and read the same
        tk = load_tokenizer(self.metadata())
        for text, ids in [("in the thing", [258, 261, 256, 104, 258, 103]), ("12345", [49, 50, 51, 52, 53]),
                          ("<think>in</think>", [THINK, 258, THINK_END])]:
            self.assertEqual(tk.encode(text, parse_special=True), ids, text)
            self.assertEqual(tk.encode(text), ids, text)
        self.assertEqual(tk.encode("简体中文"), list("简体中文".encode("utf-8")))   # one CJK piece
        self.assertEqual(tk.decode(tk.encode("in the thing")), "in the thing")

    def test_added_token_special_flag_sets_control_or_user_defined(self):
        """special -> CONTROL, matched only with parse_special; otherwise USER_DEFINED, matched always
        (what the HF tokenizer does, and what tokenizer_to_pack.py writes for a directory)."""
        tk = load_tokenizer(self.metadata())
        self.assertEqual(tk.token_types[EOS:], [CONTROL, CONTROL, USER_DEFINED, USER_DEFINED, CONTROL,
                                                 UNUSED, UNUSED, UNUSED])
        with self.assertRaises(KeyError):                     # not byte-level: the wrapper prints the literal
            tk.token_bytes(END)
        self.assertEqual(tk.encode("a<|eos|>b", parse_special=True), [97, EOS, 98])
        self.assertEqual(tk.encode("a<|eos|>b"), [97, *b"<|eos|>", 98])
        self.assertEqual(tk.encode("a<think>b"), [97, THINK, 98])
        self.assertEqual(tk.encode("<|reserved_268|>", parse_special=True), list(b"<|reserved_268|>"))
        self.assertEqual(set(tk.special_tokens.values()), {EOS, START, THINK, THINK_END, END})

    def test_merges_as_pairs_or_strings(self):
        want = self.metadata()
        self.ckpt.files["tokenizer.json"]["model"]["merges"] = [" ".join(m) for m in MERGES]
        self.ckpt.write()
        self.assertEqual(self.metadata(), want)

    def set_split(self, index, spelling):
        self.ckpt = Checkpoint(self.root)
        self.ckpt.files["tokenizer.json"]["pre_tokenizer"]["pretokenizers"][index]["pattern"]["Regex"] = spelling
        self.ckpt.write()

    def test_the_listed_spellings_of_the_splits_load(self):
        """Hy4Split's own spelling of each split, the checkpoint's, and the newline variants of those:
        nothing is done to the string but spelling a literal CR or LF as the escape."""
        self.assertEqual((CHECKPOINT_SPLIT.count("\r"), CHECKPOINT_SPLIT.count("\n"), CHECKPOINT_SPLIT.count("\\r")),
                         (3, 3, 0))                               # the characters, as in the file
        characters = lambda p: p.replace("\\r", "\r").replace("\\n", "\n")  # noqa: E731
        for index, spellings in ((0, [Hy4Split.patterns[0].pattern]),
                                 (1, [Hy4Split.patterns[1].pattern]),
                                 (2, [SPLIT_THIRD, CHECKPOINT_SPLIT, characters(SPLIT_THIRD),
                                      CHECKPOINT_SPLIT.replace("\r", "\\r").replace("\n", "\\n")])):
            for spelling in spellings:
                with self.subTest(split=index, spelling=repr(spelling)[:44]):
                    self.set_split(index, spelling)
                    self.assertEqual(self.metadata()["tokenizer.ggml.eos_token_id"], EOS)

    def test_another_spelling_of_a_split_is_refused(self):
        """The regex is compared as the exact string.  A class written another way can mean another thing:
        the first CJK case has the members of the real class and matches a different set."""
        third = SPLIT_THIRD
        refused = {
            0: [r"\p{N}{1,4}", r"\p{N}{1,3}?", r"\d{1,3}", r"\p{Nd}{1,3}", r"[0-9]{1,3}", r"\p{N}{1,3}|x",
                r"(?i)\p{N}{1,3}", r" \p{N}{1,3}", r"\p{N}{1,3} "],
            1: ["[぀-龥゠-ヿ一ゟ-]+",                 # the members of the real class, other range endpoints
                "[぀-ゟ一-龥゠-ヿ]+",                 # the same ranges, another order
                "[一-龥぀-ゟ゠-ヿ]{1,}",              # the same match, another quantifier
                r"\p{Hani}+", "[㐀-䶵぀-ゟ゠-ヿ]+", "[一-龥぀-ゟ゠-ヿ]*"],
            2: [third.replace(r"\^_", r"\^"),                      # a member less
                third.replace(r"\^", r"\^¡"),                      # a member more
                third.replace(r"[\r\n]*", r"[\n\r]*"),             # the same class, another order
                third.replace(r"+,\-./", r"+,-./"),                # the same members, written as a range
                third.replace(r"[^\r\n", r"[^\n\r"),
                third.replace(r"(?!\S)", r"(?!\s)"),               # another regex altogether
                third.replace(r"\r", r"\x0d"),                     # the same characters, other escapes
                third.replace(r"\r", "\\\r"),                      # an escaped CR where the escape belongs
                third.replace(r"\n", "\\\n"),
                third.replace(" ?", " {0,1}"),                     # the same match, another spelling
                " " + third, third + "\n"],
        }
        for index, spellings in refused.items():
            for spelling in spellings:
                with self.subTest(split=index, spelling=repr(spelling)[:60]):
                    self.set_split(index, spelling)
                    with self.assertRaisesRegex(ValueError, "known spelling"):
                        self.metadata()

    def test_the_pre_tokenizer_is_three_splits_then_bytelevel(self):
        def pre():
            return self.ckpt.files["tokenizer.json"]["pre_tokenizer"]["pretokenizers"]

        for name, edit, message in (
                ("a fifth step", lambda: pre().append({"type": "Whitespace"}), "ByteLevel"),
                ("no ByteLevel", lambda: pre().pop(), "ByteLevel"),
                ("another step for ByteLevel", lambda: pre()[3].update(type="Whitespace"), "ByteLevel"),
                ("a split missing", lambda: pre().pop(1), "known spelling"),
                ("ByteLevel first", lambda: pre().insert(0, pre().pop()), "known spelling"),
                ("the digits and CJK splits swapped", lambda: pre().__setitem__(slice(0, 2), pre()[:2][::-1]),
                 "known spelling"),
                ("the third split moved ahead", lambda: pre().insert(0, pre().pop(2)), "known spelling")):
            with self.subTest(case=name):
                self.ckpt = Checkpoint(self.root)
                edit()
                self.ckpt.write()
                with self.assertRaisesRegex(ValueError, message):
                    self.metadata()

    def test_bytelevel_has_to_say_false(self):
        """add_prefix_space and use_regex decide the ids, and the library's default for them moved between
        versions: both have to be written, as false."""
        for key in ("add_prefix_space", "use_regex"):
            for value in (True, 0, None, "false", "absent"):
                with self.subTest(key=key, value=value):
                    self.ckpt = Checkpoint(self.root)
                    step = self.ckpt.files["tokenizer.json"]["pre_tokenizer"]["pretokenizers"][3]
                    if value == "absent":
                        del step[key]
                    else:
                        step[key] = value
                    self.ckpt.write()
                    with self.assertRaisesRegex(ValueError, key):
                        self.metadata()

    def test_added_token_flags_the_wrapper_does_not_carry(self):
        for flags in ({"single_word": True}, {"single_word": True, "lstrip": True}, {"lstrip": True},
                      {"rstrip": True}, {"normalized": True}):
            with self.subTest(flags=flags):
                self.ckpt = Checkpoint(self.root)
                self.ckpt.files["tokenizer.json"]["added_tokens"][3].update(flags)
                self.ckpt.write()
                with self.assertRaisesRegex(ValueError, ", ".join(flags)):    # names what it will not carry
                    self.metadata()

    def test_vocab_size_may_be_absent_or_smaller(self):
        del self.ckpt.files["config.json"]["text_config"]["vocab_size"]
        self.ckpt.write()
        self.assertEqual(len(self.metadata()["tokenizer.ggml.tokens"]), END + 1)         # no padding rows
        self.ckpt.files["config.json"]["text_config"]["vocab_size"] = 100
        self.ckpt.write()
        self.assertEqual(len(self.metadata()["tokenizer.ggml.tokens"]), END + 1)        # the tokens still fit

    def test_eos_from_any_of_the_three_files(self):
        for config, generation, tconfig in (
                (None, None, "<|eos|>"),                       # only tokenizer_config.json names the token
                (EOS, None, None), ({"content": "<|eos|>"}, None, None), ([EOS, EOS], None, None),
                (None, [EOS], None), (None, None, EOS)):
            with self.subTest(config=config, generation=generation, tconfig=tconfig):
                self.ckpt = Checkpoint(self.root)
                config_json = self.ckpt.files["config.json"]
                del config_json["text_config"]["eos_token_id"]
                if config is not None:
                    config_json["eos_token_id"] = config
                self.ckpt.files["generation_config.json"]["eos_token_id"] = generation
                self.ckpt.files["tokenizer_config.json"]["eos_token"] = tconfig
                self.ckpt.write()
                self.assertEqual(self.metadata()["tokenizer.ggml.eos_token_id"], EOS)

    def test_eos_has_to_be_one_token_the_files_agree_on(self):
        cases = [   # (edit, the message the refusal has to carry)
            (lambda c: c.files["generation_config.json"].update(eos_token_id=START), "agree"),
            (lambda c: c.files["generation_config.json"].update(eos_token_id=[EOS, START]), "agree"),
            (lambda c: c.files["tokenizer_config.json"].update(eos_token="<|start|>"), "agree"),
            (lambda c: [c.files["config.json"]["text_config"].pop("eos_token_id"),
                        c.files["generation_config.json"].pop("eos_token_id"),
                        c.files["tokenizer_config.json"].pop("eos_token")], "expected one EOS token id"),
            (lambda c: c.files["tokenizer_config.json"].update(eos_token="<|nope|>"), "not in tokenizer.json"),
            (lambda c: c.files["config.json"]["text_config"].update(eos_token_id=VOCAB_SIZE - 1),
             "not a token tokenizer.json defines"),                      # a padding row
            (lambda c: c.files["config.json"]["text_config"].update(eos_token_id=VOCAB_SIZE),
             "not a token tokenizer.json defines"),
        ]
        for i, (edit, message) in enumerate(cases):
            with self.subTest(case=i):
                self.ckpt = Checkpoint(self.root)
                edit(self.ckpt)
                self.ckpt.write()
                with self.assertRaisesRegex(ValueError, message):
                    self.metadata()

    def test_chat_template_file_or_the_embedded_one(self):
        self.assertEqual(self.metadata()["tokenizer.chat_template"], TEMPLATE)
        embedded = "<|start|>user\n{{ messages[0].content }}"
        self.ckpt.files["tokenizer_config.json"]["chat_template"] = embedded
        self.ckpt.chat_template = None
        self.ckpt.write()
        self.assertEqual(self.metadata()["tokenizer.chat_template"], embedded)
        self.ckpt.chat_template = "from the file"
        self.ckpt.write()
        self.assertEqual(self.metadata()["tokenizer.chat_template"], "from the file")   # the file wins
        self.ckpt.chat_template, self.ckpt.files["tokenizer_config.json"]["chat_template"] = None, [
            {"name": "default", "template": "x"}]
        self.ckpt.write()
        with self.assertRaisesRegex(ValueError, "chat_template is not"):
            self.metadata()

    def test_without_a_chat_template_only_raw_prompts_work(self):
        self.ckpt.chat_template = None
        self.ckpt.write()
        self.assertNotIn("tokenizer.chat_template", self.metadata())
        with self.assertRaises(KeyError):                                         # as for a GGUF without one
            wrapper(str(self.ckpt.directory), "in the thing", "--engine", "unused")
        _, _, _, engine = wrapper(str(self.ckpt.directory), "in the thing", "--raw", "--engine", "unused")
        self.assertEqual(engine.ids, ["258 261 256 104 258 103"])

    def test_refuses_what_it_does_not_carry(self):
        cases = [   # (edit, the message the refusal has to carry; None: it loads)
            (lambda c: (c.files["config.json"].update(model_type="qwen3_moe"),
                        c.files["config.json"]["text_config"].update(model_type="qwen3_moe")), "hy_v4_flash"),
            (lambda c: c.files["config.json"].pop("text_config"), None),                 # a text-only config
            (lambda c: c.files["config.json"].update(model_type="vl_wrapper"), None),     # the text model is Hy4's

            (lambda c: c.files["tokenizer.json"]["model"].update(type="Unigram"), "BPE"),
            (lambda c: c.files["tokenizer.json"]["model"].update(byte_fallback=True), "byte_fallback"),
            (lambda c: c.files["tokenizer.json"]["model"].update(unk_token="<unk>"), "unk_token"),
            (lambda c: c.files["tokenizer.json"]["pre_tokenizer"]["pretokenizers"][1].update(
                pattern={"Regex": r"\p{Hani}+"}), "known spelling"),
            (lambda c: c.files["tokenizer.json"]["pre_tokenizer"]["pretokenizers"][2].update(
                behavior="Merged"), "known spelling"),
            (lambda c: c.files["tokenizer.json"]["pre_tokenizer"]["pretokenizers"][2].update(invert=True),
             "known spelling"),
            (lambda c: c.files["tokenizer.json"]["pre_tokenizer"]["pretokenizers"][1].update(
                pattern={"String": Hy4Split.patterns[1].pattern}), "known spelling"),   # a literal, not a regex
            (lambda c: c.files["tokenizer.json"]["pre_tokenizer"]["pretokenizers"][1].update(
                pattern={"Regex": Hy4Split.patterns[1].pattern, "String": "x"}), None),
            (lambda c: c.files["tokenizer.json"]["pre_tokenizer"]["pretokenizers"][0].pop("behavior"),
             "known spelling"),
            (lambda c: c.files["tokenizer.json"].update(normalizer={"type": "NFC"}), "normalizer"),
            (lambda c: c.files["tokenizer.json"].update(
                normalizer={"type": "Sequence", "normalizers": [{"type": "NFC"}]}), "normalizer"),
            (lambda c: c.files["tokenizer.json"].update(post_processor={"type": "TemplateProcessing"}),
             "post_processor"),
            (lambda c: c.files["tokenizer.json"]["added_tokens"][2].update(id=-1), "negative"),
        ]
        for i, (edit, message) in enumerate(cases):
            with self.subTest(case=i):
                self.ckpt = Checkpoint(self.root)
                edit(self.ckpt)
                self.ckpt.write()
                if message is None:
                    self.assertEqual(self.metadata()["tokenizer.ggml.eos_token_id"], EOS)
                else:
                    with self.assertRaisesRegex(ValueError, message):
                        self.metadata()

    def test_refuses_a_directory_without_the_files(self):
        for name in ("config.json", "tokenizer.json"):
            with self.subTest(missing=name):
                self.ckpt = Checkpoint(self.root)
                (self.ckpt.directory / name).unlink()
                with self.assertRaisesRegex(ValueError, name):
                    self.metadata()
        for text, message in (("{", "not valid JSON"), ("[]", "not a JSON object")):
            (self.ckpt.directory / "config.json").write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                self.metadata()

    def test_the_optional_files_may_be_absent(self):
        for name in ("generation_config.json", "tokenizer_config.json"):
            (self.ckpt.directory / name).unlink()
        self.ckpt.chat_template = None
        self.ckpt.write()
        metadata = exl3_metadata(str(self.ckpt.directory))             # config.json alone names the EOS
        self.assertEqual(metadata["tokenizer.ggml.eos_token_id"], EOS)
        self.assertNotIn("tokenizer.chat_template", metadata)


# ------------------------------------------------------------------ the wrapper, with the engine faked
class Engine:
    """subprocess.Popen as main() uses it: records argv, takes the ids, streams `emitted` back."""
    emitted = ()

    def __init__(self, command, **kwargs):
        self.command, self.kwargs, self.ids = command, kwargs, []
        self.stdin = SimpleNamespace(write=self.ids.append, close=lambda: None)
        self.stdout = iter(map(str, Engine.emitted))
        Engine.last = self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def wait(self):
        return 0


def main_on(popen, *argv):
    """Run main() with subprocess.Popen replaced by `popen`: (stdout, stderr, exit code)."""
    out, err = io.StringIO(), io.StringIO()
    with patch.object(sys, "argv", ["run_hy4.py", *argv]), patch("subprocess.Popen", popen), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main()
    return out.getvalue(), err.getvalue(), code


def wrapper(*argv, emitted=()):
    """main() on the faked engine: (stdout, stderr, exit code, the engine main() started)."""
    Engine.emitted = emitted
    out, err, code = main_on(Engine, *argv)
    return out, err, code, Engine.last


class WrapperTest(unittest.TestCase):
    # "hello 123" through TEMPLATE, token by token: "hello" merges "he", the digit split isolates "123",
    # "assistant" has no "in" to merge and the effort is spelled as text
    PROMPT = [START, 117, 115, 101, 114, 10, 257, 108, 108, 111, 32, 49, 50, 51, EOS, START]
    ASSISTANT = [97, 115, 115, 105, 115, 116, 97, 110, 116, 10]
    CHAT = PROMPT + ASSISTANT + [104, 105, 103, 104, 10, THINK]                 # "<|start|>assistant\nhigh\n<think>"
    CHAT_NO_THINK = PROMPT + ASSISTANT + [110, 111, 95, 116, 104, 258, 107, 10, THINK, THINK_END]
    EMITTED = (START, 104, 105, 228, 184, 173, EOS, THINK_END, END, 100, 111, 110, 101, EOS)
    FLAGS = ["--gpu", "0", "--peer", "1", "--expert-cache", "48", "--peer-cache", "80", "--warm-experts",
             "--require-warm-experts", "--verify-experts", "--fast-experts", "--fast-prefill", "--split-host",
             "--bundle-attn", "--bundle-moe", "--fused-ffn", "--profile-buckets", "--expert-profile", "routes.bin",
             "--record-routes", "out.txt", "--draft", "sidecar.safetensors", "--spec-block", "4",
             "--spec-threads", "2", "--threads", "8", "--prefill-batch", "4", "--generate", "16"]
    ENGINE_FLAGS = ["--threads", "8", "--generate", "16", "--prefill-batch", "4", "--gpu", "0", "--peer", "1",
                    "--expert-cache", "48", "--peer-cache", "80", "--expert-profile", "routes.bin",
                    "--record-routes", "out.txt", "--draft", "sidecar.safetensors", "--spec-block", "4",
                    "--spec-threads", "2", "--warm-experts", "--require-warm-experts", "--verify-experts",
                    "--fast-experts", "--fast-prefill", "--split-host", "--bundle-attn", "--bundle-moe",
                    "--fused-ffn", "--profile-buckets"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ckpt = Checkpoint(self.root)
        self.engine = self.root / "strata-hy4"

    def test_directory_reaches_the_engine_and_the_text_streams_back(self):
        model = str(self.ckpt.directory)
        out, err, code, engine = wrapper(model, "hello 123", "--engine", str(self.engine), emitted=self.EMITTED)
        self.assertEqual(engine.command, [str(self.engine), model, "--tokens", "-", "--threads", "16",
                                          "--generate", "32", "--prefill-batch", "2048"])
        self.assertEqual(engine.ids, [" ".join(map(str, self.CHAT))])
        self.assertEqual((out, err, code), ("<|start|>hi中</think><\uff5cend\uff5c>done\n", "", 0))   # no EOS

    def test_gguf_shard_takes_the_same_path(self):
        d, g = str(self.ckpt.directory), str(self.ckpt.gguf)
        a = wrapper(d, "hello 123", "--engine", str(self.engine), emitted=self.EMITTED)
        b = wrapper(g, "hello 123", "--engine", str(self.engine), emitted=self.EMITTED)
        self.assertEqual(a[:3], b[:3])
        self.assertEqual(a[3].command[0], b[3].command[0])
        self.assertEqual((a[3].command[1], b[3].command[1]), (d, g))                  # the model is the difference
        self.assertEqual(a[3].command[2:], b[3].command[2:])
        self.assertEqual(a[3].ids, b[3].ids)
        (self.ckpt.directory / "config.json").unlink()                # the shard needs nothing from a directory
        self.assertEqual(wrapper(g, "hello 123", "--engine", str(self.engine), emitted=self.EMITTED)[:3], a[:3])

    def test_raw_prompt_and_show_ids(self):
        out, err, _, engine = wrapper(str(self.ckpt.directory), "in the thing", "--raw", "--show-ids",
                                     "--engine", str(self.engine))
        self.assertEqual(engine.ids, ["258 261 256 104 258 103"])
        self.assertEqual((out, err), ("\n", "Prompt IDs: 258 261 256 104 258 103\n"))
        out, err, _, engine = wrapper(str(self.ckpt.directory), "hello 123", "--reasoning-effort", "no_think",
                                      "--show-ids", "--engine", str(self.engine), emitted=self.EMITTED[:1])
        self.assertEqual(engine.ids, [" ".join(map(str, self.CHAT_NO_THINK))])   # the template closes <think>
        self.assertEqual((out, err), ("<|start|>\n",
                                      "Prompt IDs: " + " ".join(map(str, self.CHAT_NO_THINK)) + "\n"))

    def test_flags_reach_the_engine_as_before(self):
        """The flags that existed before the EXL3 controls, in the order they had then."""
        for model in (str(self.ckpt.directory), str(self.ckpt.gguf)):
            with self.subTest(model=model):
                _, _, _, engine = wrapper(model, "x", "--engine", str(self.engine), *self.FLAGS)
                self.assertEqual(engine.command, [str(self.engine), model, "--tokens", "-", *self.ENGINE_FLAGS])
                self.assertEqual((engine.kwargs["env"]["OMP_PROC_BIND"], engine.kwargs["env"]["OMP_PLACES"]),
                                 ("close", "cores"))

    def test_exl3_controls_reach_the_engine(self):
        """--exl3-cpu is a flag of its own in the engine's argv; --expert-ram-mib is the option and its
        value as two entries, the only form the engine reads.  Neither moves a flag that was there before:
        --expert-ram-mib follows --spec-threads and --exl3-cpu closes the line, on either kind of model.
        Which model uses them, and their range, is the engine's decision."""
        defaults = ["--threads", "16", "--generate", "32", "--prefill-batch", "2048"]
        first_flag = self.ENGINE_FLAGS.index("--warm-experts")        # where the engine's bare flags begin
        everything = ([*self.FLAGS, "--exl3-cpu", "--expert-ram-mib", "1024"],
                      [*self.ENGINE_FLAGS[:first_flag], "--expert-ram-mib", "1024",
                       *self.ENGINE_FLAGS[first_flag:], "--exl3-cpu"])
        for model in (str(self.ckpt.directory), str(self.ckpt.gguf)):
            for given, engine_args in (([], defaults),
                                       (["--exl3-cpu"], [*defaults, "--exl3-cpu"]),
                                       (["--expert-ram-mib", "2048"], [*defaults, "--expert-ram-mib", "2048"]),
                                       (["--expert-ram-mib=2048"], [*defaults, "--expert-ram-mib", "2048"]),
                                       (["--expert-ram-mib", "0"], [*defaults, "--expert-ram-mib", "0"]),
                                       (["--expert-ram-mib", "-1"], [*defaults, "--expert-ram-mib", "-1"]),
                                       (["--exl3-cpu", "--expert-ram-mib", "1536"],
                                        [*defaults, "--expert-ram-mib", "1536", "--exl3-cpu"]),
                                       (["--expert-ram-mib", "1536", "--exl3-cpu"],
                                        [*defaults, "--expert-ram-mib", "1536", "--exl3-cpu"]),
                                       (["--gpu", "0", "--exl3-cpu"], [*defaults, "--gpu", "0", "--exl3-cpu"]),
                                       (["--gpu", "0", "--expert-ram-mib", "1536", "--spec-block", "4", "--warm-experts"],
                                        [*defaults, "--gpu", "0", "--spec-block", "4", "--expert-ram-mib", "1536",
                                         "--warm-experts"]),
                                       everything):
                with self.subTest(model=Path(model).name, given=given[-3:]):
                    _, _, _, engine = wrapper(model, "x", "--engine", str(self.engine), *given)
                    self.assertEqual(engine.command, [str(self.engine), model, "--tokens", "-", *engine_args])

    def test_arena_and_adapt_controls_reach_the_engine(self):
        """--expert-arena, --expert-arena-keep-pages and --expert-adapt are flags of their own in the
        engine's argv; --adapt-log is the option and its file as two entries.  --draft is a path: the BF16
        sidecar file or the EXL3 checkpoint directory that bundles the drafter.  None has a default, so
        nothing is forwarded unless given, and the older flags keep their places."""
        defaults = ["--threads", "16", "--generate", "32", "--prefill-batch", "2048"]
        first_flag = self.ENGINE_FLAGS.index("--warm-experts")        # where the engine's bare flags begin
        arena = ["--expert-arena", "--expert-arena-keep-pages", "--expert-adapt"]
        everything = ([*self.FLAGS, "--exl3-cpu", "--expert-ram-mib", "1024", "--adapt-log", "adapt.log", *arena],
                      [*self.ENGINE_FLAGS[:first_flag], "--expert-ram-mib", "1024", "--adapt-log", "adapt.log",
                       *self.ENGINE_FLAGS[first_flag:], "--exl3-cpu", *arena])
        for model in (str(self.ckpt.directory), str(self.ckpt.gguf)):
            for given, engine_args in (([], defaults),
                                       (["--expert-arena"], [*defaults, "--expert-arena"]),
                                       (["--no-expert-arena"], [*defaults, "--no-expert-arena"]),
                                       (["--expert-arena-keep-pages"], [*defaults, "--expert-arena-keep-pages"]),
                                       (["--expert-adapt"], [*defaults, "--expert-adapt"]),
                                       (["--no-expert-adapt"], [*defaults, "--no-expert-adapt"]),
                                       (["--adapt-log", "adapt.log"], [*defaults, "--adapt-log", "adapt.log"]),
                                       (["--adapt-log=adapt.log"], [*defaults, "--adapt-log", "adapt.log"]),
                                        (["--adapt-log", "/log dir/adapt.log"],       # one entry, spaces and all
                                        [*defaults, "--adapt-log", str(Path("/log dir/adapt.log"))]),
                                       (["--gpu", "0", "--expert-cache", "8", "--expert-arena", "--expert-adapt",
                                         "--adapt-log", "a.log", "--exl3-cpu"],
                                        [*defaults, "--gpu", "0", "--expert-cache", "8", "--adapt-log", "a.log",
                                         "--exl3-cpu", "--expert-arena", "--expert-adapt"]),
                                       (["--adapt-log", "a.log", "--expert-adapt", "--expert-arena-keep-pages",
                                         "--expert-arena"],                       # the wrapper's order, not the line's
                                        [*defaults, "--adapt-log", "a.log", "--expert-arena",
                                         "--expert-arena-keep-pages", "--expert-adapt"]),
                                       (["--draft", "sidecar.safetensors", "--spec-block", "4"],
                                        [*defaults, "--draft", "sidecar.safetensors", "--spec-block", "4"]),
                                       (["--draft", "drafter-dir/", "--spec-block", "4"],
                                        [*defaults, "--draft", "drafter-dir", "--spec-block", "4"]),
                                       (["--draft", "drafter-dir", "--expert-arena", "--expert-adapt",
                                         "--gpu", "0", "--expert-cache", "16", "--peer", "1", "--peer-cache", "16",
                                         "--adapt-log", "a.log"],   # the runtime placement under --draft
                                        [*defaults, "--gpu", "0", "--peer", "1", "--expert-cache", "16",
                                         "--peer-cache", "16", "--draft", "drafter-dir", "--adapt-log", "a.log",
                                         "--expert-arena", "--expert-adapt"]),
                                       everything):
                with self.subTest(model=Path(model).name, given=given[-3:]):
                    _, _, _, engine = wrapper(model, "x", "--engine", str(self.engine), *given)
                    self.assertEqual(engine.command, [str(self.engine), model, "--tokens", "-", *engine_args])

    def test_auto_cache_and_vram_reserves_reach_the_engine(self):
        """--expert-cache and --peer-cache accept 'auto' or a non-negative integer; --vram-reserve-mib and
        --peer-reserve-mib are forwarded only when explicitly given."""
        defaults = ["--threads", "16", "--generate", "32", "--prefill-batch", "2048"]
        for model in (str(self.ckpt.directory), str(self.ckpt.gguf)):
            for given, engine_args in (
                    (["--gpu", "0", "--expert-cache", "auto"],
                     [*defaults, "--gpu", "0", "--expert-cache", "auto"]),
                    (["--gpu", "0", "--expert-cache", "0", "--peer", "1", "--peer-cache", "auto"],
                     [*defaults, "--gpu", "0", "--peer", "1", "--expert-cache", "0", "--peer-cache", "auto"]),
                    (["--gpu", "0", "--expert-cache", "auto", "--peer", "1", "--peer-cache", "auto",
                      "--vram-reserve-mib", "512", "--peer-reserve-mib", "1792"],
                     [*defaults, "--gpu", "0", "--peer", "1", "--expert-cache", "auto", "--peer-cache", "auto",
                      "--vram-reserve-mib", "512", "--peer-reserve-mib", "1792"]),
                    (["--vram-reserve-mib=1024", "--peer-reserve-mib=2048"],
                     [*defaults, "--vram-reserve-mib", "1024", "--peer-reserve-mib", "2048"]),
                    (["--vram-reserve-mib", "0", "--peer-reserve-mib", "0"],
                     [*defaults, "--vram-reserve-mib", "0", "--peer-reserve-mib", "0"]),
                    (["--draft", "drafter-dir", "--spec-block", "auto"],
                     [*defaults, "--draft", "drafter-dir", "--spec-block", "auto"]),
                    (["--draft", "drafter-dir", "--spec-block=auto"],
                     [*defaults, "--draft", "drafter-dir", "--spec-block", "auto"]),
                    (["--gpu", "0", "--peer", "1", "--peer-cache", "auto", "--enable-p2p"],
                     [*defaults, "--gpu", "0", "--peer", "1", "--peer-cache", "auto", "--peer-p2p", "auto"]),
                    (["--gpu", "0", "--peer", "1", "--peer-cache", "auto", "--peer-p2p", "off"],
                     [*defaults, "--gpu", "0", "--peer", "1", "--peer-cache", "auto", "--peer-p2p", "off"]),
            ):
                with self.subTest(model=Path(model).name, given=given):
                    _, _, _, engine = wrapper(model, "x", "--engine", str(self.engine), *given)
                    self.assertEqual(engine.command, [str(self.engine), model, "--tokens", "-", *engine_args])

    def test_native_diagnostics_and_bad_values_stop_at_the_wrapper(self):
        """--check and --verify-exl3 are the engine's own diagnostics: they load the model, report and
        exit, so the streaming wrapper does not take them.  Nor an --expert-ram-mib or --adapt-log without
        a value, a value on a flag, or a stray word.  Each is a usage error, and no engine is started."""
        model = str(self.ckpt.directory)
        for argv in (["--check"], ["--verify-exl3"], ["--expert-ram-mib"], ["--expert-ram-mib", "many"],
                     ["--expert-ram-mib", "2.5"], ["--exl3-cpu=true"], ["--adapt-log"], ["--expert-arena=1"],
                     ["--expert-adapt=yes"], ["--expert-adapt", "1"],
                     ["--expert-cache", "-1"], ["--expert-cache", "many"], ["--expert-cache", "AUTO"],
                     ["--peer-cache", "-2"], ["--peer-cache", "2.5"],
                     ["--vram-reserve-mib"], ["--vram-reserve-mib", "auto"],
                     ["--peer-reserve-mib"], ["--peer-reserve-mib", "1.5"],
                     ["--spec-block", "1"], ["--spec-block", "9"], ["--spec-block", "AUTO"],
                     ["--spec-block", "many"]):
            with self.subTest(argv=argv):
                Engine.last = None
                with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
                    main_on(Engine, model, "x", "--engine", str(self.engine), *argv)
                self.assertEqual(stop.exception.code, 2)
                self.assertIsNone(Engine.last)

    def test_the_engine_gets_the_model_as_typed_and_the_engine_path_resolved(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        for model in ("exl3", "shard-00001-of-00003.gguf"):
            with self.subTest(model=model):
                _, _, _, engine = wrapper(model, "x", "--engine", "strata-hy4")
                self.assertEqual(engine.command[:2], [str(self.engine), model])

    def test_cli_flags(self):
        out = io.StringIO()
        # The help is rendered at a width of the test's own choosing: in a narrow terminal argparse breaks
        # long words inside the help text, and the phrases below are compared as written.
        with patch.dict(os.environ, {"COLUMNS": "200"}), patch.object(sys, "argv", ["run_hy4.py", "--help"]), \
                contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            main()
        self.assertEqual(stop.exception.code, 0)
        flags = re.findall(r"(?m)^  (-{1,2}[a-z][a-z0-9-]*)", out.getvalue())   # --exl3-cpu has a digit
        self.assertEqual(flags.count("-h"), 1)                       # argparse places it where it pleases
        flags.remove("-h")
        self.assertEqual(flags, [
            "--engine", "--gpu", "--peer", "--peer-p2p", "--enable-p2p", "--expert-cache", "--peer-cache",
            "--vram-reserve-mib", "--peer-reserve-mib", "--warm-experts",
            "--require-warm-experts", "--expert-profile", "--record-routes", "--verify-experts", "--fast-experts",
            "--fast-prefill", "--split-host", "--bundle-attn", "--bundle-moe", "--fused-ffn", "--profile-buckets",
            "--exl3-cpu", "--expert-ram-mib", "--expert-arena", "--no-expert-arena",
            "--expert-arena-keep-pages", "--expert-adapt",
            "--no-expert-adapt", "--adapt-log", "--draft", "--spec-block", "--spec-threads", "--threads",
             "--prefill-batch", "--kv", "--generate", "--raw", "--reasoning-effort", "--show-ids"])
        help_text = " ".join(out.getvalue().split())                  # one line, however the terminal wraps it
        self.assertIn("first Hy4 Flash GGUF shard, or its EXL3 model directory", help_text)
        self.assertIn("--vram-reserve-mib VRAM_RESERVE_MIB EXL3 directory: free VRAM in MiB to keep on the main GPU",
                      help_text)
        self.assertIn("--peer-reserve-mib PEER_RESERVE_MIB EXL3 directory: free VRAM in MiB to keep on the peer GPU",
                      help_text)
        self.assertIn("--exl3-cpu EXL3 directory: without --gpu, accept the slow scalar CPU reference "
                      "(minutes a token)", help_text)
        self.assertIn("--expert-ram-mib EXPERT_RAM_MIB EXL3 directory: MiB of host RAM for a banded copy of "
                      "hot experts (default 0: read as stored; must be >= 0)", help_text)
        self.assertIn("--expert-arena EXL3 directory: stage every routed expert in owned RAM (about 52 GiB)",
                      help_text)
        self.assertIn("--expert-arena-keep-pages with --expert-arena: keep the staged tensors' file pages "
                      "cached as well", help_text)
        self.assertIn("--expert-adapt with --expert-arena and GPU expert cache slots (--expert-cache N and/or "
                      "--peer P --peer-cache M): let the caches fill and replace from the arena at run time; "
                      "with --draft, a verify window sees one placement and only its committed rows are fed "
                      "to it (not the placement serial decode would pass through)", help_text)
        self.assertIn("--adapt-log ADAPT_LOG with --expert-adapt: journal every cache fill and replacement to "
                      "FILE", help_text)
        self.assertIn("--draft DRAFT opt-in DFly2 speculative decoding from the official BF16 sidecar file "
                      "(model-00148-of-00148.safetensors) or from the EXL3 checkpoint directory that bundles "
                      "the drafter", help_text)
        for native in ("--check", "--verify-exl3"):                   # the engine's diagnostics, not the wrapper's
            self.assertNotIn(native, flags)
            self.assertNotIn(native + " ", help_text)

    def test_a_directory_that_is_not_the_model_is_refused_before_the_engine_starts(self):
        (self.root / "not-a-model").mkdir()
        with self.assertRaisesRegex(ValueError, "config.json is missing"):
            wrapper(str(self.root / "not-a-model"), "hi", "--engine", str(self.engine))

    @unittest.skipIf(os.name != "posix", "the stand-in engine is a shebang script")
    def test_a_real_engine_process(self):
        """The actual pipes: a stand-in engine reads the ids, echoes a few, and the wrapper streams them."""
        engine, seen = self.root / "strata-hy4", self.root / "engine-saw.json"
        engine.write_text(f"#!{sys.executable}\nimport json, os, sys\nids = sys.stdin.read().split()\n"
                          "with open(os.environ['HY4_TEST_ENGINE_SAW'], 'w') as f:\n"
                          "    json.dump([sys.argv, ids], f)\n"
                          f"for t in [{START}, 104, 105, {EOS}, {THINK_END}, {END}, 100, 111, 110, 101]:\n"
                          "    print(t, flush=True)\n")
        engine.chmod(0o755)
        model = str(self.ckpt.directory)
        with patch.dict(os.environ, {"HY4_TEST_ENGINE_SAW": str(seen)}):
            out, err, code = main_on(subprocess.Popen, model, "hello 123", "--engine", str(engine),
                                     "--generate", "4")
        argv, ids = json.loads(seen.read_text())
        self.assertEqual(argv, [str(engine), model, "--tokens", "-", "--threads", "16", "--generate", "4",
                                "--prefill-batch", "2048"])
        self.assertEqual([int(i) for i in ids], self.CHAT)
        self.assertEqual((out, err, code), ("<|start|>hi</think><\uff5cend\uff5c>done\n", "", 0))


class ServeHy4DryRunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ckpt = Checkpoint(self.root)
        # Add a safetensors index declaring bundled DFly2 layers
        (self.ckpt.directory / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.dfly_layers.0.self_attn.q_a_proj.trellis": "model-00001.safetensors"}}),
            encoding="utf-8",
        )

    def dry_run(self, *argv):
        import serve_hy4
        out = io.StringIO()
        with patch.object(sys, "argv", ["serve_hy4.py", "--model-dir", str(self.ckpt.directory), "--dry-run", *argv]), \
                contextlib.redirect_stdout(out):
            code = serve_hy4.main()
        self.assertEqual(code, 0)
        return json.loads(out.getvalue())["args"]

    def test_default_enables_expert_arena_and_adapt_with_draft_and_profile(self):
        args = self.dry_run("--gpu", "0", "--peer", "1")
        self.assertIn("--expert-arena", args)
        self.assertNotIn("--no-expert-arena", args)
        self.assertIn("--expert-adapt", args)
        self.assertNotIn("--no-expert-adapt", args)
        self.assertIn("--expert-profile", args)
        self.assertIn("--draft", args)

    def test_no_expert_adapt_keeps_draft_and_profile(self):
        args = self.dry_run("--gpu", "0", "--no-expert-adapt")
        self.assertIn("--expert-arena", args)
        self.assertIn("--no-expert-adapt", args)
        self.assertNotIn("--expert-adapt", args)
        self.assertIn("--expert-profile", args)
        self.assertIn("--draft", args)

    def test_no_expert_arena_passes_flag_and_skips_auto_adapt(self):
        args = self.dry_run("--gpu", "0", "--no-expert-arena")
        self.assertIn("--no-expert-arena", args)
        self.assertNotIn("--expert-arena", args)
        self.assertNotIn("--expert-adapt", args)
        self.assertIn("--expert-profile", args)
        self.assertIn("--draft", args)


if __name__ == "__main__":
    unittest.main()
