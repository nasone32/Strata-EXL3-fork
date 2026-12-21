"""Wire-level proof that only Mistral 5 forwards sampling.top_k=0 as zero."""
from __future__ import annotations

import io
import queue
from types import SimpleNamespace
import threading
import unittest

from serve.server import ByteTokenizer, ChatTemplate, ROOT, Service, StrataEngine


class MistralTokenizer(ByteTokenizer):
    is_mistral5 = True
    eos_token_id = 2


class WireTopK(unittest.TestCase):
    def sent_line(self, arch, tokenizer, sampling):
        engine = object.__new__(StrataEngine)
        engine.lines = queue.Queue()
        engine.lines.put("T 5")
        engine.lines.put("DONE 1 3 1.0 2.0 length 0 0 0")
        engine.proc = SimpleNamespace(stdin=io.StringIO())
        engine.alive = lambda: True
        engine.silence_s, engine.can_stop, engine.last = 0, True, {}
        Service(engine, tokenizer, ChatTemplate(ROOT / "serve" / "chat_template.jinja"), arch=arch)
        self.assertEqual(list(engine.generate([1, 2, 3], 1, sampling, threading.Event())), [5])
        return engine.proc.stdin.getvalue().splitlines()[0]

    def test_mistral_default_reaches_engine_as_zero(self):
        line = self.sent_line("mistral5", MistralTokenizer(),
                              {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005})
        self.assertIn(" top_k=0 ", line)
        self.assertNotIn(" top_k=64 ", line)
        self.assertIn(" min_p=0.005 ", line)

    def test_mistral_positive_and_over_64_compatibility(self):
        for value, expected in ((1, 1), (20, 20), (64, 64), (65, 64), (100, 64)):
            with self.subTest(top_k=value):
                line = self.sent_line("mistral5", MistralTokenizer(), {"temperature": 0.8, "top_k": value})
                self.assertIn(f" top_k={expected} ", line)

    def test_other_families_are_byte_compatible(self):
        for arch in ("qwen4exp", "qwen35moe", "mimo_v2", "something-else"):
            for value in (0, 65):
                with self.subTest(arch=arch, top_k=value):
                    line = self.sent_line(arch, ByteTokenizer(), {"temperature": 0.8, "top_k": value})
                    self.assertIn(" top_k=64 ", line)
                    self.assertNotIn(" top_k=0 ", line)


if __name__ == "__main__":
    unittest.main()
