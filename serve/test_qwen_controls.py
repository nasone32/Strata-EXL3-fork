import threading
import unittest
from types import SimpleNamespace

from serve.frontend import OutputParser, QWEN_CONTROLS
from serve.server import ByteTokenizer, ChatTemplate, MockEngine, ROOT, Service, configure_qwen_tokenizer


class QwenControls(unittest.TestCase):
    def test_service_routes_by_id(self):
        class Tokens(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + list(QWEN_CONTROLS)

        tok = Tokens()
        tok.qwen_controls = {tok.encode(tag, parse_special=True)[0]: tag for tag in QWEN_CONTROLS}
        tok.qwen_eos = {tok.encode("<|im_end|>", parse_special=True)[0]}
        engine = MockEngine(tok, "</think>\n\nanswer")
        engine.script = list(b"literal </think> here") + engine.script + list(b"ignored")
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        ev = [x for kind, x in svc.run([1], True, None, 100, {}, threading.Event()) if kind == "event"]
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "literal </think> here")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "answer")

    def test_literal_splits(self):
        for tag in QWEN_CONTROLS:
            for i in range(len(tag) + 1):
                p = OutputParser(thinking=True)
                ev = p.feed_plain(tag[:i]) + p.feed_plain(tag[i:])
                ev += p.feed_control("</think>") + p.feed_plain("\n\nanswer") + p.finish()
                self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), tag)
                self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "answer")

    def test_call_with_literal_close(self):
        p = OutputParser(thinking=False, stream_tools=True)
        ev = p.feed_control("<tool_call>")
        for ch in "<function=f>\n<parameter=x>text</tool_call></parameter>\n</function>":
            ev += p.feed_plain(ch)
        ev += p.feed_control("</tool_call>") + p.finish()
        self.assertEqual(ev[-1].call.arguments, {"x": "text</tool_call>"})
        self.assertIn("text</tool_call>", "".join(e.text for e in ev if e.kind == "tool_args"))

    def test_plain_xml_is_text(self):
        text = "<tool_call><function=f></function></tool_call>"
        p = OutputParser(thinking=False)
        ev = p.feed_plain(text) + p.finish()
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), text)

    def test_tokenizer_eos(self):
        tokens = [*QWEN_CONTROLS, "<|endoftext|>", "<|im_end|>"]
        tok = SimpleNamespace(tokens=tokens, special_tokens={t: i for i,t in enumerate(tokens)})
        args = []
        self.assertEqual(configure_qwen_tokenizer(tok, {}, args), {4, 5})
        self.assertEqual(args, ["--eos-ids", "4,5"])
        self.assertEqual(tok.qwen_controls[1], "</think>")
        self.assertEqual(configure_qwen_tokenizer(tok, {"eos_token_id": 5}, []), {5})
        self.assertEqual(configure_qwen_tokenizer(tok, {}, ["--eos-ids", "4"]), {4})
        for bad in [True, -1, [], [6]]:
            with self.assertRaises(ValueError):
                configure_qwen_tokenizer(tok, {"eos_token_id": bad}, [])
