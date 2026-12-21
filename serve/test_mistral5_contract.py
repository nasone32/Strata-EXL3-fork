"""CPU-only Mistral 5 checkpoint-template, streaming-tool and logprob contract tests.

Run with: python3 -m unittest serve.test_mistral5_contract -v
No model, GPU, engine process or network access is used.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import threading
import unittest
import urllib.error
import urllib.request

from serve.frontend import ChatTemplate, forced_call
from serve.mistral5_tools import Mistral5OutputParser, Mistral5ToolError
from serve.server import (ByteTokenizer, Detokenizer, MockEngine, ROOT, Service,
                          openai_collect, openai_chunks, serve)


TOOLS = [
    {"name": "lookup", "description": "Look up a value",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "limit": {"type": "integer"}}}},
    {"name": "store", "description": "Store a value",
     "parameters": {"type": "object", "properties": {"value": {"type": "string"}}}},
]


def call(name: str, arguments: str) -> str:
    return f"[TOOL_CALLS]{name}[ARGS]{arguments}"


def parse(text: str, *, chunks=None, thinking=False, tools=TOOLS, stream=True, reason="stop"):
    parser = Mistral5OutputParser(thinking=thinking, tools=tools, stream_tools=stream)
    events = []
    for chunk in ([text] if chunks is None else chunks):
        events.extend(parser.feed(chunk))
    events.extend(parser.finish(reason))
    return events


def stream_view(events):
    """Compare streams independent of delta grouping and randomly generated call IDs."""
    starts, arguments, finals = [], {}, []
    text = {"content": [], "reasoning": []}
    for event in events:
        if event.kind == "tool_start":
            starts.append((event.call.name, event.call.id))
            arguments[event.call.id] = ""
        elif event.kind == "tool_args":
            arguments[event.call.id] += event.text
        elif event.kind == "tool_call":
            finals.append((event.call.name, event.call.arguments))
        elif event.kind in text:
            text[event.kind].append(event.text)
    return {
        "starts": [name for name, _ in starts],
        "arguments": [arguments[call_id] for _, call_id in starts],
        "finals": finals,
        "content": "".join(text["content"]),
        "reasoning": "".join(text["reasoning"]),
    }


class CheckpointTemplateGoldens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja")

    def assistant_calls(self, messages, tools=TOOLS):
        prompt = self.template.render(messages, tools=tools)
        start = prompt.index("[TOOL_CALLS]")
        end = prompt.index("</s>", start)
        return prompt[start:end]

    def test_system_and_developer_render_in_checkpoint_order(self):
        prompt = self.template.render([
            {"role": "system", "content": "  System one  "},
            {"role": "developer", "content": [{"type": "text", "text": "Developer two"}]},
            {"role": "system", "content": "   "},
            {"role": "user", "content": "Hi"},
        ])
        self.assertEqual(
            prompt,
            '<s>[SYSTEM_PROMPT]System one\n\nDeveloper two[/SYSTEM_PROMPT]'
            '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]')

    def test_tool_declarations_use_the_checkpoint_function_envelope(self):
        prompt = self.template.render([{"role": "user", "content": "Hi"}], tools=[
            {"name": "lookup", "description": "Look up", "parameters": {"type": "object"}},
            {"name": "empty", "description": None, "parameters": None},
        ])
        raw = re.search(r"\[AVAILABLE_TOOLS\](.*?)\[/AVAILABLE_TOOLS\]", prompt, re.S).group(1)
        self.assertEqual(json.loads(raw), [
            {"type": "function", "function": {"name": "lookup", "description": "Look up",
                                               "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "empty", "description": "", "parameters": {}}},
        ])
        self.assertNotIn("\n", raw)

    def test_single_and_parallel_calls_and_results_are_byte_goldens(self):
        cases = [
            ([{"function": {"name": "lookup", "arguments": {"text": "Paris"}}}],
             '[TOOL_CALLS]lookup[ARGS]{"text": "Paris"}'),
            ([{"function": {"name": "lookup", "arguments": {"text": "Paris"}}},
              {"function": {"name": "store", "arguments": '{"value":"[x]"}'}},
              {"function": {"name": "lookup", "arguments": ""}}],
             '[TOOL_CALLS]lookup[ARGS]{"text": "Paris"}'
             '[TOOL_CALLS]store[ARGS]{"value":"[x]"}[TOOL_CALLS]lookup[ARGS]{}'),
        ]
        for calls, expected in cases:
            with self.subTest(calls=len(calls)):
                messages = [{"role": "user", "content": "Hi"},
                            {"role": "assistant", "content": "", "tool_calls": calls}]
                self.assertEqual(self.assistant_calls(messages), expected)
        history = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": cases[1][0]},
            {"role": "tool", "tool_call_id": "a", "content": "first [result]"},
            {"role": "tool", "tool_call_id": "b", "content": '{"ok":true}'},
            {"role": "tool", "tool_call_id": "c", "content": "third"},
            {"role": "user", "content": "Next"},
        ]
        prompt = self.template.render(history, tools=TOOLS)
        self.assertIn('[TOOL_RESULTS]first [result][/TOOL_RESULTS]'
                      '[TOOL_RESULTS]{"ok":true}[/TOOL_RESULTS]'
                      '[TOOL_RESULTS]third[/TOOL_RESULTS][INST]Next[/INST]', prompt)
        self.assertNotIn("tool_call_id", prompt[prompt.index("[TOOL_RESULTS]"):])

    def test_rendered_arguments_with_brackets_and_marker_strings_roundtrip(self):
        arguments = {
            "text": 'literal [TOOL_CALLS] and [ARGS], brackets ] } and escaped " quote \\ end',
            "nested": [{"array": [1, True, None, {"deep": "[/THINK]"}]}],
        }
        rendered = self.assistant_calls([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "lookup", "arguments": arguments}},
                {"function": {"name": "store", "arguments": {"value": "[TOOL_CALLS]not-a-call"}}},
            ]},
        ])
        events = parse(rendered, chunks=list(rendered))
        view = stream_view(events)
        self.assertEqual(view["finals"], [("lookup", arguments),
                                          ("store", {"value": "[TOOL_CALLS]not-a-call"})])
        self.assertEqual(view["content"], "")
        self.assertEqual(view["reasoning"], "")
        for raw in view["arguments"]:
            self.assertIsInstance(json.loads(raw), dict)

    def test_checkpoint_capabilities_use_the_mistral_parser(self):
        svc, _, _ = make_service()
        self.assertEqual(svc.template.caps, {
            "supports_tools": True,
            "supports_tool_calls": True,
            "supports_system_role": True,
            "supports_parallel_tool_calls": True,
            "supports_preserve_reasoning": True,
        })


class StreamingParser(unittest.TestCase):
    def test_single_call_streams_raw_arguments_then_one_final_call(self):
        raw = '{"text":"a ] [TOOL_CALLS] [ARGS]", "limit":2}'
        events = parse(call("lookup", raw), chunks=list(call("lookup", raw)))
        view = stream_view(events)
        self.assertEqual(view["starts"], ["lookup"])
        self.assertEqual(view["arguments"], [raw])
        self.assertEqual(view["finals"], [("lookup", {"text": "a ] [TOOL_CALLS] [ARGS]", "limit": 2})])
        self.assertEqual(view["content"], "")
        self.assertEqual(len([event for event in events if event.kind == "tool_call"]), 1)

    def test_parallel_calls_are_identical_at_every_two_chunk_split(self):
        rendered = (call("lookup", '{"text":"x ] [ARGS]", "nested":[1,{"ok":true}]}')
                    + call("store", '{"value":"quote: \\" ; slash: \\\\"}')
                    + call("lookup", '{}'))
        expected = stream_view(parse(rendered))
        self.assertEqual(expected["starts"], ["lookup", "store", "lookup"])
        self.assertEqual(len(expected["finals"]), 3)
        for split in range(len(rendered) + 1):
            with self.subTest(split=split):
                got = stream_view(parse(rendered, chunks=[rendered[:split], rendered[split:]]))
                self.assertEqual(got, expected)
        self.assertEqual(stream_view(parse(rendered, chunks=list(rendered))), expected)

    def test_reasoning_close_and_all_markers_can_be_split(self):
        for close in ("[/THINK]", "</think>"):
            with self.subTest(close=close):
                rendered = "check" + close + call("lookup", '{"text":"ok"}')
                view = stream_view(parse(rendered, chunks=list(rendered), thinking=True))
                self.assertEqual(view["reasoning"], "check")
                self.assertEqual(view["finals"], [("lookup", {"text": "ok"})])
                self.assertNotIn("[TOOL_CALLS]", view["reasoning"])

    def test_content_and_optional_inter_call_whitespace(self):
        rendered = ("before" + call("lookup", '{}') + " \n" + call("store", '{"value":"x"}') + "after")
        view = stream_view(parse(rendered, chunks=list(rendered)))
        self.assertEqual(view["content"], "beforeafter")
        self.assertEqual(view["starts"], ["lookup", "store"])

    def test_non_streaming_mode_emits_only_complete_calls(self):
        events = parse(call("lookup", '{"limit":1}'), stream=False)
        self.assertEqual([event.kind for event in events], ["tool_call"])
        self.assertEqual(events[0].call.arguments, {"limit": 1})

    def test_malformed_unknown_and_truncated_calls_are_explicit_errors(self):
        cases = [
            call("missing", '{}'),
            "[TOOL_CALLS]lookup{}",
            call("lookup", '[1]'),
            call("lookup", '{"x":]'),
            call("lookup", '{bad}'),
            call("lookup", '{"x":1'),
            "[TOOL",
        ]
        for rendered in cases:
            with self.subTest(rendered=rendered):
                with self.assertRaisesRegex(Mistral5ToolError, "Mistral 5"):
                    parse(rendered, chunks=list(rendered))
        with self.assertRaisesRegex(Mistral5ToolError, "declared no tools"):
            parse(call("lookup", '{}'), tools=None)

    def test_cancellation_does_not_turn_an_unfinished_call_into_content(self):
        events = parse(call("lookup", '{"x":'), reason="cancel")
        self.assertEqual(stream_view(events)["content"], "")
        self.assertEqual(stream_view(events)["finals"], [])

    def test_forced_call_prefixes_use_the_same_parser(self):
        named = forced_call({"type": "function", "function": {"name": "lookup"}}, TOOLS,
                            mistral5_tools=True)
        required = forced_call("required", TOOLS, mistral5_tools=True)
        self.assertEqual(named, "[TOOL_CALLS]lookup[ARGS]")
        self.assertEqual(required, "[TOOL_CALLS]")
        self.assertEqual(stream_view(parse(named + '{"limit":1}'))["finals"],
                         [("lookup", {"limit": 1})])
        self.assertEqual(stream_view(parse(required + 'lookup[ARGS]{}'))["finals"], [("lookup", {})])

    def test_plain_vs_control_markers_do_not_leak_reasoning_or_fake_calls(self):
        parser = Mistral5OutputParser(thinking=True, tools=TOOLS, stream_tools=True)
        events = []
        events.extend(parser.feed_plain("Check </think>, [/THINK], [TOOL_CALLS], [ARGS] and [TOOL_CALLS] in docs."))
        events.extend(parser.feed_control("[/THINK]"))
        events.extend(parser.feed_plain("Answer mentions [TOOL_CALLS] literally."))
        events.extend(parser.feed_control("[TOOL_CALLS]"))
        events.extend(parser.feed_plain("lookup"))
        events.extend(parser.feed_control("[ARGS]"))
        events.extend(parser.feed_plain('{"text":"ok"}'))
        events.extend(parser.finish("stop"))
        view = stream_view(events)
        self.assertEqual(
            view["reasoning"],
            "Check </think>, [/THINK], [TOOL_CALLS], [ARGS] and [TOOL_CALLS] in docs.",
        )
        self.assertEqual(view["content"], "Answer mentions [TOOL_CALLS] literally.")
        self.assertEqual(view["finals"], [("lookup", {"text": "ok"})])


class RealTekkenDeltas(unittest.TestCase):
    REAL_MODEL = Path(os.environ.get(
        "STRATA_MISTRAL5_MODEL",
        "./models/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw"))

    @unittest.skipUnless((REAL_MODEL / "tekken.json").is_file(), "real Mistral 5 tekken.json not available")
    def test_checkpoint_control_ids_and_bpe_deltas_feed_the_same_parser(self):
        from tools.tekken_tokenizer import TekkenTokenizer
        tok = TekkenTokenizer.from_dir(self.REAL_MODEL)
        rendered = "reason[/THINK]" + call("lookup", '{"text":"[TOOL_CALLS] ]", "limit":2}')
        ids = tok.encode(rendered, parse_special=True)
        self.assertIn(tok.tool_calls_id, ids)
        self.assertIn(tok.args_id, ids)
        parser = Mistral5OutputParser(thinking=True, tools=TOOLS, stream_tools=True)
        detok = Detokenizer(tok)
        events = []
        for token_id in ids:
            events.extend(parser.feed(detok.push(token_id)))
        events.extend(parser.finish("stop"))
        view = stream_view(events)
        self.assertEqual(view["reasoning"], "reason")
        self.assertEqual(view["finals"], [("lookup", {"text": "[TOOL_CALLS] ]", "limit": 2})])
        self.assertEqual(view["content"], "")

    @unittest.skipUnless((REAL_MODEL / "tekken.json").is_file(), "real Mistral 5 tekken.json not available")
    def test_service_distinguishes_bpe_marker_text_from_control_ids(self):
        from tools.tekken_tokenizer import TekkenTokenizer
        tok = TekkenTokenizer.from_dir(self.REAL_MODEL)
        quoted = "Inspect </think> and [TOOL_CALLS], [ARGS] safely."
        plain_ids = tok.encode(quoted, parse_special=False, plain=[(0, len(quoted))])
        tail_ids = tok.encode('[/THINK][TOOL_CALLS]lookup[ARGS]{"text":"ok"}', parse_special=True)
        out_ids = plain_ids + tail_ids

        class ScriptedIdsEngine:
            def __init__(self, ids):
                self._ids = ids
                self.batch = 0
                self.eos_ids = set()
                self.last = {"generated": len(ids), "prompt_tokens": 8, "prompt_ms": 1.0,
                             "decode_ms": 1.0, "finish": "stop"}

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                yield from self._ids

        svc = Service(ScriptedIdsEngine(out_ids), tok,
                      ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja"), arch="mistral5")
        events = [x for kind, x in svc.run(tok.encode("Hi"), True, TOOLS, 128, {}, threading.Event())
                  if kind == "event"]
        view = stream_view(events)
        self.assertEqual(view["reasoning"], quoted)
        self.assertEqual(view["content"], "")
        self.assertEqual(view["finals"], [("lookup", {"text": "ok"})])


class MistralTokenizer(ByteTokenizer):
    is_mistral5 = True
    eos_token_id = 257


class RecordingEngine(MockEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls += 1
        yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)


def make_service(script="", arch="mistral5"):
    tok = MistralTokenizer()
    engine = RecordingEngine(tok, script, max_context=4096)
    svc = Service(engine, tok, ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja"), arch=arch)
    return svc, engine, tok


class ServiceContract(unittest.TestCase):
    def test_architecture_selects_the_parser_without_changing_other_families(self):
        mistral, _, _ = make_service(arch="mistral5")
        other, _, _ = make_service(arch="qwen4exp")
        fallback, _, _ = make_service(arch=None)
        self.assertTrue(mistral.is_mistral5)
        self.assertFalse(other.is_mistral5)
        self.assertEqual(other.template.caps, ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja").caps)
        self.assertTrue(fallback.is_mistral5)

    def test_service_and_openai_collection_return_calls_not_marker_content(self):
        rendered = call("lookup", '{"text":"[ARGS] ]"}') + call("store", '{"value":"x"}')
        svc, _, tok = make_service("[/THINK]" + rendered)
        tools = TOOLS
        req = {"model": "m"}
        chunks = list(openai_chunks(svc, req, tok.encode("Hi"), True, tools, 512, threading.Event()))
        result = openai_collect(chunks)
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIsNone(choice["message"]["content"])
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"]))
                          for c in choice["message"]["tool_calls"]],
                         [("lookup", {"text": "[ARGS] ]"}), ("store", {"value": "x"})])
        self.assertNotIn("[TOOL_CALLS]", json.dumps(choice["message"]))

    def test_forced_named_call_is_rendered_and_parsed(self):
        svc, engine, tok = make_service('{"limit":3}')
        prefix = forced_call({"type": "function", "function": {"name": "lookup"}}, TOOLS,
                             mistral5_tools=True)
        ids, thinking, _ = svc.prepare([{"role": "user", "content": "Hi"}], TOOLS,
                                       {"enable_thinking": False}, 512, force=prefix)
        self.assertFalse(thinking)
        self.assertTrue(tok.decode(ids).endswith("[TOOL_CALLS]lookup[ARGS]"))
        events = [x for kind, x in svc.run(ids, thinking, TOOLS, 512, {}, threading.Event(), force=prefix)
                  if kind == "event"]
        finals = [event.call for event in events if event.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in finals], [("lookup", {"limit": 3})])
        self.assertEqual(engine.calls, 1)

    def test_requested_logprobs_are_rejected_before_engine_generation(self):
        svc, engine, tok = make_service("ok")
        for req in ({"logprobs": True}, {"logprobs": True, "top_logprobs": 4}, {"logprobs": 2}):
            with self.subTest(req=req):
                with self.assertRaisesRegex(ValueError, "READY serial_lp"):
                    list(svc.run(tok.encode("Hi"), False, None, 8, req, threading.Event()))
        self.assertEqual(engine.calls, 0)
        svc.validate_family_request({"logprobs": False, "top_logprobs": 4})
        svc.validate_family_request({"logprobs": -1})
        for bad in ("yes", 1.0, []):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "logprobs must be"):
                svc.validate_family_request({"logprobs": bad})
        defaulted, defaulted_engine, defaulted_tok = make_service("ok")
        defaulted.sampling_defaults = {"logprobs": True}
        with self.assertRaisesRegex(ValueError, "READY serial_lp"):
            list(defaulted.run(defaulted_tok.encode("Hi"), False, None, 8, {}, threading.Event()))
        self.assertEqual(defaulted_engine.calls, 0)
        other, _, _ = make_service(arch="qwen4exp")
        other.validate_family_request({"logprobs": True, "top_logprobs": 4})


class HttpContract(unittest.TestCase):
    def setUp(self):
        self.services = []

    def tearDown(self):
        for httpd in self.services:
            httpd.shutdown()
            httpd.server_close()

    def start(self, script=""):
        svc, engine, _ = make_service(script)
        httpd = serve(svc, port=0)
        self.services.append(httpd)
        return svc, engine, f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, base, path, body):
        request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.read().decode()

    def tool_request(self, stream):
        return {
            "model": "m", "stream": stream, "reasoning_effort": False, "max_completion_tokens": 512,
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": "function", "function": tool} for tool in TOOLS],
        }

    def test_http_nonstream_and_sse_never_leak_tool_envelopes(self):
        rendered = call("lookup", '{"text":"ok"}') + call("store", '{"value":"[x]"}')
        _, _, base = self.start(rendered)
        status, body = self.post(base, "/v1/chat/completions", self.tool_request(False))
        self.assertEqual(status, 200, body)
        result = json.loads(body)
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(result["choices"][0]["message"]["tool_calls"]), 2)
        self.assertNotIn("[TOOL_CALLS]", body)

        status, body = self.post(base, "/v1/chat/completions", self.tool_request(True))
        self.assertEqual(status, 200, body)
        chunks = [json.loads(line[6:]) for line in body.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        result = openai_collect(chunks)
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual([c["function"]["name"] for c in result["choices"][0]["message"]["tool_calls"]],
                         ["lookup", "store"])
        self.assertNotIn("[TOOL_CALLS]", body)
        self.assertNotIn("[ARGS]", body)

    def test_http_logprobs_error_is_clear_even_when_stream_was_requested(self):
        _, engine, base = self.start("ok")
        requests = [
            ("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "Hi"}]}),
            ("/v1/responses", {"model": "m", "input": "Hi"}),
            ("/v1/messages", {"model": "m", "max_tokens": 8,
                              "messages": [{"role": "user", "content": "Hi"}]}),
        ]
        for path, body in requests:
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    status, response = self.post(base, path, {**body, "stream": stream,
                                                              "logprobs": True, "top_logprobs": 3})
                    self.assertEqual(status, 400, response)
                    error = json.loads(response)["error"]
                    self.assertIn("Mistral 5", error["message"])
                    self.assertIn("logprobs", error["message"])
                    if path == "/v1/chat/completions":
                        self.assertIn("READY serial_lp", error["message"])
                    else:
                        self.assertIn("only for OpenAI Chat Completions", error["message"])
        self.assertEqual(engine.calls, 0)


if __name__ == "__main__":
    unittest.main()
