"""CPU-only capability, strict-request and streamed/non-streamed Mistral 5 LP contract tests."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

from serve.frontend import ChatTemplate
from serve.server import (ByteTokenizer, MockEngine, ROOT, Service, StrataEngine, mistral5_logprobs,
                          openai_collect, openai_chunks, run_with_mcp, serve)


class MistralTokenizer(ByteTokenizer):
    is_mistral5 = True
    eos_token_id = 257


class CapableEngine(MockEngine):
    """Scripted serial engine which writes one adjacent LP record before every scripted token."""

    def __init__(self, *args, capable=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.serial_lp = capable
        self.batch = 0
        self.calls = 0
        self.seen_sampling = []
        self.yielded = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls += 1
        self.seen_sampling.append(dict(sampling))
        k = mistral5_logprobs(sampling)
        for token in self.script[:max_new]:
            if cancel.is_set():
                return
            if k is not None:
                sink = sampling.get("strata_logprobs")
                if isinstance(sink, list):
                    top = " ".join(f"{token}:{-0.5 - index / 10}" for index in range(k))
                    sink.append(f"LP {token} -0.25" + (" " + top if top else ""))
            self.yielded.append(token)
            yield token


def make_service(script="ok", *, capable=True, arch="mistral5"):
    tok = MistralTokenizer()
    engine = CapableEngine(tok, script, max_context=4096, capable=capable)
    svc = Service(engine, tok, ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja"), arch=arch)
    return svc, engine, tok


def request(logprobs=True, top=2, stream=False):
    return {"model": "m", "stream": stream, "logprobs": logprobs, "top_logprobs": top,
            "max_completion_tokens": 8, "messages": [{"role": "user", "content": "Hi"}]}


class StrictRequests(unittest.TestCase):
    def test_strict_counts_and_disabled_sentinels(self):
        self.assertIsNone(mistral5_logprobs({}))
        self.assertIsNone(mistral5_logprobs({"logprobs": False, "top_logprobs": 4}))
        self.assertIsNone(mistral5_logprobs({"logprobs": None}))
        self.assertIsNone(mistral5_logprobs({"logprobs": -1}))
        self.assertEqual(mistral5_logprobs({"logprobs": True}), 0)
        self.assertEqual(mistral5_logprobs({"logprobs": True, "top_logprobs": 20}), 20)
        self.assertEqual(mistral5_logprobs({"logprobs": 0}), 0)
        self.assertEqual(mistral5_logprobs({"logprobs": 20}), 20)
        bad = [
            {"logprobs": -2}, {"logprobs": 21}, {"logprobs": 1.0}, {"logprobs": "2"},
            {"logprobs": []}, {"logprobs": True, "top_logprobs": -1},
            {"logprobs": True, "top_logprobs": 21}, {"logprobs": True, "top_logprobs": 1.0},
            {"logprobs": True, "top_logprobs": True}, {"logprobs": True, "top_logprobs": "3"},
        ]
        for req in bad:
            with self.subTest(req=req), self.assertRaises(ValueError):
                mistral5_logprobs(req)

    def test_malformed_and_out_of_range_fail_before_generation(self):
        for req in ({"logprobs": 21}, {"logprobs": -2}, {"logprobs": 1.0},
                    {"logprobs": True, "top_logprobs": 21},
                    {"logprobs": True, "top_logprobs": True}):
            svc, engine, tok = make_service()
            with self.subTest(req=req), self.assertRaises(ValueError):
                list(openai_chunks(svc, req, tok.encode("Hi"), False, None, 8, threading.Event()))
            self.assertEqual(engine.calls, 0)

    def test_wire_count_is_not_clamped(self):
        self.assertEqual(StrataEngine.sampling_keys({"logprobs": True, "top_logprobs": 0}, True), " logprobs=0")
        self.assertEqual(StrataEngine.sampling_keys({"logprobs": 20}, True), " logprobs=20")
        self.assertEqual(StrataEngine.sampling_keys({"logprobs": -1}, True), "")
        self.assertEqual(StrataEngine.sampling_keys({}, True), "")


class CapabilityGate(unittest.TestCase):
    def test_batch_image_wire_routes_admission_and_decode_records(self):
        script = """
import sys
print("INFO batch_slots=2 slot_cache=1 logit_bias=1 batch_bias=1")
print("READY 4096 stop serial_lp batch_lp", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"): break
    fields = line.split()
    assert fields[0] == "BGENI" and "img_keys=abc" in fields and "logit_bias=1:-100" in fields
    assert "logprobs=1" in fields
    b = fields[1]
    print("LP 7 -1 7:-1")
    print("T 7")
    print("DONE 1 3 1.0 0.0 length 0 0 0")
    print("BADM", b, 1)
    print("BLP", b, "8 -2 8:-2")
    print("BT", b, 8)
    print("BDONE", b, "2 length 2.0", flush=True)
"""
        import subprocess
        real = subprocess.Popen
        with mock.patch("serve.server.subprocess.Popen",
                        lambda cmd, **kw: real([sys.executable, "-c", script], **kw)):
            engine = StrataEngine("strata", ["--batch", "2"])
        self.addCleanup(engine.unload)
        engine.is_mistral5 = True
        req = {"logprobs": 1, "logit_bias": {"1": -100}, "strata_img_keys": ["abc"], "strata_logprobs": []}
        tokens = list(engine.generate([1, 2, 3], 2, req, threading.Event(), embeddings="image.sve"))
        self.assertEqual(tokens, [7, 8])
        self.assertEqual([x.strip() for x in req["strata_logprobs"]], ["LP 7 -1 7:-1", "LP 8 -2 8:-2"])

    def test_batch_and_image_lp_require_native_capabilities(self):
        svc, engine, tok = make_service()
        engine.batch = 2
        engine.batch_lp = True
        engine.batch_vision = False
        req = {"logprobs": 2, "logit_bias": {"1": -100}, "strata_img_keys": ["0001", "abc"]}
        svc.validate_family_request(req, embeddings="images.bin")
        self.assertIn("logprobs=2 img_keys=0001,abc logit_bias=1:-100", StrataEngine.sampling_keys(req, True))
        engine.batch_vision = True
        with self.assertRaisesRegex(ValueError, "GENI"):
            svc.validate_family_request(req, embeddings="images.bin")
        engine.batch_lp = False
        with self.assertRaisesRegex(ValueError, "batch_lp"):
            svc.validate_family_request(req)

    def test_old_engine_and_batch_are_refused_before_generation(self):
        svc, engine, tok = make_service(capable=False)
        with self.assertRaisesRegex(ValueError, "READY serial_lp"):
            list(openai_chunks(svc, {"logprobs": 2}, tok.encode("Hi"), False, None, 8, threading.Event()))
        self.assertEqual(engine.calls, 0)

        svc, engine, tok = make_service()
        engine.batch = 2
        with self.assertRaisesRegex(ValueError, "batch/BGEN"):
            list(openai_chunks(svc, {"logprobs": 2}, tok.encode("Hi"), False, None, 8, threading.Event()))
        self.assertEqual(engine.calls, 0)

    def test_direct_bgen_path_cannot_promote_an_lp_request(self):
        engine = object.__new__(StrataEngine)
        engine.is_mistral5 = True
        engine.serial_lp = True
        engine.batch = 2
        with self.assertRaisesRegex(ValueError, "serial GEN only"):
            list(engine.generate_batched([1], 2, {"logprobs": 2}, threading.Event()))

    def test_geni_responses_anthropic_and_caller_run_are_refused(self):
        req = {"logprobs": True, "top_logprobs": 2}
        svc, engine, tok = make_service()
        with self.assertRaisesRegex(ValueError, "GENI"):
            svc.validate_family_request(req, embeddings="images.bin")
        for api in ("responses", "anthropic"):
            with self.subTest(api=api), self.assertRaisesRegex(ValueError, "Chat Completions"):
                list(svc.run(tok.encode("Hi"), False, None, 8, req, threading.Event(), api=api))
        self.assertEqual(engine.calls, 0)

        def caller_run():
            yield "done", {"finish": "stop", "completion_tokens": 0}

        with self.assertRaisesRegex(ValueError, "caller-supplied/MCP"):
            list(openai_chunks(svc, req, tok.encode("Hi"), False, None, 8, threading.Event(), run=caller_run()))
        hub = type("Hub", (), {"settings": {"max_rounds": 1}})()
        with self.assertRaisesRegex(ValueError, "caller-supplied/MCP"):
            list(run_with_mcp(svc, hub, [], None, {}, tok.encode("Hi"), False, 8, 8, req,
                              threading.Event(), set()))
        self.assertEqual(engine.calls, 0)

    def test_other_families_keep_the_generic_contract(self):
        svc, _, _ = make_service(arch="qwen4exp")
        svc.validate_family_request({"logprobs": True, "top_logprobs": 99})


class ChatResponses(unittest.TestCase):
    def test_streamed_and_nonstreamed_chat_carry_chosen_and_top_entries(self):
        for stream in (False, True):
            svc, engine, tok = make_service("ok")
            req = request(stream=stream)
            chunks = list(openai_chunks(svc, req, tok.encode("Hi"), False, None, 8, threading.Event()))
            result = openai_collect(chunks)
            with self.subTest(stream=stream):
                self.assertEqual(engine.calls, 1)
                self.assertEqual(result["choices"][0]["message"]["content"], "ok")
                content = result["choices"][0]["logprobs"]["content"]
                self.assertEqual(len(content), 2)
                for entry in content:
                    self.assertEqual(entry["logprob"], -0.25)
                    self.assertEqual(len(entry["top_logprobs"]), 2)
                    self.assertEqual(entry["top_logprobs"][0]["token"], entry["token"])
                if stream:
                    self.assertTrue(any((chunk["choices"][0].get("logprobs") or {}) for chunk in chunks))

    def test_lp_defaults_open_a_sink_and_request_false_overrides_them(self):
        svc, engine, tok = make_service("ok")
        svc.sampling_defaults = {"logprobs": True, "top_logprobs": 2}
        result = openai_collect(list(openai_chunks(svc, {}, tok.encode("Hi"), False, None, 8, threading.Event())))
        self.assertEqual(engine.calls, 1)
        self.assertEqual(len(result["choices"][0]["logprobs"]["content"]), 2)

        svc, engine, tok = make_service("ok")
        svc.sampling_defaults = {"logprobs": True, "top_logprobs": 2}
        result = openai_collect(list(openai_chunks(svc, {"logprobs": False}, tok.encode("Hi"), False, None, 8,
                                                   threading.Event())))
        self.assertEqual(engine.calls, 1)
        self.assertNotIn("logprobs", result["choices"][0])

    def test_lp_off_is_byte_identical_at_the_response_contract(self):
        results = []
        for req in ({}, {"logprobs": -1}, {"logprobs": False, "top_logprobs": 4}):
            svc, engine, tok = make_service("ok")
            chunks = list(openai_chunks(svc, req, tok.encode("Hi"), False, None, 8, threading.Event()))
            result = openai_collect(chunks)
            self.assertNotIn("logprobs", result["choices"][0])
            results.append((result["choices"], result["usage"], engine.yielded))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])


class HttpGate(unittest.TestCase):
    def setUp(self):
        self.services = []

    def tearDown(self):
        for httpd in self.services:
            httpd.shutdown()
            httpd.server_close()

    def start(self):
        svc, engine, _ = make_service("ok")
        httpd = serve(svc, port=0)
        self.services.append(httpd)
        return engine, f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, base, path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.read().decode()

    def test_capable_chat_succeeds_but_other_apis_fail_before_sse(self):
        engine, base = self.start()
        for stream in (False, True):
            status, body = self.post(base, "/v1/chat/completions", request(stream=stream))
            self.assertEqual(status, 200, body)
            if stream:
                chunks = [json.loads(line[6:]) for line in body.splitlines()
                          if line.startswith("data: ") and line != "data: [DONE]"]
                result = openai_collect(chunks)
            else:
                result = json.loads(body)
            self.assertIn("logprobs", result["choices"][0])
        calls = engine.calls
        for path, body in (
            ("/v1/responses", {"model": "m", "input": "Hi", "logprobs": True, "top_logprobs": 2}),
            ("/v1/messages", {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "Hi"}],
                              "logprobs": True, "top_logprobs": 2}),
        ):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    status, response = self.post(base, path, {**body, "stream": stream})
                    self.assertEqual(status, 400, response)
                    self.assertNotIn("text/event-stream", response)
                    self.assertIn("Chat Completions", json.loads(response)["error"]["message"])
        self.assertEqual(engine.calls, calls)


@unittest.skipUnless(os.environ.get("STRATA_M5_SERVER_REAL") == "1", "opt-in real checkpoint HTTP server execution")
class RealCheckpointServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = Path(os.environ.get("STRATA_M5_BINARY", ROOT / "build-qwen-exl3-hip" / "strata"))
        cls.model = Path(os.environ.get("STRATA_MISTRAL5_MODEL",
            "./models/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw"))
        if not cls.binary.is_file() or not (cls.model / "config.json").is_file():
            raise unittest.SkipTest("Mistral binary/checkpoint not available")
        from tools.tekken_tokenizer import TekkenTokenizer
        cls.tok = TekkenTokenizer.from_dir(cls.model)
        log = "/tmp/opencode/m5-lp-real-server-engine.log"
        cls.engine = StrataEngine(str(cls.binary), [
            "--exl3", str(cls.model), "--max-context", "256", "--prefill", "64", "--spec", "0",
            "--peer-device", "1", "--reserve", "640", "--peer-reserve", "1700",
        ], cwd=str(ROOT), log=log)
        cls.svc = Service(cls.engine, cls.tok,
                          ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja"), arch="mistral5")
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "httpd"):
            cls.httpd.shutdown()
            cls.httpd.server_close()
        if hasattr(cls, "engine"):
            cls.engine.close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.read().decode()

    def test_real_streamed_nonstreamed_chat_and_api_gates(self):
        baseline = None
        for stream in (False, True):
            body = request(stream=stream)
            body.update({"max_completion_tokens": 4, "temperature": 0.0, "top_k": 0,
                         "reasoning_effort": False})
            status, response = self.post("/v1/chat/completions", body)
            self.assertEqual(status, 200, response)
            if stream:
                chunks = [json.loads(line[6:]) for line in response.splitlines()
                          if line.startswith("data: ") and line != "data: [DONE]"]
                self.assertTrue(any((chunk["choices"][0].get("logprobs") or {}) for chunk in chunks), response)
                result = openai_collect(chunks)
            else:
                result = json.loads(response)
            choice = result["choices"][0]
            content = choice["logprobs"]["content"]
            self.assertTrue(content, response)
            for entry in content:
                self.assertTrue(math.isfinite(entry["logprob"]))
                self.assertEqual(len(entry["top_logprobs"]), 2)
                self.assertTrue(all(math.isfinite(item["logprob"]) for item in entry["top_logprobs"]))
            current = (choice["message"], choice["finish_reason"])
            if baseline is None:
                baseline = current
            else:
                self.assertEqual(current, baseline)

        for path, body in (
            ("/v1/responses", {"model": "m", "input": "Hi", "logprobs": True, "top_logprobs": 2}),
            ("/v1/messages", {"model": "m", "max_tokens": 4,
                              "messages": [{"role": "user", "content": "Hi"}],
                              "logprobs": True, "top_logprobs": 2}),
        ):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    status, response = self.post(path, {**body, "stream": stream})
                    self.assertEqual(status, 400, response)
                    self.assertIn("Chat Completions", json.loads(response)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
