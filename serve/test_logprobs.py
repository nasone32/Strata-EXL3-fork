"""OpenAI `logprobs` / `top_logprobs` on /v1/chat/completions: the request's K reaches the engine as logprobs=K, the
engine's "LP <id> <logprob> [id:logprob ...]" lines (BLP <slot> ... for a batch slot) become OpenAI items, each text
chunk carries the ones that arrived before it, and the collected reply merges them.

    python -m unittest serve.test_logprobs -v
"""
import unittest
from types import SimpleNamespace

from serve.server import ByteTokenizer, Event, StrataEngine, logprob_entry, lp_sink, openai_chunks, openai_collect, \
    structured_chunks, top_logprobs


class Request(unittest.TestCase):
    def test_k(self):
        self.assertIsNone(top_logprobs({}))
        self.assertIsNone(top_logprobs({"logprobs": False, "top_logprobs": 5}))
        self.assertEqual(top_logprobs({"logprobs": True}), 0)
        self.assertEqual(top_logprobs({"logprobs": True, "top_logprobs": 5}), 5)
        self.assertEqual(top_logprobs({"logprobs": True, "top_logprobs": 99}), 20)
        self.assertEqual(top_logprobs({"logprobs": True, "top_logprobs": -3}), 0)
        self.assertEqual(top_logprobs({"logprobs": True, "top_logprobs": True}), 0)   # a bool is not a count
        self.assertEqual(top_logprobs({"logprobs": 3}), 3)                            # legacy completions form
        self.assertIsNone(top_logprobs({"logprobs": -1}))

    def test_engine_key(self):
        self.assertNotIn("logprobs", StrataEngine.sampling_keys({}))
        self.assertIn(" logprobs=0", StrataEngine.sampling_keys({"logprobs": True}))
        self.assertIn(" logprobs=4", StrataEngine.sampling_keys({"logprobs": True, "top_logprobs": 4}))

    def test_sink(self):
        self.assertIsNone(lp_sink(None))
        self.assertIsNone(lp_sink({"logprobs": True}))
        got = []
        lp_sink({"strata_logprobs": got})("LP 1 -0.5\n")
        self.assertEqual(got, ["LP 1 -0.5\n"])


class Line(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()

    def test_entry(self):
        e = logprob_entry(self.tok, "LP 66 -0.25 66:-0.25 67:-1.5\n")
        self.assertEqual(e["token"], "B")
        self.assertEqual(e["bytes"], [66])
        self.assertEqual(e["logprob"], -0.25)
        self.assertEqual([(t["token"], t["logprob"]) for t in e["top_logprobs"]], [("B", -0.25), ("C", -1.5)])
        self.assertEqual(logprob_entry(self.tok, "LP 66 -0.25")["top_logprobs"], [])

    def test_unreadable_row(self):
        self.assertIsNone(logprob_entry(self.tok, "LP 66 nan"))
        self.assertIsNone(logprob_entry(self.tok, "LP"))


class Reply(unittest.TestCase):
    """openai_chunks with a run that writes LP lines into the request's sink before each token's text, as the engine
    generators do."""

    STOP = 2

    def svc(self, plan):
        def run(ids, thinking, tools, max_new, req, cancel, force=None):
            sink = req.get("strata_logprobs")
            for kind, tid, text in plan:
                if sink is not None:
                    sink.append(f"LP {tid} -0.5 {tid}:-0.5 {tid + 1}:-2.0")
                if text:
                    yield "event", Event(kind, text)
            yield "done", {"finish": "stop", "completion_tokens": len(plan)}
        return SimpleNamespace(run=run, tok=ByteTokenizer(), stop_ids={self.STOP}, model_for=lambda req: "m")

    def test_collected(self):
        svc = self.svc([("reasoning", 104, "h"), ("content", 79, "O"), ("content", 75, "K"), ("content", self.STOP, "")])
        req = {"logprobs": True, "top_logprobs": 2}
        out = openai_collect(openai_chunks(svc, req, [1], True, None, 8, None))
        lp = out["choices"][0]["logprobs"]
        self.assertEqual("".join(e["token"] for e in lp["content"]), "OK")          # the stop token is not listed
        self.assertEqual([e["token"] for e in lp["reasoning_content"]], ["h"])
        self.assertEqual(len(lp["content"][0]["top_logprobs"]), 2)

    def test_streamed_chunk_by_chunk(self):
        svc = self.svc([("content", 79, "O"), ("content", 75, "K")])
        cs = [c for c in openai_chunks(svc, {"logprobs": True}, [1], False, None, 8, None) if c]
        texts = [(c["choices"][0]["delta"].get("content"), c["choices"][0].get("logprobs")) for c in cs]
        self.assertEqual([t for t, _ in texts if t], ["O", "K"])
        self.assertEqual([lp["content"][0]["token"] for t, lp in texts if t], ["O", "K"])

    def test_structured(self):
        # response_format json_schema: the reply is buffered, validated and sent again as one chunk; its logprobs too
        svc = self.svc([("content", 123, "{"), ("content", 125, "}")])
        chunks = openai_chunks(svc, {"logprobs": True}, [1], False, None, 8, None)
        out = openai_collect(structured_chunks(chunks, SimpleNamespace(iter_errors=lambda value: iter(()))))
        self.assertEqual(out["choices"][0]["message"]["content"], "{}")
        self.assertEqual([e["token"] for e in out["choices"][0]["logprobs"]["content"]], ["{", "}"])

    def test_not_asked(self):
        svc = self.svc([("content", 79, "O")])
        req = {}
        out = openai_collect(openai_chunks(svc, req, [1], False, None, 8, None))
        self.assertNotIn("logprobs", out["choices"][0])
        self.assertNotIn("strata_logprobs", req)


if __name__ == "__main__":
    unittest.main()
