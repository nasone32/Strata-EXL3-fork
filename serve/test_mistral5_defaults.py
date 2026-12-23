"""CPU-only checks for family-scoped sampling and reasoning defaults."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
import threading
import unittest

from serve import responses as responses_api
from serve.frontend import anthropic_to_messages, openai_to_messages
from serve.server import (ByteTokenizer, ChatTemplate, MISTRAL5_DEFAULT_SAMPLING, MockEngine, QWEN_DEFAULT_SAMPLING,
                          QWEN_DEFAULT_REASONING_EFFORT, ROOT, Service, StrataEngine, clean_shared_defaults,
                          chat_template_path, family_reasoning_effort, family_sampling_defaults, mistral5_eos_ids)


class NemoChonkVisionTemplate(unittest.TestCase):
    def test_checkpoint_template_does_not_serialize_tool_images(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            hf = path / "chat_template.jinja"
            hf.write_text("[IMG]", encoding="utf-8")
            (path / "config.json").write_text('{"model_type":"nemochonk"}', encoding="utf-8")
            self.assertEqual(chat_template_path(path, {"arch": "qwen4exp"}), hf)
            template = ChatTemplate(chat_template_path(path, {"arch": "mistral5"}))
            image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            messages, tools, kwargs = openai_to_messages({"messages": [
                {"role": "user", "content": [image]},
                {"role": "assistant", "content": "ok", "reasoning_content": "old reasoning"},
                {"role": "tool", "content": [{"type": "text", "text": "shot:"}, image]},
                {"role": "user", "content": "next"},
            ]})
            kwargs["preserve_thinking"] = False
            prompt = template.render(messages, tools, **kwargs)
            self.assertIn("[INST][IMG][IMG_END][/INST]", prompt)
            self.assertIn("[TOOL_RESULTS]shot:[IMG][IMG_END][/TOOL_RESULTS]", prompt)
            self.assertNotIn("base64", prompt)
            self.assertNotIn("old reasoning", prompt)


class CaptureEngine(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)


class EffortTokenizer(ByteTokenizer):
    is_mistral5 = True

    def __init__(self, values=("low", "high", "max"), default="high"):
        super().__init__()
        self.eos_token_id = 2
        self.reasoning_effort_values = tuple(values)
        self.default_reasoning_effort = default
        self.model_settings_builder = {"reasoning_effort": {
            "type": "enum", "values": list(values), "default": default, "accepts_none": True,
        }}

    def resolve_reasoning_effort(self, value=None):
        value = self.default_reasoning_effort if value is None or value == "" else value
        if value not in self.reasoning_effort_values:
            raise ValueError(f"unsupported reasoning_effort {value!r}")
        return value


class EosTokenizer(ByteTokenizer):
    is_mistral5 = True

    def __init__(self, eos_token_id):
        super().__init__()
        self.eos_token_id = eos_token_id


class FamilyDefaults(unittest.TestCase):
    def test_mistral5_sampling_and_family_scoped_top_k_wire_contract(self):
        self.assertEqual(family_sampling_defaults({"arch": "mistral5"}), {
            "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005,
        })
        self.assertEqual(family_reasoning_effort({"arch": "mistral5"}), "high")
        keys = StrataEngine.sampling_keys(MISTRAL5_DEFAULT_SAMPLING, mistral5=True)
        self.assertIn(" temperature=1.0", keys)
        self.assertIn(" top_k=0", keys)
        self.assertIn(" min_p=0.005", keys)
        self.assertNotIn(" top_p=", keys)
        for value in (64, 100):
            with self.subTest(top_k=value):
                self.assertIn(" top_k=64", StrataEngine.sampling_keys({"top_k": value}, mistral5=True))
        self.assertIn(" top_k=1", StrataEngine.sampling_keys({"top_k": 1}, mistral5=True))
        for value in (0, 64, 100):
            with self.subTest(other_family_top_k=value):
                self.assertIn(" top_k=64", StrataEngine.sampling_keys({"top_k": value}))
                self.assertIn(" top_k=64", StrataEngine.sampling_keys({"top_k": value}, mistral5=False))

    def test_qwen_defaults_do_not_leak_to_other_families(self):
        for arch in ("qwen4exp", "qwen35moe"):
            with self.subTest(arch=arch):
                self.assertEqual(family_sampling_defaults({"arch": arch}), QWEN_DEFAULT_SAMPLING)
                self.assertEqual(family_reasoning_effort({"arch": arch}), QWEN_DEFAULT_REASONING_EFFORT)
        self.assertEqual(family_sampling_defaults({}), QWEN_DEFAULT_SAMPLING)
        for arch in ("mimo_v2", "something-else"):
            with self.subTest(arch=arch):
                self.assertEqual(family_sampling_defaults({"arch": arch}), {})
                self.assertIsNone(family_reasoning_effort({"arch": arch}))

    def test_explicit_config_values_win(self):
        cfg = {"arch": "mistral5", "reasoning_effort": "max",
               "sampling": {"temperature": 0.6, "top_p": 0.7, "top_k": 0, "min_p": 0.0}}
        self.assertEqual(family_reasoning_effort(cfg), "max")
        self.assertEqual(family_sampling_defaults(cfg), cfg["sampling"])
        for effort in ("low", "high", "max"):
            with self.subTest(effort=effort):
                self.assertEqual(family_reasoning_effort({"arch": "mistral5", "reasoning_effort": effort}), effort)
        with self.assertRaises(SystemExit):
            family_sampling_defaults({"arch": "qwen4exp", "sampling": {"top_k": 0}})
        self.assertEqual(clean_shared_defaults({"reasoning_effort": "max", "min_p": 0.005}),
                         {"reasoning_effort": "max", "min_p": 0.005})
        self.assertEqual(clean_shared_defaults({"top_k": 0}, mistral5=True), {"top_k": 0})
        with self.assertRaises(ValueError):
            clean_shared_defaults({"top_k": 0})

    def test_request_values_override_mistral5_defaults(self):
        tok = ByteTokenizer()
        engine = CaptureEngine(tok, "ok", max_context=128)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"),
                      sampling_defaults=family_sampling_defaults({"arch": "mistral5"}))
        request = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
        list(svc.run(tok.encode("hi"), False, None, 1, request, threading.Event()))
        self.assertEqual(engine.sampling, request)

    def test_low_high_max_survive_frontend_and_rendering(self):
        tok = EffortTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja"))
        for effort in ("low", "high", "max"):
            for api, req in (("openai", {"reasoning_effort": effort}),
                             ("responses", {"reasoning": {"effort": effort}}),
                             ("anthropic", {"output_config": {"effort": effort}})):
                with self.subTest(effort=effort, api=api):
                    req = {**req, "messages": [{"role": "user", "content": "Hi"}]}
                    if api == "openai":
                        _, _, mapped = openai_to_messages(req)
                    elif api == "anthropic":
                        _, _, mapped = anthropic_to_messages(req)
                    else:
                        mapped = responses_api.template_kwargs(req, {})
                    kwargs = svc.family_template_kwargs(req, mapped, api)
                    self.assertEqual(kwargs["reasoning_effort"], effort)
                    self.assertIs(kwargs["model_settings_builder"], tok.model_settings_builder)
                    prompt = svc.render_prompt([{"role": "user", "content": "Hi"}], None, kwargs)
                    self.assertIn(f'"reasoning_effort": "{effort}"', prompt)
        with self.assertRaisesRegex(ValueError, "unsupported reasoning_effort"):
            svc.family_template_kwargs({"reasoning_effort": "medium"},
                                       {"reasoning_effort": "medium"}, "openai")

    def test_default_dicts_are_copied(self):
        defaults = family_sampling_defaults({"arch": "mistral5"})
        defaults["temperature"] = 0.0
        self.assertEqual(MISTRAL5_DEFAULT_SAMPLING["temperature"], 1.0)


class Mistral5Eos(unittest.TestCase):
    def service(self, eos_token_id):
        tok = EosTokenizer(eos_token_id)
        engine = MockEngine(tok, "ok")
        engine.eos_ids = {248044, 248046}
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja"))
        return svc, engine

    def test_loaded_tokenizer_declaration_drives_service_and_engine_stop_ids(self):
        svc, engine = self.service(7)
        self.assertEqual(svc.stop_ids, {7})
        self.assertEqual(engine.eos_ids, {7})
        self.assertEqual(mistral5_eos_ids(svc.tok), {7})

    def test_missing_or_invalid_declaration_is_not_replaced_by_id_2(self):
        for value in (None, True, -1, 2.0, "2", []):
            with self.subTest(eos_token_id=value), self.assertRaisesRegex(ValueError, "eos_token_id"):
                mistral5_eos_ids(EosTokenizer(value))

    REAL_MODEL = Path(os.environ.get(
        "STRATA_MISTRAL5_MODEL",
        "./models/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw",
    ))

    @unittest.skipUnless((REAL_MODEL / "tekken.json").is_file(), "real Mistral 5 tekken.json not available")
    def test_real_checkpoint_declares_and_uses_eos_2(self):
        from tools.tekken_tokenizer import TekkenTokenizer
        tok = TekkenTokenizer.from_dir(self.REAL_MODEL)
        self.assertEqual(tok.eos_token_id, 2)
        engine = MockEngine(tok, "ok")
        engine.eos_ids = {999}
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja"))
        self.assertEqual(svc.stop_ids, {2})
        self.assertEqual(engine.eos_ids, {2})


class Mistral5SystemTemplate(unittest.TestCase):
    def test_system_and_developer_render_in_order_without_sandbox_list_mutation(self):
        template = ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja")
        prompt = template.render([
            {"role": "system", "content": "  System one  "},
            {"role": "developer", "content": [{"type": "text", "text": "Developer two"}]},
            {"role": "system", "content": "   "},
            {"role": "user", "content": "Hi"},
        ])
        self.assertEqual(
            prompt,
            '<s>[SYSTEM_PROMPT]System one\n\nDeveloper two[/SYSTEM_PROMPT]'
            '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]',
        )


if __name__ == "__main__":
    unittest.main()
