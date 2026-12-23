"""CPU-only chat-template tests for Mistral 5's Tekken v15 model settings.

Run with: .venv/bin/python -m unittest tools.test_mistral5_template -v
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
from serve import responses as responses_api


UNSET = object()
CHECKPOINT_BUILDER = {
    "reasoning_effort": {
        "type": "enum",
        "accepts_none": True,
        "default": "high",
        "values": ["low", "high", "max"],
    },
    "json_schema": {"type": "json_schema", "accepts_none": False, "default": None},
}


class Mistral5TemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = ChatTemplate(ROOT / "serve" / "chat_template_mistral5.jinja")
        cls.messages = [{"role": "user", "content": "Hello"}]

    def render(self, *, effort=UNSET, builder=UNSET, enable_thinking=UNSET, messages=None):
        kwargs = {}
        if effort is not UNSET:
            kwargs["reasoning_effort"] = effort
        if builder is not UNSET:
            kwargs["model_settings_builder"] = builder
        if enable_thinking is not UNSET:
            kwargs["enable_thinking"] = enable_thinking
        return self.template.render(self.messages if messages is None else messages, **kwargs)

    def settings(self, prompt):
        blocks = re.findall(r"\[MODEL_SETTINGS\](.*?)\[/MODEL_SETTINGS\]", prompt, re.S)
        self.assertEqual(len(blocks), 1, prompt)
        return json.loads(blocks[0])

    def test_default_prompt_is_byte_identical_to_the_checkpoint_format(self):
        self.assertEqual(
            self.render(),
            '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hello[/INST][THINK]',
        )
        self.assertEqual(self.settings(self.render(effort=None)), {"reasoning_effort": "high"})
        self.assertEqual(self.settings(self.render(effort="")), {"reasoning_effort": "high"})

    def test_low_high_and_max_are_preserved_with_or_without_checkpoint_builder(self):
        for builder in (UNSET, CHECKPOINT_BUILDER):
            for effort in ("low", "high", "max"):
                with self.subTest(builder=builder is not UNSET, effort=effort):
                    prompt = self.render(effort=effort, builder=builder)
                    self.assertEqual(self.settings(prompt), {"reasoning_effort": effort})
                    self.assertIn(f'"reasoning_effort": "{effort}"', prompt)

    def test_unsupported_efforts_raise_instead_of_collapsing_to_high(self):
        for builder in (UNSET, CHECKPOINT_BUILDER):
            for effort in ("medium", "xhigh", "ultra", " ", False, 0):
                with self.subTest(builder=builder is not UNSET, effort=effort):
                    with self.assertRaisesRegex(ValueError, "reasoning_effort"):
                        self.render(effort=effort, builder=builder)

    def test_checkpoint_builder_controls_default_and_supported_values(self):
        builder = {"reasoning_effort": {"default": "max", "values": ["low", "max"]}}
        self.assertEqual(self.settings(self.render(builder=builder)), {"reasoning_effort": "max"})
        self.assertEqual(self.settings(self.render(builder=builder, effort="low")),
                         {"reasoning_effort": "low"})
        self.assertEqual(self.settings(self.render(builder=builder, effort="max")),
                         {"reasoning_effort": "max"})
        with self.assertRaisesRegex(ValueError, "low, max"):
            self.render(builder=builder, effort="high")

    def test_checkpoint_without_reasoning_setting_omits_it_and_rejects_requests_for_it(self):
        builder = {"json_schema": CHECKPOINT_BUILDER["json_schema"]}
        prompt = self.render(builder=builder)
        self.assertNotIn("[MODEL_SETTINGS]", prompt)
        self.assertEqual(prompt, "<s>[INST]Hello[/INST][THINK]")
        for effort in ("low", "high", "max", False):
            with self.subTest(effort=effort), self.assertRaisesRegex(ValueError, "not supported"):
                self.render(builder=builder, effort=effort)

    def test_existing_thinking_off_and_history_rendering_are_unchanged(self):
        self.assertEqual(self.render(enable_thinking=False), "<s>[INST]Hello[/INST][THINK][/THINK]")
        messages = [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Answer", "reasoning_content": "Because"},
            {"role": "user", "content": "Second"},
        ]
        prompt = self.render(messages=messages, effort="max")
        self.assertEqual(self.settings(prompt), {"reasoning_effort": "max"})
        self.assertEqual(prompt.count("[MODEL_SETTINGS]"), 1)
        self.assertIn("<s>[MODEL_SETTINGS]", prompt)
        self.assertIn("[INST]First[/INST][THINK]Because[/THINK]Answer</s>[INST]Second[/INST][THINK]", prompt)

    def test_mid_conversation_system_message_preserves_prefix(self):
        base = [
            {"role": "system", "content": "Base system"},
            {"role": "developer", "content": "Extra rules"},
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Answer"},
        ]
        before = self.template.render(base, add_generation_prompt=False)
        after = self.template.render(
            base + [
                {"role": "system", "content": "Catalog updated"},
                {"role": "user", "content": "Second"},
            ],
            add_generation_prompt=True,
        )
        self.assertTrue(after.startswith(before), (before, after))
        self.assertEqual(
            after[len(before):],
            "[SYSTEM_PROMPT]Catalog updated[/SYSTEM_PROMPT][INST]Second[/INST][THINK]",
        )
        self.assertTrue(after.startswith("<s>[SYSTEM_PROMPT]Base system\n\nExtra rules[/SYSTEM_PROMPT]"))

    def test_preserve_thinking_false_reaches_template_across_all_dialects(self):
        openai_req = {
            "messages": [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Answer", "reasoning_content": "Secret chain"},
                {"role": "user", "content": "Second"},
            ],
            "chat_template_kwargs": {"preserve_thinking": False},
        }
        msgs, tools, kw = openai_to_messages(openai_req)
        self.assertIs(kw.get("preserve_thinking"), False)
        rendered = self.template.render(msgs, tools=tools, **kw)
        self.assertNotIn("Secret chain", rendered)
        self.assertIn("[INST]First[/INST]Answer</s>[INST]Second[/INST][THINK]", rendered)

        anthropic_req = {
            "messages": [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Secret chain"},
                    {"type": "text", "text": "Answer"},
                ]},
                {"role": "user", "content": "Second"},
            ],
            "chat_template_kwargs": {"preserve_thinking": False},
        }
        amsgs, atools, akw = anthropic_to_messages(anthropic_req)
        self.assertIs(akw.get("preserve_thinking"), False)
        self.assertNotIn("Secret chain", self.template.render(amsgs, tools=atools, **akw))

        rkw = responses_api.template_kwargs({"chat_template_kwargs": {"preserve_thinking": False}}, {})
        self.assertIs(rkw.get("preserve_thinking"), False)

    def test_responses_preservation_default_and_override(self):
        shared = {"preserve_reasoning": False}
        self.assertIs(responses_api.template_kwargs({}, shared)["preserve_thinking"], False)
        req = {"chat_template_kwargs": {"preserve_thinking": True}}
        self.assertIs(responses_api.template_kwargs(req, shared)["preserve_thinking"], True)

    def test_invalid_builder_is_not_silently_ignored(self):
        for builder in ([], {"reasoning_effort": []},
                        {"reasoning_effort": {"type": "enum", "values": ["high"], "default": "max"}}):
            with self.subTest(builder=builder), self.assertRaises(ValueError):
                self.render(builder=builder)


if __name__ == "__main__":
    unittest.main()
