"""Tests for setup.py's automatic rope configuration (§4 + §6): the factor derives from the FINAL context
actually served - RAM reductions first, then final / trained 262144 clamped at 1 - explicit
--rope-scaling/--rope-scale choices win verbatim, an explicit none is refused past the trained range, and
nothing turns on by itself inside it.  Pure functions - no GPU, no downloads, no prompts.

    python -m unittest tools.test_setup_rope
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup


class DerivedFactor(unittest.TestCase):
    """The formula itself: max(1.0, final / trained)."""

    def test_the_task_table(self):
        self.assertEqual(setup.derived_factor(131072), 1.0)
        self.assertEqual(setup.derived_factor(262144), 1.0)
        self.assertEqual(setup.derived_factor(393216), 1.5)
        self.assertEqual(setup.derived_factor(524288), 2.0)

    def test_free_form_contexts_get_the_exact_ratio(self):
        self.assertEqual(setup.derived_factor(600000), 600000 / 262144)
        self.assertGreater(setup.derived_factor(600000), 2.0)

    def test_the_clamp_is_what_keeps_128k_at_one(self):
        self.assertEqual(setup.derived_factor(131072), 1.0)


class ResolveRope(unittest.TestCase):
    def test_omitted_384k_gets_yarn_and_1_5(self):
        self.assertEqual(setup.resolve_rope(393216, None, None), ("yarn", 1.5))

    def test_omitted_512k_gets_yarn_and_2(self):
        self.assertEqual(setup.resolve_rope(524288, None, None), ("yarn", 2.0))

    def test_deterministic_for_yes(self):
        for _ in range(3):
            self.assertEqual(setup.resolve_rope(524288, None, None), ("yarn", 2.0))

    def test_omitted_method_with_an_explicit_factor(self):
        self.assertEqual(setup.resolve_rope(393216, None, 1.8), ("yarn", 1.8))

    def test_explicit_method_gets_the_derived_factor(self):
        self.assertEqual(setup.resolve_rope(524288, "linear", None), ("linear", 2.0))

    def test_explicit_method_and_factor_are_kept_verbatim(self):
        self.assertEqual(setup.resolve_rope(393216, "linear", 2.0), ("linear", 2.0))
        self.assertEqual(setup.resolve_rope(524288, "yarn", 1.5), ("yarn", 1.5))

    def test_an_explicit_override_survives_a_context_reduction(self):
        self.assertEqual(setup.resolve_rope(131072, "yarn", 2.0), ("yarn", 2.0))
        self.assertEqual(setup.resolve_rope(131072, "linear", 1.75), ("linear", 1.75))

    def test_explicit_none_past_trained_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            setup.resolve_rope(524288, "none", None)
        self.assertIn("262144", str(cm.exception))
        self.assertIn("yarn", str(cm.exception))

    def test_explicit_none_within_trained_is_the_stock_model(self):
        self.assertEqual(setup.resolve_rope(131072, "none", None), (None, None))

    def test_omitted_within_trained_adds_nothing(self):
        self.assertEqual(setup.resolve_rope(262144, None, None), (None, None))
        self.assertEqual(setup.resolve_rope(131072, None, None), (None, None))

    def test_a_scale_alone_within_trained_is_rejected(self):
        with self.assertRaises(ValueError):
            setup.resolve_rope(131072, None, 2.0)

    def test_a_chosen_method_within_trained_gets_factor_1(self):
        self.assertEqual(setup.resolve_rope(131072, "yarn", None), ("yarn", 1.0))
        self.assertEqual(setup.resolve_rope(262144, "linear", None), ("linear", 1.0))

    def test_512k_on_a_small_ram_machine_resolves_to_128k_factor_1(self):
        self.assertEqual(setup.resolve_rope(131072, "yarn", None), ("yarn", 1.0))

    def test_no_reduction_384k_and_512k_resolve_as_documented(self):
        self.assertEqual(setup.resolve_rope(393216, "yarn", None), ("yarn", 1.5))
        self.assertEqual(setup.resolve_rope(524288, "yarn", None), ("yarn", 2.0))

    def test_the_short_context_table(self):
        cases = [
            (131072, None, "yarn", 1.0),
            (262144, None, "yarn", 1.0),
            (393216, None, "yarn", 1.5),
            (524288, None, "yarn", 2.0),
            (131072, 2.0, "yarn", 2.0),
        ]
        for ctx, scale, method, want in cases:
            self.assertEqual(setup.resolve_rope(ctx, method, scale), (method, want), f"ctx {ctx}")

    def test_linear_gets_the_same_rule_as_yarn(self):
        self.assertEqual(setup.resolve_rope(131072, "linear", None), ("linear", 1.0))
        self.assertEqual(setup.resolve_rope(393216, "linear", None), ("linear", 1.5))


if __name__ == "__main__":
    unittest.main()
