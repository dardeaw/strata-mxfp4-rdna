"""Tests for setup.py's automatic rope configuration (v0.7.6: the trained length is the model's
native 1048576 - Qwen4-35B-A3B ships context_length 1048576 with no rope.scaling keys, so 512K/1M
need NO scaling; only past 1048576 does the factory add yarn). The factor derives from the FINAL
context actually served - RAM reductions first, then final / trained clamped at 1 - explicit
--rope-scaling/--rope-scale choices win verbatim, an explicit none is refused past the trained
range, and nothing turns on by itself inside it. Pure functions - no GPU, no downloads, no prompts.

    python -m unittest tools.test_setup_rope
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

TRAINED = 1048576


class DerivedFactor(unittest.TestCase):
    """The formula itself: max(1.0, final / trained)."""

    def test_the_task_table(self):
        self.assertEqual(setup.derived_factor(131072), 1.0)
        self.assertEqual(setup.derived_factor(262144), 1.0)
        self.assertEqual(setup.derived_factor(524288), 1.0)        # 512K is inside the native 1M
        self.assertEqual(setup.derived_factor(1048576), 1.0)       # exactly the trained range: 1
        self.assertEqual(setup.derived_factor(2097152), 2.0)       # 2M would need factor 2

    def test_free_form_contexts_get_the_exact_ratio(self):
        self.assertEqual(setup.derived_factor(600000), 1.0)        # inside the trained range: clamped
        self.assertEqual(setup.derived_factor(1572864), 1.5)

    def test_the_clamp_is_what_keeps_128k_at_one(self):
        self.assertEqual(setup.derived_factor(131072), 1.0)


class ResolveRope(unittest.TestCase):
    def test_invalid_explicit_factors_are_rejected(self):
        for ctx in (131072, 262144, 1048576):
            for method in (None, "none", "linear", "yarn"):
                for scale in (float("nan"), float("inf"), float("-inf"), -1.0, 0.0, 0.5):
                    with self.subTest(ctx=ctx, method=method, scale=scale):
                        with self.assertRaisesRegex(ValueError, r"--rope-scale.*finite.*>= 1"):
                            setup.resolve_rope(ctx, method, scale)

    def test_valid_explicit_factors_remain_verbatim(self):
        for ctx in (131072, 262144, 1048576):
            for method in ("linear", "yarn"):
                for scale in (1.0, 1.5, 4.0):
                    with self.subTest(ctx=ctx, method=method, scale=scale):
                        self.assertEqual(setup.resolve_rope(ctx, method, scale), (method, scale))

    # ---- the automatic flow: inside the native 1M nothing turns on; past it yarn with the derived factor
    def test_omitted_512k_and_1m_add_nothing(self):
        self.assertEqual(setup.resolve_rope(524288, None, None), (None, None))
        self.assertEqual(setup.resolve_rope(1048576, None, None), (None, None))

    def test_deterministic_for_yes(self):
        for _ in range(3):
            self.assertEqual(setup.resolve_rope(524288, None, None), (None, None))

    def test_omitted_past_trained_gets_yarn(self):
        self.assertEqual(setup.resolve_rope(2097152, None, None), ("yarn", 2.0))

    def test_omitted_method_with_an_explicit_factor_past_trained(self):
        self.assertEqual(setup.resolve_rope(2097152, None, 1.8), ("yarn", 1.8))

    # ---- explicit selections are respected, verbatim
    def test_explicit_method_gets_the_derived_factor(self):
        self.assertEqual(setup.resolve_rope(2097152, "linear", None), ("linear", 2.0))
        self.assertEqual(setup.resolve_rope(524288, "linear", None), ("linear", 1.0))

    def test_explicit_method_and_factor_are_kept_verbatim(self):
        self.assertEqual(setup.resolve_rope(2097152, "linear", 2.0), ("linear", 2.0))
        self.assertEqual(setup.resolve_rope(524288, "yarn", 1.5), ("yarn", 1.5))

    def test_an_explicit_override_survives_a_context_reduction(self):
        self.assertEqual(setup.resolve_rope(131072, "yarn", 2.0), ("yarn", 2.0))
        self.assertEqual(setup.resolve_rope(131072, "linear", 1.75), ("linear", 1.75))

    # ---- an explicit none past the trained range is refused with an explanation, not overridden
    def test_explicit_none_past_trained_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            setup.resolve_rope(2097152, "none", None)
        self.assertIn(str(TRAINED), str(cm.exception))
        self.assertIn("yarn", str(cm.exception))

    def test_explicit_none_within_trained_is_the_stock_model(self):
        self.assertEqual(setup.resolve_rope(524288, "none", None), (None, None))
        self.assertEqual(setup.resolve_rope(131072, "none", None), (None, None))

    # ---- inside the trained range nothing turns on by itself; a chosen method gets factor 1
    def test_omitted_within_trained_adds_nothing(self):
        for ctx in (131072, 262144, 524288, 1048576):
            self.assertEqual(setup.resolve_rope(ctx, None, None), (None, None))

    def test_a_scale_alone_within_trained_is_rejected(self):
        with self.assertRaises(ValueError):
            setup.resolve_rope(131072, None, 2.0)

    def test_a_chosen_method_within_trained_gets_factor_1(self):
        self.assertEqual(setup.resolve_rope(131072, "yarn", None), ("yarn", 1.0))
        self.assertEqual(setup.resolve_rope(524288, "linear", None), ("linear", 1.0))

    def test_the_short_context_table(self):
        cases = [
            (131072, None, "yarn", 1.0),
            (262144, None, "yarn", 1.0),
            (524288, None, "yarn", 1.0),
            (1048576, None, "yarn", 1.0),
            (2097152, None, "yarn", 2.0),
            (131072, 2.0, "yarn", 2.0),
        ]
        for ctx, scale, method, want in cases:
            self.assertEqual(setup.resolve_rope(ctx, method, scale), (method, want), f"ctx {ctx}")

    def test_linear_gets_the_same_rule_as_yarn(self):
        self.assertEqual(setup.resolve_rope(131072, "linear", None), ("linear", 1.0))
        self.assertEqual(setup.resolve_rope(524288, "linear", None), ("linear", 1.0))
        self.assertEqual(setup.resolve_rope(2097152, "linear", None), ("linear", 2.0))


if __name__ == "__main__":
    unittest.main()
