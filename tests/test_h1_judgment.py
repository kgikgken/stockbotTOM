"""scripts/h1_judgment.py のテスト（docs/PREREGISTRATION_H123.md §1.1・§1.2・§6・§7.1）。"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import h1_judgment as h1  # noqa: E402

EDGE = 0.9571422405634714


def _row(**kw) -> dict:
    base = {"ticker": "1111.T", "asof": "2026-10-01", "pattern": "double_bottom",
            "n_bars": 20, "entry_open": 100.0, "close_h": 104.0, "ret_h": 0.04,
            "target": 110.0, "pattern_low": 90.0, "breakout_h": 0.5,
            "reached_target_day": np.nan, "broke_stop_day": np.nan}
    base.update(kw)
    return base


class TestCountTest(unittest.TestCase):
    def test_h1_adds_one_test(self):
        self.assertEqual(h1.N_TESTS_TOTAL, 16)


class ReconstructPnlTest(unittest.TestCase):
    def _one(self, **kw) -> pd.Series:
        return h1.reconstruct_pnl(pd.DataFrame([_row(**kw)]), EDGE).iloc[0]

    def test_target_first_fills_at_target(self):
        r = self._one(reached_target_day=3)
        self.assertEqual(r["exit"], "target")
        self.assertAlmostEqual(r["pnl_pct"], 10.0)
        self.assertEqual(r["exit_day"], 3)

    def test_stop_first_fills_at_pattern_low(self):
        r = self._one(reached_target_day=5, broke_stop_day=2)
        self.assertEqual(r["exit"], "stop")
        self.assertAlmostEqual(r["pnl_pct"], -10.0)

    def test_same_day_is_stop(self):
        r = self._one(reached_target_day=4, broke_stop_day=4)
        self.assertEqual(r["exit"], "stop")
        self.assertAlmostEqual(r["pnl_pct"], -10.0)

    def test_neither_exits_at_last_close(self):
        r = self._one()
        self.assertEqual(r["exit"], "timeout")
        self.assertAlmostEqual(r["pnl_pct"], 4.0)
        self.assertEqual(r["exit_day"], 20)

    def test_entry_above_target_books_target_price(self):
        # s1.1 strict fill at the target even when the open is already above it
        r = self._one(entry_open=120.0, reached_target_day=1)
        self.assertAlmostEqual(r["pnl_pct"], (110.0 / 120.0 - 1.0) * 100.0)

    def test_no_target_or_no_bars_has_no_exit(self):
        self.assertTrue(math.isnan(self._one(target=np.nan)["pnl_pct"]))
        self.assertTrue(math.isnan(self._one(n_bars=0, entry_open=np.nan)["pnl_pct"]))

    def test_group_edge_is_inclusive(self):
        self.assertEqual(self._one(breakout_h=EDGE)["grp"], "Q5")
        self.assertEqual(self._one(breakout_h=EDGE - 1e-9)["grp"], "Q1-Q4")


class DecisionTest(unittest.TestCase):
    def test_welch(self):
        w = h1.welch(pd.Series([1.0, 2.0, 3.0]), pd.Series([4.0, 5.0, 6.0]))
        self.assertAlmostEqual(w["delta"], -3.0)
        self.assertAlmostEqual(w["se"], math.sqrt(2.0 / 3.0))
        self.assertLess(w["p"], 0.05)

    def test_verdict(self):
        self.assertEqual(h1.verdict(-5.0, 0.01), "支持")
        self.assertEqual(h1.verdict(-5.0, 0.20), "支持されない")
        self.assertEqual(h1.verdict(5.0, 0.01), "H1 と逆")


if __name__ == "__main__":
    unittest.main()
