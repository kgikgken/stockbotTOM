"""Arithmetic check of stage 3 (docs/STRATEGY.md §6, T-S5).

The worked example of stage 3 (close 2,530 yen) must give zero differences;
breaking one number at a time must flag exactly that field.
"""
import copy
import json
import unittest
from datetime import date
from pathlib import Path

from . import _path  # noqa: F401
from stockbot.strategy import check as ck

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "strategy"
TARGET = date(2026, 12, 14)
HOLIDAYS = {date(2026, 12, 31), date(2027, 1, 1)}


def load(name):
    text = (FIX / name).read_text(encoding="utf-8")
    return json.loads(text.replace("__TARGET__", "2026-12-14").replace("__ASOF__", "2026-12-11"))


def run(s3, stock, budget=1_000_000):
    return ck.check_picks(s3, stock, target=TARGET, holidays=HOLIDAYS, budget_yen=budget)


class TestWorkedExample(unittest.TestCase):
    def setUp(self):
        self.s3 = load("stage3.json")
        self.stock = load("stock_data.json")

    def test_expected_values(self):
        exp, why = ck.expected_levels(self.s3["picks"][0], self.stock["0000"],
                                      target=TARGET, holidays=HOLIDAYS)
        self.assertEqual(why, "")
        self.assertEqual((exp["stop"], exp["kari"], exp["t1"], exp["buy_limit"], exp["t2"]),
                         (2504, 2721, 2900, 2662, 3000))
        self.assertAlmostEqual(exp["risk_reward"], 1.506, places=3)
        self.assertEqual((exp["entry_low"], exp["entry_high"]), (2530, 2662))

    def test_no_difference(self):
        r = run(self.s3, self.stock)
        self.assertEqual(r["mismatch_count"], 0, r)
        self.assertEqual(r["violation_count"], 0, r)
        self.assertEqual(ck.flagged_codes(r), set())

    def test_each_broken_field_is_flagged_alone(self):
        cases = {
            "stop": lambda p: p["stop_loss"].update(price=2490),
            "buy_limit": lambda p: p.update(buy_limit=2700),
            "t1": lambda p: p["targets"]["t1"].update(price=2800),
            "t2": lambda p: p["targets"]["t2"].update(price=3150),
            "risk_reward": lambda p: p.update(risk_reward=2.0),
            "upside_pct": lambda p: p.update(upside_pct=25.0),
            "entry_high": lambda p: p["entry"].update(high=2700),
        }
        for field, breaker in cases.items():
            s3 = copy.deepcopy(self.s3)
            breaker(s3["picks"][0])
            r = run(s3, self.stock)
            fields = [d["field"] for d in r["picks"][0]["diffs"]]
            self.assertEqual(fields, [field], field)

    def test_one_tick_is_tolerated(self):
        s3 = copy.deepcopy(self.s3)
        s3["picks"][0]["targets"]["t1"]["price"] = 2899
        self.assertEqual(run(s3, self.stock)["mismatch_count"], 0)

    def test_violations(self):
        stock = copy.deepcopy(self.stock)
        stock["0000"]["turnover_avg20"] = 5e7
        self.assertTrue(any("売買代金" in v for v in run(self.s3, stock)["picks"][0]["violations"]))
        self.assertTrue(any("予算" in v for v in run(self.s3, self.stock, budget=200_000)["picks"][0]["violations"]))
        stock2 = copy.deepcopy(self.stock)
        stock2["0000"]["next_earnings_date"] = "2026-12-17"
        r = run(self.s3, stock2)
        self.assertTrue(any("5営業日以内" in v for v in r["picks"][0]["violations"]))

    def test_unchecked_without_data(self):
        r = run(self.s3, {})
        self.assertEqual(r["unchecked_count"], 1)
        self.assertFalse(r["picks"][0]["checked"])


class TestOtherCategories(unittest.TestCase):
    row = {"close": 1000.0, "atr14": 25.0, "high20": 1080.0, "low20": 950.0,
           "ytd_high": 1200.0, "all_time_high": 1500.0, "ma25": 1010.0,
           "turnover_avg20": 5e8}

    def pick(self, **kw):
        p = {"code": "1111", "category": "優先", "is_fresh": False,
             "target_12m": {"base": 1300.0}}
        p.update(kw)
        return p

    def test_non_fresh_priority(self):
        exp, _ = ck.expected_levels(self.pick(), self.row, target=TARGET, holidays=HOLIDAYS)
        self.assertEqual(exp["stop"], 962)            # 1000 - 37.5, floored
        self.assertEqual(exp["t1"], 1080)             # 20-day high is >= 1000 + 25
        self.assertEqual(exp["t2"], 1200)             # YTD high >= 1080 + 25, <= base
        self.assertEqual((exp["entry_low"], exp["entry_high"]), (970, 1000))
        self.assertAlmostEqual(exp["risk_reward"], 80 / 38, places=3)
        self.assertIsNone(exp["buy_limit"])

    def test_close_resistance_is_skipped_and_cap_applies(self):
        row = dict(self.row, high20=1010.0, ytd_high=1010.0, all_time_high=None)
        exp, _ = ck.expected_levels(self.pick(), row, target=TARGET, holidays=HOLIDAYS)
        # 1010 is within one ATR -> broken; no other level -> midpoint 1150, capped at 1000 + 4 x 25
        self.assertEqual(exp["t1"], 1100)

    def test_rebound(self):
        exp, _ = ck.expected_levels(self.pick(category="リバウンド"), self.row,
                                    target=TARGET, holidays=HOLIDAYS)
        self.assertEqual(exp["stop"], 940)            # min(950 x 0.99, 1000 - 37.5) = 940.5
        self.assertEqual(exp["t1"], 1010)             # 25-day line above the close
        self.assertEqual(exp["entry_low"], 959)       # 950 x 1.01

    def test_entry_low_repaired_when_below_stop(self):
        row = dict(self.row, atr14=15.0)              # stop 977 > close x 0.97 = 970
        exp, _ = ck.expected_levels(self.pick(), row, target=TARGET, holidays=HOLIDAYS)
        self.assertEqual(exp["stop"], 977)
        self.assertEqual(exp["entry_low"], 988)       # midpoint of 977 and 1000

    def test_tick_of_each_price_level(self):
        # close 2,990 (tick 1); no resistance -> midpoint 3,145 sits above 3,000 (tick 5)
        row = dict(self.row, close=2990.0, atr14=60.0, high20=2995.0, ytd_high=2995.0,
                   all_time_high=None, ma25=2900.0)
        exp, _ = ck.expected_levels(self.pick(target_12m={"base": 3300.0}), row,
                                    target=TARGET, holidays=HOLIDAYS)
        self.assertEqual(exp["t1"], 3145)             # (2990 + 3300) / 2 = 3145, on the 5-yen grid
        exp2, _ = ck.expected_levels(self.pick(target_12m={"base": 3302.0}), row,
                                     target=TARGET, holidays=HOLIDAYS)
        self.assertEqual(exp2["t1"], 3145)            # 3146 floored to the 5-yen grid

    def test_rr_is_compared_before_rounding(self):
        exp = {"risk_reward": 1.5, "risk_reward_raw": 1.4996, "stop_pct": 3.0,
               "upside_pct": 20.0, "buy_limit": None, "earnings_within_days": None}
        v = ck.violations(exp, {"close": 1000, "turnover_avg20": 5e8}, {"target_12m": {"base": 1200}},
                          1_000_000)
        self.assertTrue(any("1.5未満" in x for x in v))

    def test_unchecked_codes(self):
        chk = {"picks": [{"code": "1", "checked": False, "diffs": [], "violations": []},
                         {"code": "2", "checked": True, "diffs": [{"field": "t1"}], "violations": []}]}
        self.assertEqual(ck.unchecked_codes(chk), {"1"})
        self.assertEqual(ck.flagged_codes(chk), {"2"})

    def test_estimated_earnings_moves_five_days_earlier(self):
        p = self.pick(earnings_basis="未発表。前年は 2026-01-30 に発表（https://example.com）")
        exp, _ = ck.expected_levels(p, self.row, target=date(2027, 1, 12), holidays=HOLIDAYS)
        self.assertEqual(exp["earnings_source"], "estimate")
        self.assertEqual(exp["earnings_date"], "2027-01-25")  # 2027-01-30 is Sat -> 5 bdays before


if __name__ == "__main__":
    unittest.main()
