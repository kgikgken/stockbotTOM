"""Morning strategy inputs (docs/STRATEGY.md §3, T-S1)."""
import json
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

from . import _path  # noqa: F401
from stockbot.strategy import inputs as inp

ROOT = Path(__file__).resolve().parents[1]
HOLIDAYS = {date(2026, 12, 31), date(2027, 1, 1), date(2027, 1, 11)}


def jst(y, m, d, hh, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=inp.JST)


class TestTargetDate(unittest.TestCase):
    def test_before_cutoff_on_business_day_is_today(self):
        self.assertEqual(inp.target_date(jst(2026, 12, 14, 6, 37), HOLIDAYS), date(2026, 12, 14))

    def test_from_15_is_next_business_day(self):
        self.assertEqual(inp.target_date(jst(2026, 12, 14, 14, 59), HOLIDAYS), date(2026, 12, 14))
        self.assertEqual(inp.target_date(jst(2026, 12, 14, 15, 0), HOLIDAYS), date(2026, 12, 15))

    def test_friday_evening_is_monday(self):
        self.assertEqual(inp.target_date(jst(2026, 12, 11, 20, 0), HOLIDAYS), date(2026, 12, 14))

    def test_weekend_morning_is_monday(self):
        self.assertEqual(inp.target_date(jst(2026, 12, 12, 6, 37), HOLIDAYS), date(2026, 12, 14))

    def test_year_end_and_long_weekend(self):
        # 12/30 evening -> skips 12/31, 1/1 and the weekend
        self.assertEqual(inp.target_date(jst(2026, 12, 30, 18, 0), HOLIDAYS), date(2027, 1, 4))
        # Friday 1/8 evening -> skips weekend and the Monday holiday 1/11
        self.assertEqual(inp.target_date(jst(2027, 1, 8, 18, 0), HOLIDAYS), date(2027, 1, 12))

    def test_previous_business_day(self):
        self.assertEqual(inp.previous_business_day(date(2027, 1, 4), HOLIDAYS), date(2026, 12, 30))
        self.assertEqual(inp.previous_business_day(date(2026, 12, 14), HOLIDAYS), date(2026, 12, 11))

    def test_business_days_inclusive(self):
        self.assertEqual(inp.business_days_inclusive(date(2026, 12, 14), date(2026, 12, 18), HOLIDAYS), 5)
        self.assertEqual(inp.business_days_inclusive(date(2026, 12, 14), date(2026, 12, 13), HOLIDAYS), 0)

    def test_repo_holiday_file_loads(self):
        h = inp.load_holidays(ROOT / "data" / "reference" / "tse_holidays.csv")
        self.assertIn(date(2027, 1, 1), h)


class TestFill(unittest.TestCase):
    def test_all_prompts_fill_without_leftovers(self):
        for name in ("stage1_market.md", "stage2_materials.md", "stage3_strategy.md"):
            text = (ROOT / "prompts" / name).read_text(encoding="utf-8")
            keys = inp.placeholders(text)
            out = inp.fill(text, {k: f"<{k}>" for k in keys})
            self.assertEqual(inp.placeholders(out), set(), name)

    def test_missing_value_raises(self):
        with self.assertRaises(KeyError):
            inp.fill("a {{NOW}} b {{TARGET_DATE}}", {"NOW": "x"})

    def test_values_are_not_rescanned(self):
        out = inp.fill("x {{A}}", {"A": "{{B}}"})
        self.assertEqual(out, "x {{B}}")

    def test_prompt_version(self):
        text = (ROOT / "prompts" / "stage3_strategy.md").read_text(encoding="utf-8")
        self.assertRegex(inp.prompt_version(text), r"^v\d+\.\d+$")
        self.assertEqual(inp.prompt_version("# no version"), "")


class TestRecentThemes(unittest.TestCase):
    def test_format_order_and_limit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i, day in enumerate(["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10",
                                     "2026-12-11", "2026-12-14"]):
                p = root / day
                p.mkdir()
                (p / "stage1.json").write_text(json.dumps({
                    "headlines": [f"h{i}", "b", "c"],
                    "themes": [{"name": f"テーマ{i}", "status": "新しい",
                                "sectors": ["機械", "電気機器"], "summary": "追い風"}]},
                    ensure_ascii=False), encoding="utf-8")
            (root / "2026-12-04").mkdir()
            (root / "2026-12-04" / "stage1.json").write_text("not json", encoding="utf-8")
            out = inp.recent_themes(root, date(2026, 12, 14)).splitlines()
            self.assertEqual(len(out), 5)
            self.assertTrue(out[0].startswith("- 2026-12-11：見出し「h4／b／c」"))
            self.assertIn("テーマ4（新しい・機械／電気機器）：追い風", out[0])
            self.assertTrue(out[-1].startswith("- 2026-12-07"))

    def test_empty(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(inp.recent_themes(Path(d), date(2026, 12, 14)), "（なし）")


class TestHoldingsAndBudget(unittest.TestCase):
    def test_holdings(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "holdings.csv"
            p.write_text(",".join(inp.HOLDINGS_COLUMNS) + "\n"
                         "7203,トヨタ自動車,2026-12-01,2500,100,上方修正,25日線割れ,2700,2400,2026-12-20\n"
                         ",空行,,,,,,,,\n", encoding="utf-8")
            rows = inp.load_holdings(p)
            self.assertEqual(len(rows), 1)
            self.assertEqual(inp.holdings_codes(rows), "7203")
            text = inp.holdings_text(rows)
            self.assertIn("買値 2500円", text)
            self.assertIn("損切りライン 2400円", text)
        self.assertEqual(inp.holdings_codes([]), "なし")
        self.assertEqual(inp.holdings_text([]), "なし")
        self.assertEqual(inp.load_holdings(Path("/nonexistent.csv")), [])

    def test_repo_holdings_header(self):
        header = (ROOT / "data" / "strategy" / "holdings.csv").read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(header.split(","), inp.HOLDINGS_COLUMNS)

    def test_budget(self):
        self.assertEqual(inp.budget_text(""), "100万円")
        self.assertEqual(inp.budget_text("500000"), "50万円")
        self.assertEqual(inp.budget_text("1,234,567"), "1,234,567円")
        self.assertEqual(inp.budget_yen("abc"), 1_000_000)


if __name__ == "__main__":
    unittest.main()
