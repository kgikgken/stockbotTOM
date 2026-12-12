"""Format checks (docs/STRATEGY.md §4, T-S3)."""
import copy
import json
import unittest
from datetime import date
from pathlib import Path

from . import _path  # noqa: F401
from stockbot.strategy import validate as val

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "prompts"
FIX = ROOT / "tests" / "fixtures" / "strategy"
TARGET = date(2026, 12, 14)


def fixture(name):
    text = (FIX / name).read_text(encoding="utf-8")
    return json.loads(text.replace("__TARGET__", "2026-12-14").replace("__ASOF__", "2026-12-11"))


class TestSchemas(unittest.TestCase):
    def test_fixtures_pass(self):
        s1, s2, s3 = fixture("stage1.json"), fixture("stage2.json"), fixture("stage3.json")
        self.assertEqual(val.validate_stage("stage1", s1, TARGET, PROMPTS)["errors"], [])
        self.assertEqual(val.validate_stage("stage2", s2, TARGET, PROMPTS)["errors"], [])
        r = val.validate_stage("stage3", s3, TARGET, PROMPTS, s1=s1, s2=s2)
        self.assertEqual(r["errors"], [])

    def test_missing_field_and_bad_enum(self):
        s2 = fixture("stage2.json")
        del s2["materials"][0]["direction"]
        s2["materials"][0]["type"] = "なんとなく良い"
        errs = val.validate_stage("stage2", s2, TARGET, PROMPTS)["errors"]
        self.assertTrue(any("direction" in e for e in errs))
        self.assertTrue(any("type" in e for e in errs))

    def test_date_mismatch(self):
        s1 = fixture("stage1.json")
        s1["date"] = "2026-12-11"
        errs = val.validate_stage("stage1", s1, TARGET, PROMPTS)["errors"]
        self.assertTrue(any("date が対象の営業日と違う" in e for e in errs))

    def test_none_is_unreadable(self):
        self.assertEqual(val.validate_stage("stage1", None, TARGET, PROMPTS)["errors"], ["JSONとして読めない"])


class TestCrossChecks(unittest.TestCase):
    def test_pick_must_come_from_stage2(self):
        s1, s2, s3 = fixture("stage1.json"), fixture("stage2.json"), fixture("stage3.json")
        bad = copy.deepcopy(s3)
        bad["picks"][0]["code"] = "9999"
        errs = val.validate_stage("stage3", bad, TARGET, PROMPTS, s1=s1, s2=s2)["errors"]
        self.assertTrue(any("9999 が②の materials にない" in e for e in errs))

    def test_unknown_ids(self):
        s1, s2, s3 = fixture("stage1.json"), fixture("stage2.json"), fixture("stage3.json")
        s3["picks"][0]["material_ids"] = ["M9"]
        s3["picks"][0]["theme_id"] = "T9"
        errs = val.validate_stage("stage3", s3, TARGET, PROMPTS, s1=s1, s2=s2)["errors"]
        self.assertTrue(any("M9" in e for e in errs))
        self.assertTrue(any("T9" in e for e in errs))

    def test_picks_without_stage2(self):
        s3 = fixture("stage3.json")
        errs = val.validate_stage("stage3", s3, TARGET, PROMPTS, s1=None, s2=None)["errors"]
        self.assertTrue(any("②の出力がないのに picks がある" in e for e in errs))

    def test_unlisted_code_is_warning_only(self):
        s2 = fixture("stage2.json")
        r = val.validate_stage("stage2", s2, TARGET, PROMPTS, listed_codes={"7203"})
        self.assertTrue(r["ok"])
        self.assertTrue(r["warnings"])

    def test_duplicate_overnight_item(self):
        s1 = fixture("stage1.json")
        s1["overnight"].append(dict(s1["overnight"][0]))
        errs = val.validate_stage("stage1", s1, TARGET, PROMPTS)["errors"]
        self.assertTrue(any("重複" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
