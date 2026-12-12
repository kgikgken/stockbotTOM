"""Reviewer summary, eval log (docs/STRATEGY.md §7, T-S6) and LINE text (§8.2, T-S7)."""
import csv
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from . import _path  # noqa: F401
from stockbot.strategy import judge as jd
from stockbot.strategy import message as msg

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "strategy"


class TestJudge(unittest.TestCase):
    def test_prompt_fills_mode_b_fields_only(self):
        judge_md = (ROOT / "prompts" / "judge.md").read_text(encoding="utf-8")
        p = jd.build_prompt(judge_md, "S3TEMPLATE", '{"a":1}', '{"b":2}', '{"c":3}')
        self.assertEqual(p.count(jd.PASTE_MARKER), 1)
        for label in ("【プロンプト③】", "【出力①】", "【出力②】", "【出力③】"):
            self.assertEqual(p.count(label), judge_md.count(label), label)
        self.assertNotIn("【出力X】\n\n【出力Y】", p.split(jd.PASTE_MARKER)[1])
        self.assertTrue(p.rstrip().endswith("}"))

    def test_summary_from_fixture(self):
        obj, errors = jd.parse_summary((FIX / "judge.txt").read_text(encoding="utf-8"))
        self.assertEqual(errors, [])
        self.assertEqual(obj["total"], 16)

    def test_summary_errors(self):
        self.assertEqual(jd.summary_errors(None), ["末尾のJSONが読めない"])
        bad = {"verdict": "優", "total": 15, "scores": [2] * 10, "cutoff": "no",
               "facts_checked": 1, "facts_wrong": 0, "facts_unverified": 0}
        errs = jd.summary_errors(bad)
        self.assertTrue(any("verdict" in e for e in errs))
        self.assertTrue(any("合計と違う" in e for e in errs))
        self.assertTrue(any("cutoff" in e for e in errs))

    def test_eval_log_one_row_per_day(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "strategy" / "eval_log.csv"
            jd.append_eval_log(p, {"date": "2026-12-15", "total": 14, "scores": [1] * 10})
            jd.append_eval_log(p, {"date": "2026-12-14", "total": 12})
            jd.append_eval_log(p, {"date": "2026-12-15", "total": 16})
            with p.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([r["date"] for r in rows], ["2026-12-14", "2026-12-15"])
            self.assertEqual(rows[1]["total"], "16")
            self.assertEqual(list(rows[0]), jd.EVAL_COLUMNS)


class TestMessage(unittest.TestCase):
    def s3(self):
        text = (FIX / "stage3.json").read_text(encoding="utf-8")
        return json.loads(text.replace("__TARGET__", "2026-12-14").replace("__ASOF__", "2026-12-11"))

    def test_normal_day(self):
        text = msg.build_message(date(2026, 12, 14), self.s3(), {"picks": []},
                                 {"verdict": "合格", "total": 16, "cutoff": False}, [], set())
        lines = text.splitlines()
        self.assertEqual(lines[0], "【朝の戦略・試験中】2026-12-14（月）")
        self.assertIn("優先", lines)
        self.assertIn("損切り 2,504円／目標① 2,900円／上値余地 +18.6%", text)
        self.assertIn("審査：合格 16／20（足切りなし）　計算違い 0件", text)
        self.assertTrue(text.endswith(msg.FOOTER))

    def test_flagged_pick(self):
        text = msg.build_message(date(2026, 12, 14), self.s3(), {"picks": []}, None, [], {"0000"})
        self.assertIn("0000 （例）銘柄名（計算違い）", text)
        self.assertIn("審査：なし　計算違い 1件", text)

    def test_unchecked_pick(self):
        text = msg.build_message(date(2026, 12, 14), self.s3(), {"picks": []}, None, [], set(), {"0000"})
        self.assertIn("0000 （例）銘柄名（未検算）", text)
        self.assertIn("計算違い 0件・未検算 1件", text)

    def test_zero_picks_and_failures(self):
        s3 = self.s3()
        s3["picks"] = []
        text = msg.build_message(date(2026, 12, 14), s3, None, None, ["②（時間切れ）"])
        self.assertIn("候補：なし", text)
        self.assertIn("止まった段：②（時間切れ）", text)
        text2 = msg.build_message(date(2026, 12, 14), None, None, None, ["調べる仕事の結果がない（failure）"])
        self.assertIn("止まった段：調べる仕事の結果がない（failure）", text2)

    def test_truncated_at_limit(self):
        s3 = self.s3()
        p = s3["picks"][0]
        s3["picks"] = [dict(p, rank=i, order_rule="長" * 400) for i in range(1, 30)]
        text = msg.build_message(date(2026, 12, 14), s3, None, None, [])
        self.assertLessEqual(len(text), msg.MAX_CHARS)
        self.assertIn(msg.TRUNCATED, text)
        self.assertTrue(text.endswith(msg.FOOTER))


if __name__ == "__main__":
    unittest.main()
