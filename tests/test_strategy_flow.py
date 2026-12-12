"""DRYRUN end to end (docs/STRATEGY.md §1, §8, T-S8).

Claude is not called: the fixtures answer. Everything is written to a temporary
data directory; the LINE push is replaced by a recorder.
"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import _path  # noqa: F401
from stockbot.strategy import flow
from stockbot.strategy.runner import ClaudeCall

ROOT = Path(__file__).resolve().parents[1]


def env_for(tmp, **extra):
    e = {"STRATEGY_DRYRUN": "1", "DATA_DIR": str(tmp),
         "STRATEGY_PROMPTS_DIR": str(ROOT / "prompts"),
         "STRATEGY_REFERENCE_DIR": str(ROOT / "data" / "reference"),
         "STRATEGY_FIXTURES_DIR": str(ROOT / "tests" / "fixtures" / "strategy"),
         "STRATEGY_NOW": "2026-12-14T06:40:00+09:00", "GITHUB_OUTPUT": ""}
    e.update(extra)
    return e


def quiet(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        rc = fn(*a, **kw)
    return rc, buf.getvalue()


class TestDryrun(unittest.TestCase):
    def test_run_then_publish(self):
        with tempfile.TemporaryDirectory() as d:
            out_file = Path(d) / "gh_output"
            with mock.patch.dict(os.environ, env_for(d, GITHUB_OUTPUT=str(out_file)), clear=False):
                rc, log = quiet(flow.run_from_env)
                self.assertEqual(rc, 0, log)
                day = Path(d) / "strategy" / "2026-12-14"
                for name in ("stage1.json", "stage2.json", "stage3.json", "stock_data.json",
                             "check.json", "judge.md", "judge.json", "meta.json", "sector_data.txt"):
                    self.assertTrue((day / name).exists(), name)
                meta = json.loads((day / "meta.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["versions"]["stage3"][:1], "v")
                self.assertTrue(all(s["ok"] for s in meta["stages"].values()))
                self.assertIn("target=2026-12-14", out_file.read_text())

                sent = []
                env = flow.StrategyEnv.from_env()
                env.dryrun = False  # exercise the push path with a recorder
                rc2, log2 = quiet(flow.publish, env, push=lambda t: sent.append(t) or {"sent": True, "status": 200})
                self.assertEqual(rc2, 0, log2)
                self.assertTrue(sent[0].startswith("【朝の戦略・試験中】2026-12-14（月）"))
                self.assertIn("計算違い 0件", sent[0])
                self.assertTrue((Path(d) / "strategy" / "eval_log.csv").exists())

    def test_holiday_is_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            out_file = Path(d) / "gh_output"
            with mock.patch.dict(os.environ, env_for(d, STRATEGY_NOW="2026-12-12T06:40:00+09:00",
                                                    GITHUB_OUTPUT=str(out_file))):
                rc, log = quiet(flow.run_from_env)
            self.assertEqual(rc, 0)
            self.assertIn("休業日", log)
            self.assertIn("skipped=1", out_file.read_text())
            self.assertFalse((Path(d) / "strategy").exists())

    def test_failed_stage_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, env_for(d)):
                env = flow.StrategyEnv.from_env()
                run = flow.Run(env, log=lambda *_: None)
                good = run.caller

                def caller(prompt, **kw):
                    if flow.detect_stage(prompt) == "stage2":
                        return ClaudeCall(ok=False, error="時間切れ（40分）")
                    return good(prompt, **kw)

                run.caller = caller
                rc = run.execute()
                self.assertEqual(rc, 1)
                day = Path(d) / "strategy" / "2026-12-14"
                self.assertFalse((day / "stage2.json").exists())
                meta = json.loads((day / "meta.json").read_text(encoding="utf-8"))
                self.assertFalse(meta["stages"]["stage2"]["ok"])
                fails = flow.failures_from_meta(meta, "failure")
                self.assertTrue(any(f.startswith("②（時間切れ") for f in fails), fails)

    def test_crash_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, env_for(d)):
                run = flow.Run(flow.StrategyEnv.from_env(), log=lambda *_: None)

                def boom(codes):
                    raise RuntimeError("store broken")

                run.stock_data = boom
                rc, _ = quiet(run.execute)
            self.assertEqual(rc, 1)
            meta = json.loads((Path(d) / "strategy" / "2026-12-14" / "meta.json").read_text(encoding="utf-8"))
            self.assertIn("store broken", meta["stages"]["crash"]["errors"][0])
            self.assertTrue(meta["stages"]["stage1"]["ok"])
            fails = flow.failures_from_meta(meta, "failure")
            self.assertTrue(any(f.startswith("途中（RuntimeError") for f in fails), fails)

    def test_publish_ignores_outputs_of_another_run(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, env_for(d)):
                quiet(flow.run_from_env)
            with mock.patch.dict(os.environ, env_for(d, STRATEGY_TARGET_DATE="2026-12-14",
                                                    STRATEGY_RUN_STARTED="2026-12-14T09:00:00+09:00",
                                                    STRATEGY_RESEARCH_RESULT="failure")):
                env = flow.StrategyEnv.from_env()
                env.dryrun = False
                sent = []
                quiet(flow.publish, env, push=lambda t: sent.append(t) or {"sent": True, "status": 200})
            self.assertIn("調べる仕事の結果がない（failure）", sent[0])
            self.assertNotIn("優先", sent[0])

    def test_publish_push_exception_is_red(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, env_for(d, STRATEGY_TARGET_DATE="2026-12-14")):
                env = flow.StrategyEnv.from_env()
                env.dryrun = False

                def push(text):
                    raise TimeoutError("worker")

                rc, log = quiet(flow.publish, env, push=push)
            self.assertEqual(rc, 1)
            self.assertIn("LINE の送信に失敗", log)

    def test_global_deadline_skips_stages(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, env_for(d, STRATEGY_TOTAL_MIN="1")):
                run = flow.Run(flow.StrategyEnv.from_env(), log=lambda *_: None)
                rc = run.execute()
            self.assertEqual(rc, 1)
            meta = json.loads((Path(d) / "strategy" / "2026-12-14" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["stages"]["stage1"]["errors"], ["時間切れ（全体の締切）"])

    def test_publish_without_research_output(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, env_for(d, STRATEGY_RESEARCH_RESULT="failure",
                                                    STRATEGY_TARGET_DATE="2026-12-14")):
                env = flow.StrategyEnv.from_env()
                env.dryrun = False
                sent = []
                rc, _ = quiet(flow.publish, env, push=lambda t: sent.append(t) or {"sent": True, "status": 200})
            self.assertEqual(rc, 0)
            self.assertIn("止まった段：調べる仕事の結果がない（failure）", sent[0])
            self.assertFalse((Path(d) / "strategy" / "eval_log.csv").exists())

    def test_publish_line_failure_is_red(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, env_for(d, STRATEGY_TARGET_DATE="2026-12-14")):
                env = flow.StrategyEnv.from_env()
                env.dryrun = False
                rc, _ = quiet(flow.publish, env, push=lambda t: {"sent": False, "status": 502})
            self.assertEqual(rc, 1)

    def test_detect_stage(self):
        for name, key in (("stage1_market.md", "stage1"), ("stage2_materials.md", "stage2"),
                          ("stage3_strategy.md", "stage3"), ("judge.md", "judge")):
            text = (ROOT / "prompts" / name).read_text(encoding="utf-8")
            self.assertEqual(flow.detect_stage(text), key)


if __name__ == "__main__":
    unittest.main()
