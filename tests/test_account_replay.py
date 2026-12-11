"""口座の検証に使う成立リストの再生（docs/PREREGISTRATION_ACCOUNT.md §4・§10-2）。

固定するのは、**T より後のバーを消しても同じ行になること**（未来参照なし）、
**ホールドアウトを読まないこと**、**東証の休業日を判定日にしないこと**、
検出が `pattern_replay` と同じ行を作ること、中断再開と時間切れ、まとめ方。
"""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from . import _path  # noqa: F401
from .test_pattern_backtest import K, double_bottom_series, listed_frame, series_from
from stockbot import cli
from stockbot.config import Settings
from stockbot.features.indicators import atr_wilder
from stockbot.validation import account_replay as ar
from stockbot.validation import pattern_replay
from stockbot.validation.replay import HOLDOUT_WINDOW

QUIET = {"log": lambda *_a: None}
HOLIDAYS = ar.load_holidays()


def flat_series(n=400, start="2024-01-01", level=150.0):
    return series_from([(0, level), (n - 1, level * 1.05)], n=n, start=start)


class CalendarTest(unittest.TestCase):
    def test_backtest_14_7_days_are_holidays(self):
        days = ["2017-07-17", "2017-08-11", "2017-09-18", "2017-10-09", "2017-11-03",
                "2017-11-23", "2018-01-01", "2018-01-02", "2018-01-03", "2018-01-08",
                "2018-02-12", "2018-03-21", "2018-04-30", "2018-05-03", "2018-05-04",
                "2018-09-17", "2018-09-24", "2018-10-08", "2018-11-23", "2018-12-24"]
        self.assertTrue(pd.DatetimeIndex(days).isin(HOLIDAYS).all())

    def test_known_closures(self):
        for d in ("2019-05-01", "2020-07-24", "2020-10-01", "2021-08-09", "2025-12-31",
                  "2026-01-02", "2026-09-22"):
            self.assertIn(pd.Timestamp(d), HOLIDAYS, d)
        for d in ("2025-12-30", "2026-01-05", "2026-09-24"):
            self.assertNotIn(pd.Timestamp(d), HOLIDAYS, d)

    def test_drop_closed_days(self):
        idx = pd.DatetimeIndex(["2025-12-30", "2025-12-31", "2026-01-03", "2026-01-05"])
        df = pd.DataFrame({"Close": [1.0, 2.0, 3.0, 4.0]}, index=idx)
        out, n = ar.drop_closed_days({"x": df}, HOLIDAYS)
        self.assertEqual(n, 2)  # a year-end holiday and a Saturday
        self.assertEqual(list(out["x"].index), [pd.Timestamp("2025-12-30"),
                                                pd.Timestamp("2026-01-05")])

    def test_calendar_days(self):
        d = ar.calendar_days(pd.Timestamp("2025-12-29"), pd.Timestamp("2026-01-09"), HOLIDAYS)
        self.assertEqual([x.strftime("%m-%d") for x in d],
                         ["12-29", "12-30", "01-05", "01-06", "01-07", "01-08", "01-09"])


class ReplayTest(unittest.TestCase):
    START, END = pd.Timestamp("2025-03-03"), pd.Timestamp("2025-05-30")

    def setUp(self):
        self.ohlcv = {"1234.T": double_bottom_series(), "5678.T": flat_series()}
        self.listed = listed_frame(["1234.T", "5678.T"])

    def _run(self, tmp, ohlcv=None, start=None, end=None, holidays=(), **kw):
        return ar.replay(dict(ohlcv or self.ohlcv), self.listed, Path(tmp),
                         start or self.START, end or self.END, K, min_adv_jpy=0.0,
                         min_price=0.0, holidays=holidays, **QUIET, **kw)

    def _rows(self, tmp, date_t):
        return pd.read_csv(ar.day_paths(Path(tmp), date_t)[0], dtype={"ticker": str})

    def test_same_rows_as_the_pattern_replay(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            res = self._run(a)
            pattern_replay.run(dict(self.ohlcv), self.ohlcv["1234.T"], self.listed, Path(b),
                               self.START, self.END, K, min_adv_jpy=0.0, min_price=0.0, **QUIET)
            ref = pattern_replay.load_table(Path(b))[ar.ROW_COLS]
            got = pd.concat([self._rows(a, d) for d in res["dates"]], ignore_index=True)
            got["date"] = pd.to_datetime(got["date"])
            self.assertGreater(len(got), 0)
            pd.testing.assert_frame_equal(got.reset_index(drop=True), ref.reset_index(drop=True),
                                          check_dtype=False)

    def test_no_lookahead(self):
        """T より後のバーを消して T だけ再生しても、同じ行・同じユニバースになる。"""
        with tempfile.TemporaryDirectory() as full:
            res = self._run(full)
            hits = [d for d in res["dates"] if len(self._rows(full, d))]
            self.assertGreater(len(hits), 0)
            for d in hits[:3] + res["dates"][-2:]:
                cut = {t: df[df.index <= d] for t, df in self.ohlcv.items()}
                with tempfile.TemporaryDirectory() as one:
                    self._run(one, ohlcv=cut, start=d, end=d)
                    for k in (0, 1):
                        a = pd.read_csv(ar.day_paths(Path(full), d)[k], dtype={"ticker": str})
                        b = pd.read_csv(ar.day_paths(Path(one), d)[k], dtype={"ticker": str})
                        pd.testing.assert_frame_equal(a, b)

    def test_universe_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(tmp)
            d = res["dates"][10]
            u = pd.read_csv(ar.day_paths(Path(tmp), d)[1], dtype={"ticker": str})
            self.assertEqual(sorted(u["ticker"]), ["1234.T", "5678.T"])
            df = self.ohlcv["1234.T"]
            atr = atr_wilder(df["High"], df["Low"], df["Close"], 14)
            row = u[u["ticker"] == "1234.T"].iloc[0]
            self.assertAlmostEqual(row["atr_pct"], atr.loc[d] / df["Close"].loc[d], places=6)
            self.assertAlmostEqual(row["close"], df["Close"].loc[d])

    def test_universe_gates_follow_the_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = ar.replay(dict(self.ohlcv), self.listed, Path(tmp), self.START, self.END, K,
                            min_adv_jpy=0.0, min_price=140.0, holidays=(), **QUIET)
            u = pd.read_csv(ar.day_paths(Path(tmp), res["dates"][0])[1], dtype={"ticker": str})
            self.assertEqual(list(u["ticker"]), ["5678.T"])  # 1234.T trades near 100

    def test_holiday_is_not_a_judgment_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(tmp, holidays=HOLIDAYS)
            self.assertNotIn(pd.Timestamp("2025-04-29"), res["dates"])
            self.assertFalse(ar.day_paths(Path(tmp), pd.Timestamp("2025-04-29"))[1].exists())
            self.assertEqual(res["dropped_bars"], 2 * int(pd.DatetimeIndex(
                self.ohlcv["1234.T"].index).isin(HOLIDAYS).sum()))

    def test_refuses_the_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self._run(tmp, start=pd.Timestamp("2026-01-26"), end=HOLDOUT_WINDOW[0])

    def test_bars_in_the_holdout_are_not_read(self):
        long = {"1234.T": series_from([(0, 120.0), (420, 100.0), (435, 110.0), (450, 100.5),
                                        (465, 118.0), (599, 118.0)], n=600, start="2023-12-01"),
                "5678.T": flat_series(n=600, start="2023-12-01")}
        self.assertGreater(long["1234.T"].index.max(), HOLDOUT_WINDOW[0])
        cut = {t: df[df.index < HOLDOUT_WINDOW[0]] for t, df in long.items()}
        s, e = pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-30")
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            ra = self._run(a, ohlcv=long, start=s, end=e)
            self._run(b, ohlcv=cut, start=s, end=e)
            for d in ra["dates"]:
                for k in (0, 1):
                    pd.testing.assert_frame_equal(
                        pd.read_csv(ar.day_paths(Path(a), d)[k]),
                        pd.read_csv(ar.day_paths(Path(b), d)[k]))

    def test_resume_and_time_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            r0 = self._run(tmp, max_minutes=0.0)
            self.assertEqual(r0["written"], 0)
            self.assertEqual(r0["left"], r0["days"])
            r1 = self._run(tmp)
            self.assertEqual((r1["written"], r1["left"]), (r1["days"], 0))
            r2 = self._run(tmp)
            self.assertEqual((r2["written"], r2["left"]), (0, 0))

    def test_collect(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as dest:
            res = self._run(tmp)
            first_two = res["dates"][:2]
            ar.day_paths(Path(tmp), first_two[1])[1].unlink()
            self.assertIsNone(ar.collect(Path(tmp), Path(dest), res["dates"], {}, **QUIET))
            self.assertEqual(list(Path(dest).iterdir()), [])
            self._run(tmp)
            meta = ar.collect(Path(tmp), Path(dest), res["dates"], {"k": K}, **QUIET)
            self.assertEqual(meta["n_days"], len(res["dates"]))
            self.assertEqual(meta["k"], K)
            self.assertEqual(meta["detector"], ar.source_hash())
            rows, univ, days, meta2 = ar.load_collected(Path(dest))
            self.assertEqual(len(days), len(res["dates"]))
            self.assertEqual(int(days["n_rows"].sum()), len(rows))
            self.assertEqual(int(days["n_universe"].sum()), len(univ))
            self.assertEqual(meta2["n_rows"], len(rows))


class DryRunTest(unittest.TestCase):
    """`cli account-replay` の DRYRUN 経路（合成データ。本番の data/ には書かない）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._saved = {k: os.environ.get(k) for k in ("SCREEN_DRYRUN", "DATA_DIR")}
        os.environ["SCREEN_DRYRUN"] = "1"
        os.environ["DATA_DIR"] = self._tmp.name

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_dryrun_writes_the_collected_files(self):
        cfg = Settings.from_env()
        res = cli.step_account_replay(cfg, log=lambda *_a: None)
        self.assertEqual(res["left"], 0)
        dest = Path(self._tmp.name) / "account"
        rows, univ, days, meta = ar.load_collected(dest)
        self.assertTrue(meta["dryrun"])
        self.assertEqual(len(days), res["days"])
        self.assertLess(days["date"].max(), HOLDOUT_WINDOW[0])
        self.assertTrue(np.isfinite(univ["atr_pct"]).any())
