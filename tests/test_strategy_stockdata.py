"""Stock and sector data (docs/STRATEGY.md §5, T-S4).

Hand-computed values on small frames, plus the recomputation test required by
CLAUDE.md: removing bars after ``as_of`` must not change any value.
"""
import unittest
from datetime import date

import numpy as np
import pandas as pd

from . import _path  # noqa: F401
from stockbot.strategy import stockdata as sd


def frame(closes, start="2026-11-02", spread=10.0, volume=1000.0):
    idx = pd.bdate_range(start, periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c + spread, "Low": c - spread, "Close": c,
                         "Volume": volume}, index=idx)


class TestTick(unittest.TestCase):
    def test_table(self):
        self.assertEqual(sd.tick_size(2999), 1)
        self.assertEqual(sd.tick_size(3000), 1)
        self.assertEqual(sd.tick_size(3001), 5)
        self.assertEqual(sd.tick_size(5001), 10)
        self.assertEqual(sd.tick_size(30001), 50)
        self.assertEqual(sd.tick_size(60000), 100)

    def test_floor(self):
        self.assertEqual(sd.floor_tick(2504.7, 1), 2504)
        self.assertEqual(sd.floor_tick(3337, 5), 3335)
        self.assertEqual(sd.floor_tick(2662.4, 1), 2662)
        self.assertEqual(sd.floor_tick(0.3 * 3, 0.1), 0.9)  # no float drift


class TestIndicators(unittest.TestCase):
    def test_hand_computed(self):
        closes = [100 + i for i in range(30)]  # rising by 1 a day
        df = frame(closes)
        as_of = df.index[-1].date()
        out = sd.compute_indicators(df, as_of)
        self.assertEqual(out["close"], 129)
        self.assertEqual(out["ma5"], 127)        # mean 125..129
        self.assertEqual(out["ma25"], 117)       # mean 105..129
        self.assertIsNone(out["ma75"])
        self.assertEqual(out["rsi14"], 100.0)    # no down days
        self.assertEqual(out["atr14"], 20.0)     # high-low 20 dominates |h-prev| 11
        self.assertEqual(out["high20"], 139)
        self.assertEqual(out["low20"], 100)      # low of bar 110 is 100
        self.assertEqual(out["turnover_prev"], 129000)

    def test_rsi_mixed(self):
        closes = [100, 102, 101, 103, 102, 104, 103, 105, 104, 106, 105, 107, 106, 108, 107]
        r = sd.rsi_simple(pd.Series(closes, dtype=float))
        # 7 ups of +2 (14) and 7 downs of -1 (7): 14 / 21 * 100
        self.assertAlmostEqual(r, 14 / 21 * 100)

    def test_rs20_against_index(self):
        df = frame([100] * 10 + [110] * 21)
        idx = frame([1000] * 10 + [1050] * 21)
        out = sd.compute_indicators(df, df.index[-1].date(), idx)
        self.assertEqual(out["rs20"], 0.0)  # both flat over the last 20 days
        df2 = frame([100.0] * 10 + list(np.linspace(100, 120, 21)))
        out2 = sd.compute_indicators(df2, df2.index[-1].date(), idx)
        self.assertEqual(out2["rs20"], 20.0)  # 120 / 100 - 1 vs a flat index

    def test_rs20_aligned_by_date_when_a_day_is_missing(self):
        df = frame([100.0] * 10 + list(np.linspace(100, 120, 21)))
        idx = frame([1000.0] * 10 + list(np.linspace(1000, 1100, 21)))
        halted = df.drop(df.index[15])                 # one missing day inside the window
        out = sd.compute_indicators(halted, halted.index[-1].date(), idx)
        start = halted.index[-21]
        i0 = float(idx["Close"][idx.index <= start].iloc[-1])
        expect = (120 / float(halted["Close"].iloc[-21]) - 1) * 100 - (1100 / i0 - 1) * 100
        self.assertEqual(out["rs20"], round(expect, 2))

    def test_no_future_bars(self):
        df = frame([100 + (i % 7) for i in range(80)])
        as_of = df.index[59].date()
        full = sd.compute_indicators(df, as_of)
        cut = sd.compute_indicators(df.iloc[:60], as_of)
        self.assertEqual(full, cut)

    def test_stale_note(self):
        df = frame([100] * 30)
        out = sd.compute_indicators(df, date(2026, 12, 31))
        self.assertIn("データが古い", out["note"])


class TestBuild(unittest.TestCase):
    def test_build_with_listed_earnings_and_fetch(self):
        df = frame([2000 + i for i in range(40)])
        as_of = df.index[-1].date()
        listed = pd.DataFrame([{"code": "7203", "name": "トヨタ自動車", "sector33": "輸送用機器"}])
        earnings = pd.DataFrame([{"code": "7203", "date": "2026-11-01"},
                                 {"code": "7203", "date": "2027-02-05"}])
        fetched = []

        def fetch_missing(tickers):
            fetched.extend(tickers)
            return {"6758.T": frame([3000] * 40)}

        out = sd.build_stock_data(["7203", "6758", "7203"], ohlcv={"7203.T": df}, as_of=as_of,
                                  target=date(2026, 12, 14), listed=listed, earnings=earnings,
                                  fetch_missing=fetch_missing, fetch_ath=lambda t: 5000.0)
        self.assertEqual(list(out), ["7203", "6758"])
        self.assertEqual(fetched, ["6758.T"])
        self.assertEqual(out["7203"]["name"], "トヨタ自動車")
        self.assertEqual(out["7203"]["next_earnings_date"], "2027-02-05")
        self.assertEqual(out["7203"]["all_time_high"], 5000.0)
        self.assertEqual(out["7203"]["tick_size"], 1.0)
        self.assertEqual(out["6758"]["close"], 3000)

    def test_missing_without_fetch(self):
        out = sd.build_stock_data(["1111"], ohlcv={}, as_of=date(2026, 12, 11),
                                  target=date(2026, 12, 14))
        self.assertEqual(out["1111"]["error"], "株価がない")
        self.assertIsNone(out["1111"]["tick_size"])

    def test_text_is_json(self):
        import json
        text = sd.stock_data_text({"7203": {"close": 1}})
        self.assertEqual(json.loads(text), {"7203": {"close": 1}})
        self.assertEqual(sd.stock_data_text({}), "（なし）")


class TestSector(unittest.TestCase):
    def test_equal_weight_and_relative_strength(self):
        a = frame([100, 100, 100, 100, 100, 100, 110])   # +10% day, +10% 5d
        b = frame([100, 100, 100, 100, 100, 100, 90])    # -10%
        c = frame([200, 200, 200, 200, 200, 200, 220])   # +10%
        idx = frame([1000, 1000, 1000, 1000, 1000, 1000, 1020])  # +2% 5d
        as_of = a.index[-1].date()
        uni = pd.DataFrame([{"ticker": "A.T", "sector33": "機械", "passes": "True"},
                            {"ticker": "C.T", "sector33": "機械", "passes": "True"},
                            {"ticker": "B.T", "sector33": "鉱業", "passes": "True"},
                            {"ticker": "X.T", "sector33": "鉱業", "passes": "False"}])
        text = sd.build_sector_data(uni, {"A.T": a, "B.T": b, "C.T": c, "__IDX__": idx}, as_of)
        lines = text.splitlines()
        self.assertIn("TOPIX の5日騰落率 +2.00%", lines[0])
        self.assertEqual(lines[1], "機械：前日 +10.00%、5日の相対強度 +8.00%pt（2銘柄）")
        self.assertEqual(lines[2], "鉱業：前日 -10.00%、5日の相対強度 -12.00%pt（1銘柄）")

    def test_none_when_empty(self):
        self.assertIsNone(sd.build_sector_data(pd.DataFrame(), {}, date(2026, 12, 11)))


class TestStoreIntegration(unittest.TestCase):
    """The real store format (OhlcvStore + from_long) feeds §5 unchanged."""

    def test_synthetic_store_round_trip(self):
        import tempfile
        from pathlib import Path

        from stockbot.data.store import IDX_TICKER, OhlcvStore, to_long
        from stockbot.data.synthetic import make_synthetic, make_synthetic_index

        end = pd.Timestamp("2026-12-11")
        frames = make_synthetic(["7203.T", "6758.T"], n_bars=120, end=end)
        frames[IDX_TICKER] = make_synthetic_index(n_bars=120, end=end)
        with tempfile.TemporaryDirectory() as d:
            store = OhlcvStore(Path(d) / "store", Path(d) / "daily")
            store.save(to_long(frames))
            ohlcv = sd.load_store(Path(d) / "store", Path(d) / "daily")
            self.assertIn("7203.T", ohlcv)
            as_of = date(2026, 12, 11)
            data = sd.build_stock_data(["7203", "6758"], ohlcv=ohlcv, as_of=as_of,
                                       target=date(2026, 12, 14))
            for code in ("7203", "6758"):
                row = data[code]
                self.assertEqual(row["as_of"], "2026-12-11")
                for k in ("close", "ma5", "ma25", "ma75", "rsi14", "atr14", "high20", "low20",
                          "ytd_high", "turnover_avg20", "rs20"):
                    self.assertIsNotNone(row[k], (code, k))
            uni = pd.DataFrame([{"ticker": "7203.T", "sector33": "輸送用機器", "passes": "True"},
                                {"ticker": "6758.T", "sector33": "電気機器", "passes": "True"}])
            text = sd.build_sector_data(uni, ohlcv, as_of)
            self.assertEqual(len(text.splitlines()), 3)
            self.assertIn("TOPIX の5日騰落率", text)

    def test_missing_store_is_empty(self):
        from pathlib import Path
        self.assertEqual(sd.load_store(Path("/nonexistent/store"), Path("/nonexistent/daily")), {})


if __name__ == "__main__":
    unittest.main()
