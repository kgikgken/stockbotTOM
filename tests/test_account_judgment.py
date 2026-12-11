"""口座の判定スクリプト（docs/PREREGISTRATION_ACCOUNT.md §5・§7・§8・§10-4）。

固定するのは、**空運転では口座の成績を計算しないこと**、**判定は 1 回だけ**、
TOPIX（`1306.T`）が取れないときは判定を消費しないこと、成立リストの作り方
（目標のない行・除外銘柄を入れない、売買代金の降順、比の写し方）、前向きの確認が
250 営業日に達するまで計算しないこと。
"""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from . import _path  # noqa: F401
from stockbot.data.store import OhlcvStore, to_long
from stockbot.data.synthetic import make_synthetic, synthetic_listed
from stockbot.features.indicators import atr_wilder
from stockbot.validation import account_replay as ar
from stockbot.validation import account_sim as acc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import account_judgment as aj  # noqa: E402

END = pd.Timestamp("2026-01-30")


def _quiet(*_a, **_k):
    return None


class _World:
    """合成データで再生してまとめたもの（data/account）と、同じ四本値の store。"""

    def __init__(self, root: Path, n_tickers: int = 20):
        listed = synthetic_listed(n_tickers)
        ohlcv = make_synthetic(listed["ticker"].tolist(), n_bars=420, end=END)
        start = next(iter(ohlcv.values())).index[380]
        self.account = root / "account"
        res = ar.replay(ohlcv, listed, root / "replay", start, END, 3, min_adv_jpy=0.0,
                        min_price=0.0, holidays=ar.load_holidays(), log=_quiet)
        ar.collect(root / "replay", self.account, res["dates"], {"dryrun": True}, log=_quiet)
        self.store = root / "store"
        st = OhlcvStore(self.store, root / "daily")
        st.save(to_long(ohlcv))
        idx = pd.bdate_range(start - pd.Timedelta(days=10), END + pd.Timedelta(days=3))
        self.etf = pd.Series(np.linspace(2000.0, 2100.0, len(idx)), index=idx)


class ListsTest(unittest.TestCase):
    def test_build_lists(self):
        d0, d1 = pd.Timestamp("2025-01-06"), pd.Timestamp("2025-01-07")
        rows = pd.DataFrame({
            "date": [d0, d0, d0, d0, d1, d0],
            "ticker": ["A.T", "B.T", "A.T", "C.T", "A.T", "1909.T"],
            "pattern": ["double_bottom", "ascending_triangle", "triple_bottom", "pennant",
                        "double_bottom", "double_bottom"],
            "close_t": [100.0, 200.0, 100.0, 50.0, 100.0, 10.0],
            "target": [110.0, 230.0, 120.0, np.nan, 108.0, 12.0],
            "pattern_low": [90.0, 180.0, 85.0, 45.0, 92.0, 9.0],
            "neckline": [98.0, 195.0, 97.0, 49.0, 99.0, 9.9],
            "adv_jpy": [1e9, 5e9, 1e9, 1e9, 1e9, 1e10]})
        col = {"A.T": 0, "B.T": 1, "C.T": 2, "1909.T": 3}
        lists = aj.build_lists(rows, {d0: 0, d1: 1}, col)
        self.assertEqual(list(lists[0]), [1, 0])          # B (larger adv) first; C has no target
        self.assertEqual(len(lists[0][0]), 2)             # A has two patterns that day
        a = lists[0][0][0]
        self.assertAlmostEqual(a.up, 1.10)
        self.assertAlmostEqual(a.down, 0.90)
        self.assertAlmostEqual(a.neck, 0.98)
        self.assertEqual(list(lists[1]), [0])

    def test_market_from_long(self):
        days = pd.DatetimeIndex(["2025-01-06", "2025-01-07"])
        prices = pd.DataFrame({"ticker": ["A.T", "A.T", "B.T"], "date": [days[0], days[1], days[1]],
                               "open": [1.0, 2.0, 3.0], "high": [1.0, 2.0, 3.0],
                               "low": [1.0, 2.0, 3.0], "close": [1.0, 2.0, 3.0]})
        m = aj.market_from_long(prices, days, ["A.T", "B.T"])
        self.assertEqual(m.c.shape, (2, 2))
        self.assertTrue(np.isnan(m.c[0, 1]))
        self.assertEqual(m.c[1, 1], 3.0)

    def test_wilder_atr_matches_the_detector(self):
        rng = np.random.default_rng(0)
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 60)))
        h, l = c * 1.01, c * 0.985
        a = acc.atr_pct(h[:, None], l[:, None], c[:, None])[:, 0]
        ref = (atr_wilder(pd.Series(h), pd.Series(l), pd.Series(c), 14) / c).to_numpy()
        np.testing.assert_allclose(a[13:], ref[13:], rtol=1e-12)


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.w = _World(self.root)
        self.doc = self.root / "doc.md"
        self.doc.write_text("# doc\n", encoding="utf-8")
        self.patches = [mock.patch.object(aj, "DOC", self.doc),
                        mock.patch.object(aj, "fetch_etf", return_value=self.w.etf)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def _main(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = aj.main(["--account-dir", str(self.w.account), "--store-dir", str(self.w.store),
                            "--runs", "3", *extra])
        return code, out.getvalue()

    def test_dry_run_computes_no_account_results(self):
        with mock.patch.object(acc, "simulate", side_effect=AssertionError("simulated")), \
                mock.patch.object(acc, "run_mc", side_effect=AssertionError("simulated")):
            code, out = self._main()
        self.assertEqual(code, 0)
        self.assertIn("点検", out)
        self.assertIn("空運転", out)
        jt = pd.read_csv(self.w.account / "jumps.csv")
        self.assertEqual(list(jt.columns), aj.JUMP_COLS)
        self.assertFalse((self.w.account / "judgment.json").exists())
        self.assertEqual(self.doc.read_text(encoding="utf-8"), "# doc\n")

    def test_dry_run_keeps_the_jump_list_the_exclusions_came_from(self):
        self._main()
        before = (self.w.account / "jumps.csv").read_text(encoding="utf-8")
        pd.DataFrame({"ticker": ["0001.T"], "reason": ["test"]}).to_csv(
            self.w.account / "exclude.csv", index=False)
        code, out = self._main()
        self.assertEqual(code, 0)
        self.assertEqual((self.w.account / "jumps.csv").read_text(encoding="utf-8"), before)
        self.assertTrue((self.w.account / "jumps_after_exclusion.csv").exists())
        self.assertIn("データ不良で外した銘柄（exclude.csv）: 1銘柄", out)

    def test_judge_once(self):
        code, out = self._main("--judge")
        self.assertEqual(code, 0)
        self.assertTrue((self.w.account / "judgment.json").exists())
        doc = self.doc.read_text(encoding="utf-8")
        self.assertIn("## 11. 判定の記録", doc)
        self.assertIn("判定1", doc)
        self.assertIn("判定2", doc)
        for name, _rules in aj.VARIANTS:
            self.assertIn(name, doc)
        code2, out2 = self._main("--judge")
        self.assertEqual(code2, 1)
        self.assertIn("1 回だけ", out2)
        self.assertEqual(self.doc.read_text(encoding="utf-8"), doc)

    def test_no_etf_no_judgment(self):
        with mock.patch.object(aj, "fetch_etf", return_value=None):
            code, out = self._main("--judge")
        self.assertEqual(code, 1)
        self.assertFalse((self.w.account / "judgment.json").exists())
        self.assertEqual(self.doc.read_text(encoding="utf-8"), "# doc\n")

    def test_changed_detector_no_judgment(self):
        with mock.patch.object(ar, "source_hash", return_value="different"):
            code, out = self._main("--judge")
        self.assertEqual(code, 1)
        self.assertFalse((self.w.account / "judgment.json").exists())


class JudgeTest(unittest.TestCase):
    def test_result_fields_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = _World(Path(tmp))
            rows, univ, days, _meta = ar.load_collected(w.account)
            prices = aj.load_store_prices(w.store)
            inp = aj.build_inputs(rows, univ, days, prices)
            r1 = aj.judge(inp, w.etf, runs=4, log=_quiet)
            r2 = aj.judge(inp, w.etf, runs=4, log=_quiet)
        self.assertEqual(r1["main"], r2["main"])
        self.assertIn(r1["main"]["verdict1"], ("情報あり", "情報なし"))
        self.assertIn(r1["verdict2"], ("実用あり（保留）", "実用なし"))
        self.assertEqual(set(r1["variants"]), {n for n, _ in aj.VARIANTS})
        md = aj.judgment_markdown(r1, "2027-01-01")
        self.assertTrue(any("判定1" in x for x in md))
        self.assertTrue(any("出口の内訳" in x for x in md))
        for k in ("strategy", "placebo"):
            d = r1["detail"][k]
            self.assertAlmostEqual(sum(e["share"] for e in d["exits"].values()), 1.0)
            self.assertAlmostEqual(sum(d["hist"]), d["trades_per_run"])
            self.assertEqual(len(d["hist"]), len(aj.PNL_EDGES) - 1)
            c = r1["curves"][k]
            self.assertEqual(len(c["p50"]), len(r1["curves"]["dates"]))
            self.assertTrue(all(a <= b <= x for a, b, x in zip(c["p10"], c["p50"], c["p90"])))
        self.assertEqual(r1["curves"]["dates"][-1], r1["period"][1])

    def test_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = _World(Path(tmp))
            rows, univ, days, _meta = ar.load_collected(w.account)
            inp = aj.build_inputs(rows, univ, days, aj.load_store_prices(w.store))
        self.assertEqual(inp.market.c.shape[0], len(days))
        # every day's universe is a view of one array (a copy per day ran out of memory
        # on the first full run: about 40 GB)
        bases = {id(v.base) for v in inp.universe_by_day.values() if len(v)}
        self.assertEqual(len(bases), 1)
        for i, d in inp.lists.items():
            u = set(inp.universe_by_day[i].tolist())
            for j in d:
                self.assertIn(j, u)
            for q in range(3):
                self.assertFalse(set(inp.pools[i][q].tolist()) & set(d))


class JumpTest(unittest.TestCase):
    def test_jumps_and_exposure(self):
        n, k = 60, 3
        c = np.full((n, k), 100.0)
        o = c.copy()
        o[30, 0] = 1300.0          # broken open, ticker 0 was a candidate on day 10
        c[45, 1] = 40.0            # broken close, ticker 1 was in the universe on day 44 only
        o[50, 2] = 250.0           # ticker 2 never listed anywhere
        m = acc.Market([f"d{i}" for i in range(n)], ["A.T", "B.T", "C.T"], o, o, o, c)
        lists = {10: {0: [acc.Cand(1.1, 0.9, 0.95, "x")]}}
        ubd = {i: np.array([0], dtype=int) for i in range(n)}
        ubd[44] = np.array([0, 1], dtype=int)
        inp = aj.Inputs(m, lists, {}, {}, ubd, 0, n - 1, [])
        bi, bj, go, gc = aj.jumps(m)
        self.assertEqual(sorted(zip(bi.tolist(), bj.tolist())),
                         [(30, 0), (45, 1), (46, 1), (50, 2)])
        held_c, held_u = aj.exposure(inp)
        self.assertTrue(held_c[30, 0])            # candidate 20 days before
        self.assertFalse(held_c[51, 0])           # 41 days after the last candidacy
        self.assertTrue(held_u[45, 1])            # in the universe the day before
        self.assertFalse(held_u[44, 1])           # the window ends the day before the bar
        self.assertFalse(held_u[50, 2] or held_c[50, 2])
        rep = aj.jump_report(inp)
        self.assertIn("4本 / 3銘柄", rep[0])
        self.assertEqual(sum(1 for x in rep if x.startswith("  - ") and ".T " in x), 3)


class ExcludeTest(unittest.TestCase):
    def test_excluded_tickers_leave_both_accounts(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = _World(Path(tmp))
            rows, univ, days, _meta = ar.load_collected(w.account)
            prices = aj.load_store_prices(w.store)
            victim = rows["ticker"].iloc[0]
            pd.DataFrame({"ticker": [victim], "reason": ["broken bars"]}).to_csv(
                w.account / "exclude.csv", index=False)
            exclude = aj.load_exclusions(w.account)
            inp = aj.build_inputs(rows, univ, days, prices, exclude)
        self.assertNotIn(victim, inp.market.col)
        j = inp.market.col.get(victim)
        for i, d in inp.lists.items():
            self.assertNotIn(j, d)
            for q in range(3):
                self.assertNotIn(j, inp.pools[i][q].tolist())
        self.assertEqual(inp.notes, [f"除外（§9）: {victim} broken bars"])


class ForwardTest(unittest.TestCase):
    def test_waits_for_250_days(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            daily = root / "data" / "daily"
            daily.mkdir(parents=True)
            (root / "data" / "universe").mkdir(parents=True)
            days = pd.bdate_range("2026-12-01", "2027-01-15")
            snap = pd.DataFrame({"ticker": "A.T", "date": [f"{d:%Y-%m-%d}" for d in days],
                                 "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
            snap.to_csv(daily / "2027-01-15.csv.gz", index=False, compression="gzip")
            pd.DataFrame({"delivered_on": ["2026-12-15"], "asof": ["2026-12-14"], "ticker": ["A.T"],
                          "pattern": ["double_bottom"], "close_t": [100.0], "target": [110.0],
                          "pattern_low": [90.0], "neckline": [98.0], "adv_jpy": [1e9]}).to_csv(
                daily / "delivered_2026-12-15_asof2026-12-14.csv", index=False)
            res = aj.forward(root, ar.load_holidays(), runs=2, log=_quiet)
        self.assertIsNone(res)
