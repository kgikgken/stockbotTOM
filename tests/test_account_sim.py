"""口座シミュレーション（docs/PREREGISTRATION_ACCOUNT.md §2・§3.1・§5・§8）。

固定するのは、約定の規則（目標・損切り・窓・同じ日に両方・期限）、枠の扱い、コスト、
置き換えの作り方、乱数の種で結果が決まること、§0 の見本（scripts/account_explore.py）と
同じ結果になること。
"""
import sys
import unittest
from pathlib import Path

import numpy as np

from . import _path  # noqa: F401
from stockbot.validation import account_sim as acc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import account_explore as ref  # noqa: E402

COST = acc.PRIMARY.cost
ROUND_TRIP = (1 - COST) / (1 + COST) - 1


def market(o, h=None, l=None, c=None, n_tickers=None):
    """日 × 銘柄の配列から Market を作る（1 次元なら 1 銘柄）。"""
    o = np.asarray(o, dtype=float)
    if o.ndim == 1:
        o = o[:, None]
    h = o if h is None else np.asarray(h, dtype=float).reshape(o.shape)
    l = o if l is None else np.asarray(l, dtype=float).reshape(o.shape)
    c = o if c is None else np.asarray(c, dtype=float).reshape(o.shape)
    dates = [f"2020-01-{d:02d}" if d <= 28 else f"2020-02-{d - 28:02d}" for d in range(1, o.shape[0] + 1)]
    return acc.Market(dates, [f"{1000 + j}.T" for j in range(o.shape[1])], o, h, l, c)


def one(up=1.10, down=0.90, neck=0.95, pattern="double_bottom"):
    return [acc.Cand(up, down, neck, pattern)]


def run_one(m, lists, rules=acc.PRIMARY, last=None):
    log, skips = [], {}
    nav = acc.simulate(m, lists, rules, np.random.default_rng(0), 0,
                       m.c.shape[0] - 1 if last is None else last, log, skips)
    return nav, log, skips


class FillTest(unittest.TestCase):
    def test_target_intraday_fills_at_target(self):
        o = [100, 100, 101, 101]
        h = [100, 100, 111, 101]
        nav, log, _ = run_one(market(o, h), {0: {0: one()}})
        self.assertEqual(log[0][0], "target")
        self.assertAlmostEqual(log[0][1], 110 * (1 - COST) / (100 * (1 + COST)) - 1)

    def test_gap_above_target_fills_at_the_open(self):
        o = [100, 100, 115, 115]
        h = [100, 101, 116, 116]
        _, log, _ = run_one(market(o, h), {0: {0: one()}})
        self.assertEqual(log[0][0], "target")
        self.assertAlmostEqual(log[0][1], 115 * (1 - COST) / (100 * (1 + COST)) - 1)

    def test_stop_intraday_and_gap(self):
        _, log, _ = run_one(market([100, 100, 95, 95], l=[100, 100, 89, 95]), {0: {0: one()}})
        self.assertEqual(log[0][0], "stop")
        self.assertAlmostEqual(log[0][1], 90 * (1 - COST) / (100 * (1 + COST)) - 1)
        _, log, _ = run_one(market([100, 100, 85, 85]), {0: {0: one()}})
        self.assertAlmostEqual(log[0][1], 85 * (1 - COST) / (100 * (1 + COST)) - 1)

    def test_same_day_both_is_stop(self):
        _, log, _ = run_one(market([100, 100, 100, 100], h=[100, 100, 112, 100],
                                   l=[100, 100, 88, 100]), {0: {0: one()}})
        self.assertEqual(log[0][0], "stop")

    def test_time_limit_sells_at_the_close_of_day_20(self):
        n = 25
        _, log, _ = run_one(market(np.full(n, 100.0), c=np.r_[np.full(20, 100.0), np.full(5, 103.0)]),
                            {0: {0: one()}})
        self.assertEqual(log[0][0], "time")
        self.assertEqual(log[0][2], 20)
        self.assertAlmostEqual(log[0][1], 103 * (1 - COST) / (100 * (1 + COST)) - 1)

    def test_no_buy_when_the_open_is_at_target_or_below_the_stop(self):
        for second_open, why in ((112.0, "target"), (90.0, "stop"), (88.0, "stop")):
            nav, log, skips = run_one(market([100, second_open, second_open]), {0: {0: one()}})
            self.assertEqual(log, [])
            self.assertEqual(skips, {why: 1})
            self.assertTrue(np.allclose(nav, 1.0))

    def test_round_trip_cost(self):
        _, log, _ = run_one(market(np.full(25, 100.0)), {0: {0: one()}})
        self.assertAlmostEqual(log[0][1], ROUND_TRIP)

    def test_position_still_open_at_the_end_is_valued_at_the_close(self):
        nav, log, _ = run_one(market([100, 100, 104], c=[100, 102, 104]), {0: {0: one()}})
        self.assertEqual(log[-1][0], "open_end")
        self.assertAlmostEqual(nav[-1], 0.8 + 0.2 / (100 * (1 + COST)) * 104)


class SlotTest(unittest.TestCase):
    def test_buys_at_most_k(self):
        m = market(np.full((25, 12), 100.0))
        _, log, _ = run_one(m, {0: {j: one() for j in range(12)}})
        self.assertEqual(len(log), 5)
        self.assertTrue(all(e[0] == "time" for e in log))

    def test_never_holds_the_same_ticker_twice(self):
        m = market(np.full((25, 1), 100.0))
        _, log, _ = run_one(m, {0: {0: one()}, 1: {0: one()}, 2: {0: one()}})
        self.assertEqual(len(log), 1)

    def test_a_slot_freed_today_is_refilled_at_the_next_open(self):
        # ticker 0 hits its target on day 2; ticker 1 is listed every day
        o = np.array([[100, 50], [100, 50], [100, 50], [100, 50], [100, 50]], dtype=float)
        h = o.copy()
        h[2, 0] = 111
        m = market(o, h=h, c=o)
        rules = acc.Rules(slots=1)
        lists = {0: {0: one()}, 1: {1: one()}, 2: {1: one()}, 3: {1: one()}}
        log = []
        acc.simulate(m, lists, rules, np.random.default_rng(0), 0, 4, log)
        # sold on day 2, picked that evening, bought at the open of day 3
        self.assertEqual(log[0][0], "target")
        self.assertEqual([e[0] for e in log], ["target", "open_end"])
        self.assertEqual(log[1][2], 2)  # held on days 3 and 4


class VariantTest(unittest.TestCase):
    def test_breakeven_moves_the_stop_to_the_buy_price(self):
        o = [100, 100, 100, 100, 100]
        c = [100, 100, 102, 100, 100]
        l = [100, 100, 100, 99, 100]
        _, log, _ = run_one(market(o, l=l, c=c), {0: {0: one()}}, acc.Rules(breakeven=True))
        self.assertEqual(log[0][0], "be")
        self.assertAlmostEqual(log[0][1], ROUND_TRIP)

    def test_three_closes_below_the_buy_price(self):
        c = [100, 99, 98, 97, 96, 96]
        _, log, _ = run_one(market([100] * 6, c=c), {0: {0: one()}}, acc.Rules(loss3=True))
        self.assertEqual(log[0][0], "loss3")
        self.assertEqual(log[0][2], 3)

    def test_trail_keeps_past_the_target_and_sells_at_the_target(self):
        o = [100, 100, 108, 115, 112, 112]
        h = [100, 100, 111, 116, 113, 112]
        l = [100, 100, 107, 113, 109, 112]
        _, log, _ = run_one(market(o, h, l), {0: {0: one()}}, acc.Rules(exit="trail"))
        self.assertEqual(log[0][0], "trail")
        self.assertAlmostEqual(log[0][1], 110 * (1 - COST) / (100 * (1 + COST)) - 1)

    def test_ma5_sells_at_the_close_below_the_5_day_average(self):
        c = [100, 100, 100, 100, 100, 112, 118, 120, 104, 104]
        o = c[:1] + c[:-1]
        h = [max(a, b) + 0.5 for a, b in zip(o, c)]
        l = [min(a, b) - 0.5 for a, b in zip(o, c)]
        m = market(o, h, l, c)
        _, log, _ = run_one(m, {4: {0: one()}}, acc.Rules(exit="ma5"))
        self.assertEqual(log[0][0], "ma5")
        self.assertAlmostEqual(log[0][1], 104 * (1 - COST) / (o[5] * (1 + COST)) - 1)

    def test_neckline_stop(self):
        l = [100, 100, 94, 100]
        _, log, _ = run_one(market([100, 100, 100, 100], l=l), {0: {0: one(neck=0.95)}},
                            acc.Rules(stop="neckline"))
        self.assertEqual(log[0][0], "stop")
        self.assertAlmostEqual(log[0][1], 95 * (1 - COST) / (100 * (1 + COST)) - 1)

    def test_order_pick_takes_the_list_in_order(self):
        o = np.full((3, 3), 100.0)
        h = o.copy()
        h[1, 2] = 111.0  # only ticker 2 reaches its target
        lists = {0: {2: one(), 0: one(), 1: one()}}
        log = []
        acc.simulate(market(o, h=h), lists, acc.Rules(slots=1, pick="order"),
                     np.random.default_rng(0), 0, 2, log)
        self.assertEqual([e[0] for e in log], ["target"])


class PlaceboTest(unittest.TestCase):
    def test_placebo_draws_outside_the_list_from_the_same_tercile(self):
        n, k = 5, 30
        rng = np.random.default_rng(3)
        c = 100 + rng.normal(0, 1, (n, k))
        atrp = np.tile(np.linspace(0.01, 0.05, k), (n, 1))
        lists = {2: {0: one(1.2, 0.9, 0.95), 29: one(1.1, 0.8, 0.9)}}
        pools, terc = acc.build_pools(lists, {2: np.arange(k)}, atrp, c)
        self.assertEqual(terc[2], {0: 0, 29: 2})
        for _ in range(50):
            pl = acc.placebo_lists(lists, pools, terc, rng)[2]
            self.assertEqual(len(pl), 2)
            for j, cands in pl.items():
                self.assertNotIn(j, lists[2])
                q = 0 if cands[0].up == 1.2 else 2
                self.assertIn(j, pools[2][q])


class ReferenceTest(unittest.TestCase):
    """§0 の見本（scripts/account_explore.py）と同じ入力なら同じ結果になる。"""

    def _random_market(self, seed=7, n=80, k=40):
        rng = np.random.default_rng(seed)
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, k)), axis=0))
        o = c * np.exp(rng.normal(0, 0.01, (n, k)))
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.01, (n, k))))
        l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.01, (n, k))))
        lists_ref, lists_mod = {}, {}
        for i in range(n - 1):
            js = rng.choice(k, size=6, replace=False)
            lists_ref[i] = {int(j): [(1 + rng.uniform(0.02, 0.1), 1 - rng.uniform(0.03, 0.12))]
                            for j in js}
            lists_mod[i] = {j: [acc.Cand(u, d, 0.97, "x")] for j, ((u, d),) in lists_ref[i].items()}
        return (o, h, l, c), lists_ref, lists_mod

    def test_same_navs_as_the_reference(self):
        px, lists_ref, lists_mod = self._random_market()
        m = acc.Market([str(i) for i in range(px[0].shape[0])], [str(j) for j in range(px[0].shape[1])], *px)
        for kw, rules in (({}, acc.PRIMARY), ({"rule": "B"}, acc.Rules(exit="trail")),
                          ({"be": True, "loss3": True}, acc.Rules(breakeven=True, loss3=True))):
            a = ref.simulate(px, 0, px[0].shape[0] - 1, lists_ref, np.random.default_rng(5), **kw)
            b = acc.simulate(m, lists_mod, rules, np.random.default_rng(5), 0, px[0].shape[0] - 1)
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)

    def test_seeds_fix_the_result(self):
        px, _, lists_mod = self._random_market()
        m = acc.Market([str(i) for i in range(px[0].shape[0])], [str(j) for j in range(px[0].shape[1])], *px)
        pools, terc = acc.build_pools(lists_mod, {i: np.arange(40) for i in lists_mod},
                                      acc.atr_pct(px[1], px[2], px[3], method="sma"), px[3])
        r1 = acc.run_mc(m, lists_mod, pools, terc, acc.PRIMARY, 5, 0, 79, 11, 12)
        r2 = acc.run_mc(m, lists_mod, pools, terc, acc.PRIMARY, 5, 0, 79, 11, 12)
        np.testing.assert_array_equal(r1["strategy"], r2["strategy"])
        np.testing.assert_array_equal(r1["placebo"], r2["placebo"])
        # recording the placebo trades does not change any draw
        r3 = acc.run_mc(m, lists_mod, pools, terc, acc.PRIMARY, 5, 0, 79, 11, 12, log_placebo=True)
        np.testing.assert_array_equal(r1["placebo"], r3["placebo"])
        np.testing.assert_array_equal(r1["strategy"], r3["strategy"])
        self.assertGreater(len(r3["placebo_log"]), 0)
        self.assertIsNone(r1["placebo_log"])


class StatsTest(unittest.TestCase):
    def test_daily_diff_and_verdict(self):
        rng = np.random.default_rng(0)
        base = 1 + rng.normal(0, 0.01, (10, 300))
        s = np.cumprod(base + 0.002, axis=1)
        p = np.cumprod(base, axis=1)
        d = acc.daily_diff(s, p)
        self.assertEqual(d.shape, (299,))
        self.assertEqual(acc.verdict1(d)["verdict"], "情報あり")
        self.assertEqual(acc.verdict1(-d)["verdict"], "情報なし")

    def test_annualized_and_drawdown(self):
        self.assertAlmostEqual(acc.annualized(0.21, 490), 0.1, places=6)
        self.assertAlmostEqual(acc.max_drawdown(np.array([1.0, 1.2, 0.9, 1.3])), -0.25)

    def test_yearly_returns(self):
        nav = np.array([1.0, 1.1, 1.21])
        y = acc.yearly_returns(nav, ["2020-12-30", "2020-12-31", "2021-01-04"])
        self.assertAlmostEqual(y["2020"], 0.1)
        self.assertAlmostEqual(y["2021"], 0.1)


class DataPrepTest(unittest.TestCase):
    def test_split_is_inferred_from_the_opening_gap(self):
        c = np.array([[100.0], [100.0], [50.0], [51.0]])
        o, h, l, c2, n = acc.split_adjust(c, c, c, c)
        self.assertEqual(n, 1)
        self.assertTrue(np.allclose(c2[:, 0], [50, 50, 50, 51]))

    def test_unexplained_jump_drops_the_rest(self):
        c = np.array([[100.0], [100.0], [160.0], [161.0]])
        *_, c2, n = acc.split_adjust(c, c, c, c)
        self.assertEqual(n, 0)
        self.assertTrue(np.all(np.isnan(c2[2:, 0])))

    def test_wilder_atr_starts_after_n_bars(self):
        c = np.full((20, 1), 100.0)
        h, l = c + 1, c - 1
        a = acc.atr_pct(h, l, c, n=14)
        self.assertTrue(np.isnan(a[12, 0]))
        self.assertAlmostEqual(a[14, 0], 0.02)
