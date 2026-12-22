"""当てはめのまとめ（stockbot/backtest_summary.py）: 数え方と合否が docs/trend_fib_plan_2026-12-22.md のとおりか。"""
import numpy as np
import pandas as pd

from stockbot import backtest_summary as bs


def _rows(months, diff, **extra):
    """月ごとに1件ずつ、TOPIX +1%・銘柄 1% + diff。"""
    return pd.DataFrame([{"date": f"{m}-15", "status": "目標到達" if d > 0 else "損切り", "ret": 1 + d, "topix": 1.0,
                          "simple": 1 + d, "topix_simple": 1.0, "ticker": "1111.T", **extra}
                         for m, d in zip(months, diff)])


MONTHS = [f"{y}-{m:02d}" for y in range(2018, 2026) for m in range(1, 13)]


def test_verdict_needs_mean_t_and_years():
    rng = np.random.default_rng(0)
    good = pd.Series(0.8 + rng.normal(0, 1.0, 96), index=MONTHS)
    v = bs.verdict(good)
    assert v["pass"] and v["t"] > 2 and v["plus_years"] >= 5 and v["years"] == 8
    assert not bs.verdict(-good)["pass"]
    # t は足りても、勝った年が5年に届かなければ不合格
    few = pd.Series(np.where([m < "2022" for m in MONTHS], 3.0, -0.2) + rng.normal(0, 0.3, 96), index=MONTHS)
    v = bs.verdict(few)
    assert v["t"] > 2 and v["plus_years"] == 4 and not v["pass"]


def test_stats_counts_only_finished_trades():
    df = _rows(["2018-01", "2018-01", "2018-02", "2018-03"], [2.0, 0.0, -1.0, 1.0])
    df.loc[len(df)] = {"date": "2018-03-16", "status": "買えず", "ret": np.nan, "topix": np.nan, "simple": 0.0,
                       "topix_simple": 1.0, "ticker": "2222.T"}
    s = bs.stats(df, "x", 10, True)
    assert (s["picks"], s["trades"], s["days"]) == (5, 4, 4) and s["day_share"] == 40.0 and s["nofill"] == 20.0
    assert abs(s["diff_per_trade"] - 0.5) < 1e-12
    assert abs(s["diff_monthly"] - np.mean([1.0, -1.0, 1.0])) < 1e-12        # 月ごとに平均してから平均
    assert s["tp"] == 50.0 and s["pass"] is False


def test_effect_uses_months_with_both():
    on = _rows(["2018-01", "2018-02", "2018-03"], [1.0, 1.0, 1.0])
    off = _rows(["2018-02", "2018-03", "2018-04", "2018-05"], [0.0, -1.0, 5.0, 5.0])
    v = bs.effect(on, off)
    assert v["months"] == 2 and np.isnan(v["mean"]) and v["pass"] is False    # 2か月では判定しない
    on = _rows(MONTHS, np.full(96, 1.0))
    off = _rows(MONTHS, np.tile([0.0, 0.5], 48))
    v = bs.effect(on, off)
    assert v["months"] == 96 and abs(v["mean"] - 0.75) < 1e-12 and v["pass"]


def test_summarize_end_to_end():
    rng = np.random.default_rng(1)
    parts = []
    for variant in ("off", "loose", "standard", "strict"):
        for lst in ("core", "watch"):
            d = _rows(MONTHS, rng.normal(0, 2, 96), variant=variant, list=lst)
            d["tq_standard"] = rng.random(96) < 0.4
            parts.append(d)
    tq = pd.concat(parts, ignore_index=True)
    fib = _rows(MONTHS, rng.normal(0, 2, 96), kind="来た")
    fib.loc[::2, "kind"] = "来そう"
    fib["report_day"] = fib.pop("date")
    a, b, extra = bs.summarize(tq, 1950, fib, fib)
    assert a.loc[a["judged"], "name"].tolist() == ["Core＋Watch・標準"]
    assert b.loc[b["judged"], "name"].tolist() == ["上位5（来た＋来そう）"]
    assert a["pass"].notna().sum() == 1 and b["pass"].notna().sum() == 1       # 判定は先に決めたものだけ
    kr = extra["kept_vs_removed"]
    assert kr["n_kept"] + kr["n_removed"] == 192
    assert set(extra["years"]["standard"]) == {str(y) for y in range(2018, 2026)}
