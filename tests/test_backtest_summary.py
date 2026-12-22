"""当てはめのまとめ（stockbot/backtest_summary.py）: 数え方と合否が docs/rebuild_plan_2026-12-23.md のとおりか。"""
import numpy as np
import pandas as pd

from stockbot import backtest_summary as bs


def _rows(months, diff, **extra):
    """月ごとに1件ずつ、TOPIX +1%・銘柄 1% + diff。"""
    return pd.DataFrame([{"date": f"{m}-15", "status": "目標到達" if d > 0 else "損切り", "ret": 1 + d, "topix": 1.0,
                          "simple": 1 + d, "topix_simple": 1.0, "ticker": "1111.T", "entry": 100, "tp": 106, "sl": 97,
                          "days": 5, **extra} for m, d in zip(months, diff)])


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
    df.loc[len(df)] = {**df.iloc[0].to_dict(), "date": "2018-03-16", "status": "買えず", "ret": np.nan, "topix": np.nan}
    s = bs.stats(df, "x", 10, True)
    assert (s["picks"], s["trades"], s["days"]) == (5, 4, 4) and s["day_share"] == 40.0 and s["nofill"] == 20.0
    assert abs(s["diff_per_trade"] - 0.5) < 1e-12
    assert abs(s["diff_monthly"] - np.mean([1.0, -1.0, 1.0])) < 1e-12        # 月ごとに平均してから平均
    assert s["tp"] == 50.0 and s["pass"] is False
    assert abs(s["tp_pct"] - 6) < 1e-9 and abs(s["sl_pct"] + 3) < 1e-9 and s["rr"] == 2.0


def test_versus_uses_months_with_both():
    new = _rows(["2018-01", "2018-02", "2018-03"], [1.0, 1.0, 1.0])
    old = _rows(["2018-02", "2018-03", "2018-04", "2018-05"], [0.0, -1.0, 5.0, 5.0])
    v = bs.versus(new, old)
    assert v["months"] == 2 and np.isnan(v["mean"]) and v["pass"] is False    # 2か月では判定しない
    v = bs.versus(_rows(MONTHS, np.full(96, 1.0)), _rows(MONTHS, np.tile([0.0, 0.5], 48)))
    assert v["months"] == 96 and abs(v["mean"] - 0.75) < 1e-12 and v["pass"]


def test_summarize_lists_end_to_end():
    rng = np.random.default_rng(1)
    old = pd.concat([_rows(MONTHS, rng.normal(0, 2, 96), variant=v, list=k)
                     for v in ("off", "standard") for k in ("core", "watch")], ignore_index=True)
    new = pd.concat([_rows(MONTHS, rng.normal(0, 2, 96), variant="standard", list=k) for k in ("core", "watch")])
    fib = _rows(MONTHS, rng.normal(0, 2, 96)).rename(columns={"date": "report_day"})
    table, extra = bs.summarize_lists(old, new, 1950, fib, fib)
    assert table.loc[table["judged"], "name"].tolist() == ["Core・組み直し版", "フィボナッチ・止まった"]
    assert table["pass"].notna().sum() == 2                                   # 判定は先に決めたものだけ
    assert table.loc[0, "picks"] == 192                                       # 前の版は Core と Watch を合わせたもの（標準だけ）
    assert extra["versus"]["フィボナッチ"]["mean"] == 0 and extra["versus"]["Core"]["months"] == 96
    assert set(extra["years"]["Core・組み直し版"]) == {str(y) for y in range(2018, 2026)}


def test_summarize_sh_uses_long_columns_and_stops_before_the_kept_period():
    rng = np.random.default_rng(2)

    def both(seed_shift):
        d = _rows(MONTHS, rng.normal(seed_shift, 2, 96), list="sh_buy")
        for k in ("status", "ret", "topix", "days"):
            d[f"{k}_long"] = d[k]
        d["ret_long"] = d["ret"] + 3                     # 長く持つ採点は別の数字
        return pd.concat([d, _rows(MONTHS, rng.normal(0, 2, 96), list="sh_bottom")], ignore_index=True)

    old, new = both(0), both(1)
    table, extra = bs.summarize_sh(old, new, 650)
    t = table.set_index("name")
    assert table.loc[table["judged"], "name"].tolist() == ["買い候補・組み直し版（120営業日）", "右側・組み直し版"]
    assert t.loc["買い候補・組み直し版（120営業日）", "picks"] == 91              # 2025-08〜12 は入れない
    assert t.loc["買い候補・組み直し版（20営業日・参考）", "picks"] == 96
    assert t.loc["買い候補・組み直し版（120営業日）", "ret"] > t.loc["買い候補・組み直し版（20営業日・参考）", "ret"] + 2
    assert extra["versus"]["買い候補（120営業日）"]["months"] == 91
