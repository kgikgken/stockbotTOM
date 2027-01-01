"""本人の持ち越し一覧から決めた「本人の形」（docs/bnf_plan_2027-01-01.md の追記1。当てはめは 2004-04-12・2005-02-25・2005-03-01 だけ）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

LIQUID = 1e8                                     # 順位をつける相手: その日の売買代金が1億円以上の銘柄
NAMES = ("今日+2%以上", "出来高1.5倍以上", "売買代金10億円以上", "引けの位置0.6以上", "25日線より上", "60日高値から5%以内")
# 標準化した「その日の中での順位」への重み（ロジスティック回帰）
MODEL = {                                        # 名前: (重み, 平均, 標準偏差)
    "ret1": (0.8008, 0.5014, 0.2873),
    "pos": (0.4378, 0.5015, 0.2871),
    "vr": (1.2218, 0.5007, 0.2881),
    "dev25": (0.2654, 0.5000, 0.2881),
    "hi60": (0.0764, 0.5007, 0.2886),
    "sret": (0.1391, 0.5006, 0.2875),
    "tov": (2.4958, 0.4994, 0.2883),
    "px": (-0.4472, 0.4974, 0.2873),
}
# 値幅制限（2010年より前の狭いほうの表。今の表より狭いので、ストップ高を多めに外す側になる）
LIMITS = ((100, 30), (200, 50), (500, 80), (1000, 100), (1500, 200), (2000, 300), (3000, 400), (5000, 500), (10000, 1000), (20000, 2000),
          (30000, 3000), (50000, 4000), (70000, 5000), (100000, 10000), (150000, 20000), (200000, 30000), (300000, 40000), (500000, 50000),
          (1000000, 100000), (1500000, 200000), (2000000, 300000), (3000000, 400000), (5000000, 500000))


def conditions(u: pd.DataFrame) -> pd.DataFrame:
    """1行 = 1銘柄（ret1・vr・tov・pos・dev25・hi60・hi20 の列）。6つの条件に合うか。"""
    return pd.DataFrame({
        NAMES[0]: u["ret1"] >= 0.02, NAMES[1]: u["vr"] >= 1.5, NAMES[2]: u["tov"] >= 1e9,
        NAMES[3]: u["pos"].fillna(0.5) >= 0.6, NAMES[4]: u["dev25"] > 0, NAMES[5]: u["hi60"].fillna(u["hi20"]) >= -0.05}, index=u.index)


def sector_mean(u: pd.DataFrame) -> pd.Series:
    """同じ業種の、今日の値上がり率の平均。"""
    return u["ret1"].where(u["sec"] != "不明").groupby(u["sec"]).transform("mean")


def score(u: pd.DataFrame) -> pd.Series:
    """1日分の銘柄（売買代金1億円以上）に点数をつける。sret は sector_mean。"""
    out = pd.Series(0.0, index=u.index)
    for k, (w, mu, sd) in MODEL.items():
        r = u[k].rank(pct=True)
        out += w * ((r.fillna(0.5) if k == "pos" else r) - mu) / sd
    return out


def limit_up(close: pd.Series, high: pd.Series, prev: pd.Series) -> pd.Series:
    """ストップ高で引けたか（当時の値段で）。"""
    w = pd.Series(np.nan, index=prev.index)
    for top, width in reversed(LIMITS):
        w = w.mask(prev < top, width)
    return (close >= high * 0.9999) & (close - prev >= 0.95 * w)
