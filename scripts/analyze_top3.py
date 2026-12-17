# 使い方: backtest-results の picks.csv.gz・sh_picks.csv.gz を同じフォルダに置いて python analyze_top3.py
"""毎日のトップ3だけの答え合わせ（保存済みの picks.csv.gz・sh_picks.csv.gz から）。
トップ3: 日報の並び順で上から3つ。1〜3通目は Core を上から、足りなければ Watch を上から（どちらも20営業日のルール）。
ShortTerm・新天地流（買い・底打ち）は、それぞれの一覧の上から3つ。比べるのは同じ日数の TOPIX。"""
import numpy as np
import pandas as pd

DONE = ["目標到達", "損切り", "期限"]
rng = np.random.default_rng(0)


def block_boot(per_day: pd.Series, w: pd.Series, n=2000, block=20):
    x, ww = per_day.to_numpy(), w.to_numpy()
    m = len(x)
    est = np.average(x, weights=ww)
    starts = np.arange(0, max(1, m - block + 1))
    nb = int(np.ceil(m / block))
    sims = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, min(s + block, m)) for s in rng.choice(starts, nb)])[:m]
        sims.append(np.average(x[idx], weights=ww[idx]))
    lo, hi = np.percentile(sims, [2.5, 97.5])
    return est, lo, hi


def stats(g: pd.DataFrame, name: str) -> dict:
    gd = g[g["status"].isin(DONE)].copy()
    gd["diff"] = gd["ret"] - gd["topix"]
    gd = gd.dropna(subset=["diff"])
    per = gd.groupby("data_date")["diff"].mean()
    w = gd.groupby("data_date")["diff"].size()
    est, lo, hi = block_boot(per, w)
    win = gd["ret"] > 0
    s = g.dropna(subset=["simple", "topix_simple"])
    s_diff = s["simple"] - s["topix_simple"]
    est2, lo2, hi2 = block_boot(s.assign(d=s_diff).groupby("data_date")["d"].mean(), s.groupby("data_date").size())
    return {"一覧": name, "銘柄数": len(g), "日数": g["data_date"].nunique(), "買えず%": (g["status"] == "買えず").mean() * 100,
            "1回の平均": gd["ret"].mean(), "TOPIX": gd["topix"].mean(), "差": est, "差の95%": f"{lo:+.2f}〜{hi:+.2f}",
            "勝ち%": win.mean() * 100, "勝ちの平均": gd.loc[win, "ret"].mean(), "負けの平均": gd.loc[~win, "ret"].mean(),
            "目標到達%": (gd["status"] == "目標到達").mean() * 100,
            "20日持つ": s["simple"].mean(), "20日TOPIX": s["topix_simple"].mean(), "20日の差": est2,
            "20日の差の95%": f"{lo2:+.2f}〜{hi2:+.2f}"}


p = pd.read_csv("picks.csv.gz")
sh = pd.read_csv("sh_picks.csv.gz")
cw = p[p["list"].isin(["core", "watch"])].copy()
cw["order"] = np.where(cw["list"] == "core", 0, 1)
cw = cw.sort_values(["data_date", "order", "rank"])
cw["day_rank"] = cw.groupby("data_date").cumcount() + 1
rows = [
    stats(cw[cw["day_rank"] <= 3], "Core→Watch 上位3"),
    stats(cw[cw["day_rank"] == 1], "Core→Watch 1位だけ"),
    stats(cw, "Core＋Watch 全部"),
    stats(p[(p["list"] == "short") & (p["rank"] <= 3)], "ShortTerm 上位3"),
    stats(p[p["list"] == "short"], "ShortTerm 全部"),
    stats(sh[(sh["list"] == "sh_buy") & (sh["rank"] <= 3)], "新天地・買い 上位3"),
    stats(sh[sh["list"] == "sh_buy"], "新天地・買い 全部"),
    stats(sh[(sh["list"] == "sh_bottom") & (sh["rank"] <= 3)], "新天地・底打ち 上位3"),
]
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(out.round(2).to_string(index=False))
# 年ごと（Core→Watch 上位3、ルールどおり）
t3 = cw[(cw["day_rank"] <= 3) & cw["status"].isin(DONE)]
print((t3.groupby(t3["data_date"].str[:4]).apply(lambda x: pd.Series({"n": len(x), "ret": x["ret"].mean(), "topix": x["topix"].mean()}))).round(2).to_string())
out.to_csv("top3_summary.csv", index=False)
