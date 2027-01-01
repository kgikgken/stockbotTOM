"""本人の記録と当時の日足の突き合わせ（GitHub Actions の中で動かす。.github/workflows/bnf.yml）。

    python -m bnf.study check  PX.npz OUTDIR   … どの銘柄・どの日の足が取れたか、当時の値段に戻せているか
    python -m bnf.study export PX.npz OUTDIR   … 調べる日の「形」（割合に直した数字）だけを書き出す。株価そのものは書き出さない
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockbot.data import load_universe

from . import records
from .features import compute, load, market, sectors

# 調べる期間: 本人が毎日の損益を書いていた2つの時期と、2007〜2008年の急落
SPANS = (("2004-01-30", "2004-04-30"), ("2004-11-26", "2005-04-08"), ("2007-02-20", "2007-03-09"), ("2007-08-01", "2007-09-28"),
         ("2007-10-10", "2007-11-22"), ("2008-01-10", "2008-01-31"), ("2008-09-25", "2008-11-14"))
KEEP = ("ret1", "gap", "pos", "range", "dev25", "dev75", "boll", "slope25", "ret5", "ret20", "ret60", "hi20", "hi60", "hi250", "lo20",
        "vr", "rsi", "px", "shares", "tov", "tov25", "on", "nx_high", "nx_close")
LOG = ("px", "shares", "tov", "tov25", "vr")       # 桁の幅が大きいものは対数で持つ
FLOOR = 1e7                                        # その日の売買代金（円）。これより少ない銘柄は書き出さない


def check(b, f, out: Path, log=print) -> None:
    log(f"check: {b.dates[0]} 〜 {b.dates[-1]}（{len(b.dates)} 日 × {len(b.tickers)} 銘柄）")
    have = b.C.notna()
    for y in range(2000, 2010):
        rows = have[have.index.year == y]
        vol = (b.V.fillna(0) > 0)[have.index.year == y]
        log(f"check: {y} 年 足のある銘柄 {int(rows.any().sum())}、1日あたり 足 {rows.sum(axis=1).median():.0f}・出来高あり {vol.sum(axis=1).median():.0f}")
    h = records.holds()
    for d, g in h[h["kind"] == "hold"].groupby("date"):
        ok, miss = [], []
        for _, r in g.iterrows():
            t = f"{r['code']}.T"
            if isinstance(r["code"], str) and t in b.C.columns and pd.notna(b.C.at[d, t]) and pd.notna(f["dev25"].at[d, t]):
                ok.append(f"{r['code']}{r['name'][:6]} {f['px'].at[d, t]:.0f}円 {f['ret1'].at[d, t]:+.1%} 25日線{f['dev25'].at[d, t]:+.0%} "
                          f"出来高{f['vr'].at[d, t]:.1f}倍 代金{f['tov'].at[d, t] / 1e8:.1f}億 引け位置{f['pos'].at[d, t]:.2f} 翌朝{f['on'].at[d, t]:+.1%}")
            else:
                miss.append(f"{r['code']}{r['name'][:6]}")
        log(f"check: {d.date()} 持ち越し {len(g)}・足あり {len(ok)}")
        for x in ok:
            log("check:   " + x)
        log("check:   足なし " + " ".join(miss))
    for d in ("2004-04-14", "2005-03-02", "2006-07-27", "2008-10-10"):
        x = f["tov"].loc[pd.Timestamp(d)].sort_values(ascending=False)
        log(f"check: {d} 売買代金の上位 " + " ".join(f"{t[:-2]}:{v / 1e8:.0f}億" for t, v in x.head(25).items()))
        log(f"check: {d} 市場の合計 {x.sum() / 1e12:.2f} 兆円")
    n = b.index["^N225"]
    for d in ("2004-04-13", "2007-02-28", "2007-08-17", "2007-09-19", "2008-01-22", "2008-10-10", "2008-10-14", "2008-10-27", "2008-10-28"):
        if pd.Timestamp(d) in n.index:
            r = n.loc[d]
            log(f"check: 日経平均 {d} 始 {r['Open']:.2f} 高 {r['High']:.2f} 安 {r['Low']:.2f} 終 {r['Close']:.2f}")
        else:
            log(f"check: 日経平均 {d} の足が無い")
    for d, t, want in (("2004-04-06", "8308.T", "179円前後（後場寄り）"), ("2004-04-14", "8002.T", "丸紅"), ("2006-07-27", "8306.T", "156万円")):
        if t in b.C.columns:
            log(f"check: {d} {t} 当時の終値 {f['px'].at[pd.Timestamp(d), t]:.0f}（本人の記録: {want}）")


def diag(path: str, log=print) -> None:
    """売買代金がおかしい銘柄の、分割と出来高の桁を見る。"""
    from .features import _gcd

    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    idx = pd.DatetimeIndex(d["dates"].astype("datetime64[D]"))
    T = [str(t) for t in d["tickers"]]
    C, V = (pd.DataFrame(d[k], index=idx, columns=T) for k in "CV")
    sp: dict = {}
    for t, x, r in zip(d["sp_ticker"], d["sp_date"].astype("datetime64[D]"), d["sp_ratio"]):
        sp.setdefault(str(t), []).append((str(x), float(r)))
    tov = (C * V).where(V > 0)
    y = tov.groupby(tov.index.year).median()
    jump = (np.log10(y).diff().abs() > 1.3).any()
    big = (y > 1.5e11).any()
    held = {f"{c}.T" for c in records.holds()["code"].dropna()}
    fixed = compute(load(path, log))["tov"]
    fy = fixed.groupby(fixed.index.year).median()
    bad = [t for t in T if big[t] or (fy[t] > 1.5e11).any() or (t in held and ((fy[t].loc[2004:2005] < 2e7).any()))]
    log(f"diag: 売買代金の桁がおかしいかもしれない銘柄 {len(bad)}")
    for t in bad[:90]:
        yy = " ".join(f"{k}:{v:.1e}/{fy[t][k]:.1e}" for k, v in y[t].dropna().items())
        sp.setdefault(t, [])
        log(f"diag: {t} 分割 {sp[t]} 最大公約数(最後の250日) {_gcd(V[t].iloc[-250:].to_numpy())} 終値 {C[t].iloc[-1]:.1f} 年ごとの売買代金 {yy}")


def export(b, f, out: Path, log=print) -> None:
    """日付×銘柄×形 を 16 ビットの数で書き出す（手元で調べるため）。"""
    idx = b.C.index
    days = np.zeros(len(idx), dtype=bool)
    for a, z in SPANS:
        days |= (idx >= a) & (idx <= z)
    held = {f"{c}.T" for c in records.holds()["code"].dropna()}
    tov = f["tov"][days].to_numpy()
    d_i, t_i = np.nonzero((tov >= FLOOR) | (np.isin(b.tickers, list(held))[None, :] & np.isfinite(tov)))
    data, scale = {}, {}
    for k in KEEP:
        x = f[k][days].to_numpy()[d_i, t_i]
        x = np.log10(np.where(x > 0, x, np.nan)) if k in LOG else x
        m = 2000.0 if k in LOG else (100.0 if k in ("boll", "rsi") else 10000.0)
        q = np.where(np.isfinite(x), np.clip(np.round(np.nan_to_num(x) * m), -32000, 32000), -32768)
        data[k], scale[k] = q.astype(np.int16), m
    sec = sectors(load_universe(), b.tickers)
    dd = idx[days]
    mk = pd.DataFrame([market(b, f, d) for d in dd], index=dd).round(5)
    mk.index.name = "date"
    mk.to_csv(out / "bnf_market.csv")
    np.savez_compressed(out / "bnf_feat.npz", days=dd.values.astype("datetime64[D]").astype("int64"), tickers=np.array(b.tickers),
                        sector=np.array([sec[t] for t in b.tickers]), d=d_i.astype(np.int16), t=t_i.astype(np.int16),
                        names=np.array(KEEP), scale=np.array([scale[k] for k in KEEP]), log=np.array([k in LOG for k in KEEP]),
                        **{f"x_{k}": v for k, v in data.items()})
    log(f"export: {len(dd)} 日・{len(d_i)} 行・{(out / 'bnf_feat.npz').stat().st_size / 1e6:.1f} MB")


def crash(b, f, out: Path, log=print) -> None:
    """急落のときの判断の日に、指数の乖離が直近1年でどれくらい深かったか。"""
    n = b.index["^N225"]
    c = n["Close"]
    dev = c / c.rolling(25).mean() - 1
    low = dev.shift(1).rolling(250).min()
    le20 = (f["dev25"] <= -0.20).sum(axis=1) / f["dev25"].notna().sum(axis=1)
    rows = []
    for d in ("2001-09-17", "2001-12-21", "2002-02-06", "2002-10-10", "2003-03-11", "2004-05-10", "2004-05-17", "2006-01-18", "2006-06-13", "2007-02-28",
              "2007-03-05", "2007-08-16", "2007-08-17", "2007-09-18", "2007-10-22", "2007-11-12", "2008-01-16", "2008-01-21", "2008-01-22", "2008-03-17",
              "2008-10-06", "2008-10-07", "2008-10-08", "2008-10-09", "2008-10-10", "2008-10-16", "2008-10-22", "2008-10-23", "2008-10-24",
              "2008-10-27", "2008-10-28", "2008-11-07", "2008-11-20"):
        t = pd.Timestamp(d)
        if t not in c.index:
            continue
        k = c.index.get_loc(t)
        p = c.iloc[k - 1]
        rows.append({"date": d, "day": c[t] / p - 1, "open": n["Open"][t] / p - 1, "high": n["High"][t] / p - 1, "low": n["Low"][t] / p - 1, "dev25": dev[t],
                     "deepest_before": low[t], "new_low": bool(dev[t] < low[t]), "le20": le20.get(t, np.nan),
                     "next": c.iloc[k + 1] / c[t] - 1, "next_high": n["High"].iloc[k + 1] / c[t] - 1, "after3": c.iloc[k + 3] / c[t] - 1})
    pd.set_option("display.width", 220)
    log("crash:\n" + (pd.DataFrame(rows).set_index("date") * 1.0).round(3).to_string())


def regime(path: str, late: str, out: Path, log=print) -> None:
    """日経平均の、25日線と60日の高値からの位置を日ごとに書き出す（地合いの線が長い期間でも効くかを見るため。割合だけ）。"""
    rows = []
    for p, a, z in ((path, "2000-01-01", "2009-06-29"), (late, "2009-06-30", "2026-01-30")):
        with np.load(p) as d:
            j = [str(t) for t in d["ix_tickers"]].index("^N225")
            x = pd.DataFrame(d["IX"][:, j, :4], index=pd.DatetimeIndex(d["ix_dates"].astype("datetime64[D]")), columns=["O", "H", "L", "C"]).dropna()
        ma = x["C"].rolling(25).mean()
        dev = x["C"] / ma - 1
        r = pd.DataFrame({"day": x["C"].pct_change(), "dev25": dev, "slope25": ma / ma.shift(5) - 1, "hi60": x["C"] / x["H"].rolling(60).max() - 1,
                          "deep250": dev.shift(1).rolling(250, min_periods=200).min(), "night": x["O"].shift(-1) / x["C"] - 1})
        rows.append(r[a:z])
    o = pd.concat(rows).round(6)
    o.index.name = "date"
    o.to_csv(out / "bnf_regime.csv.gz")
    log(f"regime: {len(o)} 日（{o.index[0].date()}〜{o.index[-1].date()}）")


def quiz(b, f, out: Path, log=print) -> None:
    from . import quiz as Q

    Q.write(b, f, sectors(load_universe(), b.tickers), out, log)


def main(argv: list[str]) -> int:
    steps, px, out = [s for s in argv[0].split() if s != "rule"], argv[1], Path(argv[2])      # rule は bnf.backtest が受け持つ
    out.mkdir(parents=True, exist_ok=True)
    if steps == ["regime"]:
        regime(px, str(Path(px).with_name("late.npz")), out)
        return 0
    if steps == ["diag"]:
        diag(px)
        return 0
    b = load(px, print)
    f = compute(b)
    for step in steps:
        {"check": check, "export": export, "crash": crash, "quiz": quiz}[step](b, f, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
