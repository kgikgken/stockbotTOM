"""その日の引けの時点で分かる「形」を、全部の銘柄について計算する（過去でも今日でも同じ計算）。

    dev25 は 25日線からの乖離率、vr は出来高が直近25日の平均の何倍か、pos はその日の値幅の中の引けの位置（1=高値引け）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MA = 25


@dataclass
class Bars:
    dates: np.ndarray                    # datetime64[D]
    tickers: list
    O: pd.DataFrame
    H: pd.DataFrame
    L: pd.DataFrame
    C: pd.DataFrame
    V: pd.DataFrame
    factor: pd.DataFrame                 # 当時の値段 = C × factor、当時の株数 = V ÷ factor
    index: dict = field(default_factory=dict)      # {"^N225": DataFrame(Open..Volume)}


LOTS = (1, 10, 50, 100, 500, 1000, 2000, 3000)          # 当時の売買単位
UNIT_YEN = (3e3, 1e7)                                    # 1単位を買うのに要る金額として、ありえる範囲


def _gcd(v: np.ndarray) -> int:
    v = v[np.isfinite(v) & (v > 0)]
    return int(np.gcd.reduce(np.round(v).astype(np.int64))) if len(v) else 0


def fix_volume(C: pd.DataFrame, V: pd.DataFrame, splits: list, log=None) -> pd.DataFrame:
    """Yahoo の出来高は、分割の割り直しが2回かかっていたり、かかっていなかったりする銘柄がある。売買代金（C×V）が当時の額になるように直す。

    期間の中の分割は、前後30日の売買代金のつながりで見る。期間のあとの分割は、売買単位（出来高の最大公約数）で見る。
    """
    V = V.copy()
    idx, end = C.index, C.index[-1]
    by: dict = {}
    for t, d, r in splits:
        if t in V.columns and r > 0 and not 1 / 3 < r < 3:          # 2分割くらいは、出来高の増減と区別がつかないので触らない
            by.setdefault(t, []).append((pd.Timestamp(d), float(r)))
    n = {"中で2回": 0, "中で0回": 0, "あとで2回": 0, "あとで0回": 0, "決められない": 0}
    for t, ev in by.items():
        late = float(np.prod([r for d, r in ev if d > end]))
        if late != 1.0:
            c, v = C[t].iloc[-250:], V[t].iloc[-250:]
            g, px = _gcd(v.to_numpy()), float((c * late).median())
            fit = {}
            for name, m in (("1回", late), ("2回", late * late), ("0回", 1.0)):        # V = 当時の株数 × m
                lot = g / m
                near = min(LOTS, key=lambda x: abs(np.log(max(lot, 1e-9) / x)))
                fit[name] = (abs(lot / near - 1) < 0.02 or (lot > 1 and abs(lot - round(lot)) < 0.01 and lot < 5000)) and UNIT_YEN[0] <= px * lot <= UNIT_YEN[1]
            if fit["1回"]:
                pass
            elif fit["2回"]:
                V[t] /= late
                n["あとで2回"] += 1
            elif fit["0回"]:
                V[t] *= late
                n["あとで0回"] += 1
            else:
                n["決められない"] += 1
        for d, r in sorted((e for e in ev if e[0] <= end), reverse=True):
            tov = (C[t] * V[t]).where(V[t] > 0)
            a, z = tov[idx < d].tail(30).median(), tov[idx >= d].head(30).median()
            if not (np.isfinite(a) and np.isfinite(z) and a > 0 and z > 0):
                continue
            k = np.log(a / z) / np.log(r)
            if k > 0.6:
                V.loc[idx < d, t] /= r
                n["中で2回"] += 1
            elif k < -0.6:
                V.loc[idx < d, t] *= r
                n["中で0回"] += 1
    if log:
        log(f"features: 出来高の割り直し {n}（分割のある銘柄 {len(by)}）")
    return V


def load(path: str, log=None) -> Bars:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    dates = d["dates"].astype("datetime64[D]")
    tickers = [str(t) for t in d["tickers"]]
    idx = pd.DatetimeIndex(dates)
    fr = {k: pd.DataFrame(d[k], index=idx, columns=tickers) for k in "OHLCV"}
    traded = (fr["V"].fillna(0) > 0).sum(axis=1) >= 0.3 * fr["C"].notna().sum(axis=1).clip(lower=1)     # 休業日の行を外す
    fr = {k: v[traded.values] for k, v in fr.items()}
    idx = fr["C"].index
    factor = pd.DataFrame(1.0, index=idx, columns=tickers)
    for t, s, r in zip(d["sp_ticker"], d["sp_date"].astype("datetime64[D]"), d["sp_ratio"]):
        if str(t) in factor.columns and r > 0:
            factor.loc[idx < pd.Timestamp(s), str(t)] *= float(r)
    sp = [(str(t), pd.Timestamp(x), float(r)) for t, x, r in zip(d["sp_ticker"], d["sp_date"].astype("datetime64[D]"), d["sp_ratio"])]
    fr["V"] = fix_volume(fr["C"], fr["V"], sp, log)
    ix = {}
    xd = pd.DatetimeIndex(d["ix_dates"].astype("datetime64[D]"))
    for j, name in enumerate(d["ix_tickers"]):
        f = pd.DataFrame(d["IX"][:, j, :], index=xd, columns=["Open", "High", "Low", "Close", "Volume"])
        ix[str(name)] = f[f["Close"].notna()]
    return Bars(idx.values.astype("datetime64[D]"), tickers, *[fr[k] for k in "OHLCV"], factor, ix)


def rsi(c: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def compute(b: Bars) -> dict[str, pd.DataFrame]:
    """{名前: 日付×銘柄 の表}。割合は小数（0.05 = 5%）。"""
    C, O, H, L = b.C, b.O, b.H, b.L
    V = b.V.where(b.V > 0)
    P = C.ffill(limit=5).shift(1)                                         # 前の日の終値
    ma = C.rolling(MA, min_periods=MA - 3).mean()
    sd = C.rolling(MA, min_periods=MA - 3).std()
    f = {
        "ret1": C / P - 1, "gap": O / P - 1, "intra": C / O - 1,
        "pos": ((C - L) / (H - L)).where(H > L),
        "range": (H - L) / P,
        "dev25": C / ma - 1, "dev5": C / C.rolling(5, min_periods=4).mean() - 1,
        "dev75": C / C.rolling(75, min_periods=60).mean() - 1,
        "boll": (C - ma) / sd.replace(0, np.nan),
        "slope25": ma / ma.shift(5) - 1,
        "ret3": C / C.shift(3) - 1, "ret5": C / C.shift(5) - 1, "ret20": C / C.shift(20) - 1, "ret60": C / C.shift(60) - 1,
        "ret120": C / C.shift(120) - 1,
        "hi20": C / H.rolling(20, min_periods=15).max() - 1, "hi60": C / H.rolling(60, min_periods=40).max() - 1,
        "hi250": C / H.rolling(250, min_periods=120).max() - 1,
        "lo20": C / L.rolling(20, min_periods=15).min() - 1,
        "vr": V / V.shift(1).rolling(MA, min_periods=10).mean(),
        "vr5": V.rolling(5, min_periods=3).mean() / V.shift(5).rolling(MA, min_periods=10).mean(),
        "rsi": rsi(C),
        "px": C * b.factor, "shares": V / b.factor, "tov": C * V,
        "on": O.shift(-1) / C - 1,                                        # ここから下は翌日の結果（選ぶのには使わない）
        "nx_high": H.shift(-1) / C - 1, "nx_close": C.shift(-1) / C - 1,
    }
    f["tov25"] = f["tov"].rolling(MA, min_periods=10).mean()
    return f


def sectors(universe: pd.DataFrame, tickers: list) -> pd.Series:
    m = dict(zip(universe["ticker"].astype(str), universe["sector"].astype(str)))
    return pd.Series([m.get(t, "不明") for t in tickers], index=tickers)


def sector_table(f: dict, sec: pd.Series, day, floor: float = 1e7) -> pd.DataFrame:
    """その日の業種の強さ（売買代金 floor 円以上の銘柄の、前の日比の平均・上がった割合・出来高の増え方）。"""
    x = pd.DataFrame({"sec": sec, "ret1": f["ret1"].loc[day], "vr": f["vr"].loc[day], "tov": f["tov"].loc[day],
                      "ret5": f["ret5"].loc[day]})
    x = x[(x["tov"] >= floor) & x["ret1"].notna() & (x["sec"] != "不明")]
    g = x.groupby("sec")
    t = pd.DataFrame({"n": g.size(), "ret1": g["ret1"].mean(), "up": g["ret1"].apply(lambda s: float((s > 0).mean())),
                      "vr": g["vr"].median(), "ret5": g["ret5"].mean(), "tov": g["tov"].sum()})
    return t.sort_values("ret1", ascending=False)


def market(b: Bars, f: dict, day) -> dict:
    """その日の引けの時点の地合い。米国は、その日の朝までに終わっている取引（前の晩）。"""
    d = pd.Timestamp(day)
    n = b.index["^N225"]["Close"]
    n = n[n.index <= d]
    ma = n.rolling(25).mean()
    r, t = f["ret1"].loc[d], f["tov"].loc[d]
    live = r.notna() & (t >= 1e7)
    dev = f["dev25"].loc[d][live]
    out = {"n225": float(n.iloc[-1]), "n225_ret1": float(n.iloc[-1] / n.iloc[-2] - 1), "n225_ret5": float(n.iloc[-1] / n.iloc[-6] - 1),
           "n225_ret20": float(n.iloc[-1] / n.iloc[-21] - 1), "n225_dev25": float(n.iloc[-1] / ma.iloc[-1] - 1),
           "n225_slope25": float(ma.iloc[-1] / ma.iloc[-6] - 1),
           "n225_from_hi60": float(n.iloc[-1] / n.iloc[-60:].max() - 1),
           "stocks": int(live.sum()), "up": float((r[live] > 0).mean()), "ew_ret1": float(r[live].clip(-.35, .35).mean()),
           "dev_med": float(dev.median()), "dev_le20": float((dev <= -.20).mean()), "dev_le30": float((dev <= -.30).mean())}
    i = int(np.searchsorted(b.dates, np.datetime64(d.date())))
    yday = pd.Timestamp(b.dates[i - 1])
    tomorrow = pd.Timestamp(b.dates[i + 1]) if i + 1 < len(b.dates) else None
    for k, name in (("^GSPC", "sp500"), ("^IXIC", "nasdaq"), ("^DJI", "dow")):
        u = b.index[k]["Close"]
        now = u[u.index < d].iloc[-1]                                                # その日の朝までに終わった取引
        out[f"{name}_prev"] = float(now / u[u.index < yday].iloc[-1] - 1)            # 前の営業日の朝からの動き（前の晩）
        out[f"{name}_next"] = float(u[u.index < tomorrow].iloc[-1] / now - 1) if tomorrow is not None else np.nan   # 持ち越した晩
    return out
