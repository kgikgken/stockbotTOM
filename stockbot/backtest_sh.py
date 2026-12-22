"""過去の答え合わせ（新天地流。3通目）: shintenchi.screen を過去の日に当てはめて、買い候補・底打ち候補の成績を出す。

GitHub Actions の中で動かす（.github/workflows/backtest_sh.yml）:
    python -m stockbot.backtest_sh weekly WEEKLY.npz                  … 約20年分の週足（今の銘柄リスト）
    python -m stockbot.backtest_sh run HIST.npz WEEKLY.npz OUT.csv.gz FIRST LAST STEP SHARD NSHARDS
    python -m stockbot.backtest_sh combine OUTDIR PART1 PART2 ...
    python -m stockbot.backtest_sh rescore HIST.npz PICKS.csv.gz OUT.csv.gz
                                                 … 前に作った候補（判定が前の版のもの）を、長く持つ採点でも数え直す

本番と同じ入力を作って shintenchi.screen をそのまま呼ぶ（判定のコードは本番と同じもの）:
- 日報の日 D の判定は、D の前の営業日 t までの足で行う。
- 対象は本番と同じく、日報の銘柄ループで流動性（20日平均の売買代金3億円以上）を満たした銘柄（4か月に60本以上ある銘柄）。
- 日足は D の1年前から t まで（本番の period=1y）。
- 週足は D の10年前から（本番の period=10y）。済んだ週は Yahoo の週足、D の週の途中の分は日足から作る
  （本番が朝 8:27 に取る週足の最後の足と同じ中身）。
- 候補は本番と同じく、点数の高い順に5つ（買い候補）と、損益比の高い順に3つ（底打ち候補）。
答え合わせは stockbot/record.py と同じルール（買い候補は買い目安の中ほどに指値、底打ち候補は寄りで買う。目標・損切り）。
買い候補は20営業日（ret・topix など）と、長く持つ採点の120営業日（ret_long・topix_long など）の両方で数える。
日を STEP 営業日おきにとる（候補は何日も続けて出るので、毎日でなくても成績は変わらない）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import shintenchi

from .backtest import FIELDS, ST_SL, ST_TIME, ST_TP, TOPIX_ETF, _download_many, evaluate, load
from .config import CFG
from .screen import MIN_AVG_TURNOVER

R = CFG["run"]
DONE = (ST_TP, ST_SL, ST_TIME)
HOLD, HOLD_LONG, FILL_DAYS = R["hold_days"], R["hold_days_sh_buy"], R["fill_days"]


# ==========================================
# 週足を取る（Actions の中で）
# ==========================================

def download_weekly(path: str, years: int = 20, log=print) -> None:
    from .data import load_universe

    tickers = load_universe()["ticker"].astype(str).tolist()
    frames = _download_many(tickers, f"{years}y", 100, log, interval="1wk")
    got = [t for t in tickers if t in frames]
    idx = pd.DatetimeIndex(sorted(set().union(*[set(pd.DatetimeIndex(f.index).normalize()) for f in frames.values()])))
    arrays = {}
    for field in FIELDS:
        cols = {}
        for t in got:
            s = frames[t][field].astype(float)
            s.index = pd.DatetimeIndex(s.index).normalize()
            cols[t] = s[~s.index.duplicated(keep="last")]
        arrays[field] = pd.DataFrame(cols, index=idx).reindex(columns=got).to_numpy(dtype=np.float64)
    np.savez_compressed(path, dates=idx.values.astype("datetime64[D]").astype("int64"), tickers=np.array(got),
                        O=arrays["Open"], H=arrays["High"], L=arrays["Low"], C=arrays["Close"], V=arrays["Volume"])
    log(f"backtest_sh: 保存 {path}（{len(idx)} 週 × {len(got)} 銘柄）")


def load_weekly(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    w = {k: z[k] for k in z.files}
    w["dates"] = w["dates"].astype("datetime64[D]")
    w["tickers"] = [str(t) for t in w["tickers"]]
    return w


# ==========================================
# 本番と同じ入力を作る
# ==========================================

def _monday(d: np.datetime64) -> np.datetime64:
    """その日の週の月曜（Yahoo の週足の日付）。"""
    d = np.datetime64(d, "D")
    return d - np.timedelta64(int((d.astype("int64") - 4) % 7), "D")   # 1970-01-05 は月曜


class Series:
    """1銘柄の足（足のある日だけ）。"""

    def __init__(self, dates, o, h, l, c, v):
        self.dates, self.o, self.h, self.l, self.c, self.v = dates, o, h, l, c, v

    def frame(self, a: int, b: int) -> pd.DataFrame:
        return pd.DataFrame({"Open": self.o[a:b], "High": self.h[a:b], "Low": self.l[a:b], "Close": self.c[a:b],
                             "Volume": self.v[a:b]}, index=pd.DatetimeIndex(self.dates[a:b]))


def _series(arrs: dict, j: int, dates: np.ndarray) -> Series | None:
    ok = np.isfinite(arrs["C"][:, j]) & np.isfinite(arrs["O"][:, j])
    if not ok.any():
        return None
    return Series(dates[ok], *(arrs[k][ok, j] for k in ("O", "H", "L", "C", "V")))


def daily_input(s: Series, t: np.datetime64, D: np.datetime64) -> pd.DataFrame | None:
    """本番の fetch_daily（period=1y）と同じ範囲: D の1年前から t まで。"""
    start = (pd.Timestamp(D) - pd.DateOffset(years=1)).to_datetime64().astype("datetime64[D]")
    a = int(np.searchsorted(s.dates, start, side="left"))
    b = int(np.searchsorted(s.dates, t, side="right"))
    return s.frame(a, b) if b > a else None


def weekly_input(ws: Series | None, s: Series, t: np.datetime64, D: np.datetime64) -> pd.DataFrame | None:
    """本番の fetch_weekly（period=10y）と同じ中身: D の10年前から、済んだ週は週足、D の週の途中は日足から。"""
    mon = _monday(D)
    start = (pd.Timestamp(D) - pd.DateOffset(years=10)).to_datetime64().astype("datetime64[D]")
    parts = []
    if ws is not None:
        a = int(np.searchsorted(ws.dates, start, side="left"))
        b = int(np.searchsorted(ws.dates, mon, side="left"))
        if b > a:
            parts.append(ws.frame(a, b))
    a = int(np.searchsorted(s.dates, mon, side="left"))
    b = int(np.searchsorted(s.dates, t, side="right"))
    if b > a:
        parts.append(pd.DataFrame({"Open": [s.o[a]], "High": [s.h[a:b].max()], "Low": [s.l[a:b].min()],
                                   "Close": [s.c[b - 1]], "Volume": [s.v[a:b].sum()]},
                                  index=pd.DatetimeIndex([mon])))
    if not parts:
        return None
    return pd.concat(parts)


def liquid_on(s: Series, t: np.datetime64, D: np.datetime64, turn20: np.ndarray) -> bool:
    """日報の銘柄ループの足切り（4か月に60本以上・20日平均の売買代金3億円以上）。"""
    b = int(np.searchsorted(s.dates, t, side="right"))
    if b == 0:
        return False
    start = (pd.Timestamp(D) - pd.DateOffset(months=4)).to_datetime64().astype("datetime64[D]")
    a = int(np.searchsorted(s.dates, start, side="left"))
    if b - a < 60:
        return False
    return bool(np.isfinite(turn20[b - 1]) and turn20[b - 1] >= MIN_AVG_TURNOVER)


# ==========================================
# 答え合わせ
# ==========================================

def outcome(s: Series, topix: Series | None, D, market_entry: bool, entry: float, tp: float, sl: float,
            hold: int) -> dict:
    """1つの候補の結果と、買った日の寄り → 売った日の引けの TOPIX。"""
    k = int(np.searchsorted(s.dates, np.datetime64(D, "D"), side="left"))
    st, fi, fill, ei, ex = evaluate(s.o, s.h, s.l, s.c, k, np.nan if market_entry else entry, round(tp, 2), round(sl, 2),
                                    market_entry, hold, FILL_DAYS)
    done = st in DONE
    tpx = np.nan
    if done and topix is not None:
        a = int(np.searchsorted(topix.dates, s.dates[fi]))
        b = int(np.searchsorted(topix.dates, s.dates[ei]))
        if a < len(topix.dates) and b < len(topix.dates):
            tpx = (topix.c[b] / topix.o[a] - 1) * 100
    return {"status": st, "fill_date": str(s.dates[fi]) if fi >= 0 else "", "exit_date": str(s.dates[ei]) if done else "",
            "ret": (ex / fill - 1) * 100 if done else np.nan, "days": (ei - fi + 1) if done else np.nan, "topix": tpx}


def long_outcome(s: Series, topix: Series | None, D, kind: str, entry: float, tp: float, sl: float) -> dict:
    """長く持つ採点（買い候補だけ）。列の名前に _long を付ける。"""
    if kind != "sh_buy":
        return {}
    res = outcome(s, topix, D, False, entry, tp, sl, HOLD_LONG)
    return {f"{k}_long": v for k, v in res.items()}


def rescore(h: dict, picks: pd.DataFrame) -> pd.DataFrame:
    """前に作った候補の表に、長く持つ採点の列を付ける。"""
    col = {t: j for j, t in enumerate(h["tickers"])}
    topix = _series(h, col[TOPIX_ETF], h["dates"])
    series = {t: _series(h, col[t], h["dates"]) for t in picks["ticker"].unique() if t in col}
    rows = [long_outcome(series[r["ticker"]], topix, r["date"], r["list"], r["entry"], r["tp"], r["sl"])
            if series.get(r["ticker"]) is not None else {} for r in picks.to_dict("records")]
    return pd.concat([picks, pd.DataFrame(rows, index=picks.index)], axis=1)


# ==========================================
# 過去の日に当てはめる
# ==========================================

def replay(h: dict, wk: dict, universe: pd.DataFrame, days: list, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = h["dates"]
    col = {t: j for j, t in enumerate(h["tickers"])}
    wcol = {t: j for j, t in enumerate(wk["tickers"])}
    nxt = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    uni = universe[universe["ticker"].isin(col)].reset_index(drop=True)
    series, wseries, turn = {}, {}, {}
    for _, r in uni.iterrows():
        t = r["ticker"]
        s = _series(h, col[t], dates)
        if s is None or len(s.dates) < 80:
            continue
        series[t] = s
        turn[t] = pd.Series(s.c * s.v).rolling(20, min_periods=1).mean().to_numpy()
        if t in wcol:
            wseries[t] = _series(wk, wcol[t], wk["dates"])
    names = dict(zip(uni["ticker"], zip(uni["name"], uni["sector"])))
    topix = _series(h, col[TOPIX_ETF], dates) if TOPIX_ETF in col else None
    hold = HOLD

    def simple(s: Series, D) -> tuple[float, float]:
        k = int(np.searchsorted(s.dates, D, side="left"))
        if k + hold - 1 >= len(s.c):
            return np.nan, np.nan
        ret = (s.c[k + hold - 1] / s.o[k] - 1) * 100
        tpx = np.nan
        if topix is not None:
            a = int(np.searchsorted(topix.dates, s.dates[k]))
            b = int(np.searchsorted(topix.dates, s.dates[k + hold - 1]))
            if a < len(topix.dates) and b < len(topix.dates) and topix.dates[a] == s.dates[k] and topix.dates[b] == s.dates[k + hold - 1]:
                tpx = (topix.c[b] / topix.o[a] - 1) * 100
        return ret, tpx

    picks, pool = [], []
    t0 = time.time()
    for n, t in enumerate(days):
        t = np.datetime64(t, "D")
        D = nxt.get(t)
        if D is None:
            continue
        daily, weekly = {}, {}
        for tk, s in series.items():
            if not liquid_on(s, t, D, turn[tk]):
                continue
            d = daily_input(s, t, D)
            if d is None:
                continue
            daily[tk] = (*names[tk], d)
            w = weekly_input(wseries.get(tk), s, t, D)
            if w is not None:
                weekly[tk] = w
        res = shintenchi.screen(daily, weekly, {}, log=lambda m: None)
        regime_note = {"n_liquid": len(daily), "n_candidates": res["n_candidates"], "n_too_high": res["n_too_high"],
                       "n_not_right": res["n_not_right"]}
        for kind, rows in (("sh_buy", res["candidates"]), ("sh_bottom", res["bottoms"])):
            for rank, r in enumerate(rows, 1):
                s = series[r["ticker"]]
                entry = round((r["buy_low"] + r["buy_high"]) / 2.0, 2) if kind == "sh_buy" else np.nan
                res20 = outcome(s, topix, D, kind != "sh_buy", entry, r["tp"], r["sl"], hold)
                sim, tpx_sim = simple(s, D)
                picks.append({
                    "data_date": str(t), "date": str(D), "list": kind, "rank": rank, "ticker": r["ticker"],
                    "name": r["name"], "sector": r["sector"], "stage": r["stage"], "price": r["price"],
                    "score": r.get("score", np.nan), "rr": r["rr"],
                    "labels": " / ".join(r.get("labels", [])) if kind == "sh_buy" else r.get("kind", ""),
                    "entry": entry, "tp": r["tp"], "sl": r["sl"], **res20,
                    "simple": sim, "topix_simple": tpx_sim, **regime_note,
                    **long_outcome(s, topix, D, kind, entry, r["tp"], r["sl"]),
                })
        sims = [simple(series[tk], D) for tk in daily]
        vals = np.array([x[0] for x in sims], dtype=float)
        tpx = np.array([x[1] for x in sims], dtype=float)
        pool.append({"data_date": str(t), "date": str(D), "n_liquid": len(daily),
                     "pool_simple": np.nanmean(vals) if np.isfinite(vals).any() else np.nan,
                     "pool_win": np.nanmean(vals > 0) * 100 if np.isfinite(vals).any() else np.nan,
                     "topix_simple": np.nanmean(tpx) if np.isfinite(tpx).any() else np.nan,
                     "n_candidates": res["n_candidates"], "n_too_high": res["n_too_high"],
                     "n_not_right": res["n_not_right"], **{f"stage_{k}": v for k, v in res["stages"].items()}})
        if n % 10 == 0:
            log(f"backtest_sh: {n + 1}/{len(days)} 日（{t}、流動性 {len(daily)} 銘柄、{time.time() - t0:.0f}秒）")
    return pd.DataFrame(picks), pd.DataFrame(pool)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "weekly":
        download_weekly(argv[1])
        return 0
    if argv[0] == "run":
        from .data import load_universe

        hist, weekly, out = argv[1], argv[2], argv[3]
        first, last, step, shard, nshards = argv[4], argv[5], int(argv[6]), int(argv[7]), int(argv[8])
        h = load(hist)
        wk = load_weekly(weekly)
        d = h["dates"]
        days = d[(d >= np.datetime64(first)) & (d <= np.datetime64(last))][::step]
        days = [x for i, x in enumerate(days) if i % nshards == shard]
        print(f"backtest_sh: {len(days)} 日（{step}営業日おき、{shard + 1}/{nshards} 組目）")
        picks, pool = replay(h, wk, load_universe(), days)
        picks.to_csv(out, index=False)
        pool.to_csv(out.replace("picks", "pool"), index=False)
        print(f"backtest_sh: 候補 {len(picks)} 件 → {out}")
        return 0
    if argv[0] == "rescore":
        out = rescore(load(argv[1]), pd.read_csv(argv[2]))
        out.to_csv(argv[3], index=False)
        print(f"backtest_sh: 数え直し {len(out)} 件 → {argv[3]}")
        return 0
    if argv[0] == "combine":
        outdir = Path(argv[1])
        outdir.mkdir(parents=True, exist_ok=True)
        parts = argv[2:]
        picks = pd.concat([pd.read_csv(p) for p in parts if "picks" in Path(p).name], ignore_index=True)
        pool = pd.concat([pd.read_csv(p) for p in parts if "pool" in Path(p).name], ignore_index=True)
        picks.sort_values(["data_date", "list", "rank"]).to_csv(outdir / "sh_picks.csv.gz", index=False)
        pool.sort_values("data_date").to_csv(outdir / "sh_pool.csv.gz", index=False)
        print(f"backtest_sh: まとめ 候補 {len(picks)} 件・{pool['data_date'].nunique()} 日 → {outdir}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
