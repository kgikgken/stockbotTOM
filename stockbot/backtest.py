"""過去の答え合わせ（バックテスト）: 今の日報の候補（Core・Watch）を過去の毎日に当てはめて、成績を出す。

GitHub Actions の中で動かす（Yahoo に届くのは Actions だけ。.github/workflows/backtest.yml）:
    python -m stockbot.backtest download HIST.npz        … 約10年分の日足（今の銘柄リスト＋米国の指数＋TOPIX ETF）
    python -m stockbot.backtest run HIST.npz OUTDIR [最初の日 最後の日 [入れ方 [くじ引きの数]]]
                                                         … 毎日の候補を作って答え合わせし、CSV に書く

判定は stockbot/screen.py と同じ式・同じ数字（config.toml）。過去を再現するときの決めごと:
- 日報の日 D の候補は、D の前の営業日までの日足で作る（朝 8:27 の日報と同じ）。米国の指数は D より前の最後の2日。
- 本番の銘柄ループは「4か月分」の日足で計算する。75日線は、その4か月に75本そろうときだけ使う（本番と同じ）。
  それ以外の線・RSI・ATR・出来高の平均は、直近の本数だけで決まるので、長い日足で計算しても同じ値になる。
- 決算の前後の除外はしない（過去の決算日が手に入らない）。信用残の除外も本番どおり無し。
- 銘柄は今の銘柄リスト（途中で上場廃止になった銘柄は入らない＝生き残った銘柄だけ）。比べる相手の
  「同じ日に条件を問わず選んだ銘柄」も同じリストから選ぶので、選び方の差は比べられる。
- 答え合わせは stockbot/record.py と同じルール（IN目安の指値・目標・損切り・20営業日）。
- 右肩上がりの足切り（stockbot/trend_quality.py）も本番と同じ関数で、上位を選ぶ前に入れる。variants で
  「足切りなし（off）」と段階ごと（loose / standard / strict）を一度に作れる（picks の variant 列）。
  日足は10年分から、その日までの足で測る（本番は2年分を取るが、使うのは直近240本と移動平均だけなので同じ値）。
- ShortTerm は 2026-12-22 にやめたので作らない（それまでの結果は backtest-results の picks.csv.gz に残る。
  足切りつきの当てはめは tq_picks.csv.gz）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import trend_quality as tq
from .clock import holidays
from .config import CFG
from .market import calc_market_fit, calc_theme_score, ten_year_yield
from .screen import (
    HIGH_BETA_A, HIGH_BETA_B, MA_TOL_BASE, MAX_ATR_MULTIPLE, MAX_ATR_RATIO, MIN_AVG_TURNOVER, RSI_MAX,
    RSI_MIN, VOLUME_SOLDOUT_RATIO, VOLUME_SPIKE_STRONG, VOLUME_SPIKE_WEAK,
)

M = CFG["market"]
L = CFG["lists"]
R = CFG["run"]
US_TICKERS = list(M["us_tickers"]) + [M["vix_ticker"], M["tnx_ticker"]]
TOPIX_ETF = "1306.T"
FIELDS = ("Open", "High", "Low", "Close", "Volume")
WINDOW_MONTHS = 4          # 本番の history.period（4mo）
HOLDOUT = ("2026-02-01", "2026-08-01")   # 前の検証で取っておいた期間（この期間の日報・値動きは使わない）

# 答え合わせの状態（record.py と同じ言葉）
ST_OPEN, ST_NOFILL, ST_TP, ST_SL, ST_TIME = "途中", "買えず", "目標到達", "損切り", "期限"


# ==========================================
# 日足を取る（Actions の中で）
# ==========================================

def _download_many(tickers: list[str], period: str, chunk: int, log=print, interval: str = "1d") -> dict:
    """まとめて取る（stockbot.data.fetch_histories と同じ取り方）。戻り値: {銘柄: Open..Volume の表}"""
    import yfinance as yf

    from .data import _one

    out: dict = {}
    for size in (chunk, 20):
        missing = [t for t in tickers if t not in out]
        if not missing:
            break
        for i in range(0, len(missing), size):
            part = missing[i:i + size]
            try:
                raw = yf.download(part, period=period, interval=interval, auto_adjust=False,
                                  progress=False, group_by="ticker", threads=4)
            except Exception as e:
                log(f"backtest: 取得に失敗（{len(part)}銘柄）: {e!r}"[:200])
                raw = None
            for t in part:
                df = _one(raw, t)
                if df is not None:
                    out[t] = df.droplevel(1, axis=1)[list(FIELDS)]
            time.sleep(1.0)
    missing = [t for t in tickers if t not in out]
    for t in missing[:200]:
        try:
            raw = yf.download(t, period=period, interval=interval, auto_adjust=False, progress=False)
            if raw is not None and len(raw):
                raw.columns = raw.columns.get_level_values(0) if isinstance(raw.columns, pd.MultiIndex) else raw.columns
                out[t] = raw[list(FIELDS)].dropna(how="all")
        except Exception:
            pass
    log(f"backtest: {len(out)}/{len(tickers)} 銘柄（{period}・{interval}）")
    return out


def _stack(frames: dict, tickers: list[str]) -> tuple[np.ndarray, dict]:
    """銘柄ごとの表を、日付×銘柄の配列（足が無いところは NaN）にする。"""
    idx = sorted(set().union(*[set(pd.DatetimeIndex(f.index).normalize()) for f in frames.values()]))
    idx = pd.DatetimeIndex(idx)
    arrays = {}
    for field in FIELDS:
        cols = {}
        for t in tickers:
            f = frames.get(t)
            if f is None:
                continue
            s = f[field].astype(float)
            s.index = pd.DatetimeIndex(s.index).normalize()
            cols[t] = s[~s.index.duplicated(keep="last")]
        arrays[field] = pd.DataFrame(cols, index=idx).reindex(columns=tickers).to_numpy(dtype=np.float64)
    return idx.values.astype("datetime64[D]"), arrays


def download(path: str, years: int = 10, log=print) -> None:
    from .data import load_universe

    tickers = load_universe()["ticker"].astype(str).tolist()
    jp = _download_many(tickers + [TOPIX_ETF], f"{years}y", 100, log)
    us = _download_many(US_TICKERS, f"{years}y", 10, log)
    jp_tickers = [t for t in tickers + [TOPIX_ETF] if t in jp]
    jp_dates, a = _stack(jp, jp_tickers)
    us_dates, u = _stack(us, US_TICKERS)
    np.savez_compressed(
        path, dates=jp_dates.astype("int64"), tickers=np.array(jp_tickers),
        O=a["Open"], H=a["High"], L=a["Low"], C=a["Close"], V=a["Volume"],
        us_dates=us_dates.astype("int64"), us_tickers=np.array(US_TICKERS), us_close=u["Close"],
    )
    log(f"backtest: 保存 {path}（{len(jp_dates)} 日 × {len(jp_tickers)} 銘柄、米国 {len(us_dates)} 日）")


def load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    h = {k: z[k] for k in z.files}
    h["dates"] = h["dates"].astype("datetime64[D]")
    h["us_dates"] = h["us_dates"].astype("datetime64[D]")
    h["tickers"] = [str(t) for t in h["tickers"]]
    h["us_tickers"] = [str(t) for t in h["us_tickers"]]
    return h


def _holiday_array() -> np.ndarray:
    return np.array(sorted(holidays()), dtype="datetime64[D]")


def drop_holidays(h: dict) -> dict:
    """yfinance の日足に入っている東証の休業日の行を外す（2017-07〜2018-12 に、値が動かない行が20日ほどある）。
    休業日の表は 2015 年から（それより前は出来高0の行を外す: topix_series）。"""
    keep = ~np.isin(h["dates"], _holiday_array())
    if keep.all():
        return h
    out = dict(h)
    out["dates"] = h["dates"][keep]
    for k in ("O", "H", "L", "C", "V"):
        if k in h:
            out[k] = h[k][keep]
    return out


# ==========================================
# 地合い（日報の日ごと）
# ==========================================

def regimes(h: dict, report_days: np.ndarray) -> pd.DataFrame:
    """日報の日 D ごとの地合い（stockbot.market.calc_market_summary と同じ式）。米国は D より前の最後の2日。"""
    us_dates = h["us_dates"]
    close = h["us_close"]
    names = h["us_tickers"]
    rows = []
    for d in report_days:
        k = np.searchsorted(us_dates, d, side="left")      # D より前の日の数
        vals = {}
        for j, t in enumerate(names):
            s = close[:k, j]
            s = s[np.isfinite(s)]
            last = s[-1] if len(s) >= 1 else np.nan
            prev = s[-2] if len(s) >= 2 else np.nan
            chg = (last / prev - 1.0) * 100.0 if np.isfinite(last) and np.isfinite(prev) and prev != 0 else np.nan
            vals[t] = (last, chg)
        score = 50
        us = [vals[t][1] for t in M["us_tickers"]]
        us_valid = [x for x in us if np.isfinite(x)]
        if us_valid:
            score += max(-15, min(15, sum(us_valid) / len(us_valid) * 5))
        vix = vals[M["vix_ticker"]][0]
        y10 = ten_year_yield(vals[M["tnx_ticker"]][0])
        if np.isfinite(vix):
            if vix < M["vix_low"]:
                score += 10
            elif vix > M["vix_high"]:
                score -= 20
        if np.isfinite(y10):
            if y10 < M["y10_low"]:
                score += 5
            elif y10 > M["y10_high"]:
                score -= 5
        score = int(max(0, min(100, score)))
        regime = ("risk_on" if score >= M["risk_on_threshold"]
                  else "risk_off" if score <= M["risk_off_threshold"] else "neutral")
        rows.append({"date": d, "score": score, "regime": regime})
    return pd.DataFrame(rows)


# ==========================================
# 1銘柄ぶんの毎日の判定（stockbot/screen.py と同じ式）
# ==========================================

def _tolerance(ticker: str) -> float:
    if ticker in HIGH_BETA_A:
        return MA_TOL_BASE + 0.003
    if ticker in HIGH_BETA_B:
        return MA_TOL_BASE + 0.001
    return MA_TOL_BASE


def ticker_days(ticker: str, dates: np.ndarray, o, h, l, c, v, report_day: np.ndarray) -> pd.DataFrame:
    """1銘柄の、足のある毎日（その日を「日報の前の営業日」とみなす）の判定に使う値。

    dates などは、その銘柄に足のある日だけ（日付順）。report_day はそれぞれの日の次の営業日（日報の日）。
    """
    idx = pd.DatetimeIndex(dates)
    c_s = pd.Series(c, index=idx)
    v_s = pd.Series(v, index=idx)
    h_s = pd.Series(h, index=idx)
    l_s = pd.Series(l, index=idx)
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "vol": v}, index=idx)
    df["ma5"] = c_s.rolling(5).mean()
    df["ma10"] = c_s.rolling(10).mean()
    df["ma25"] = c_s.rolling(25).mean()
    df["ma75"] = c_s.rolling(75).mean()
    delta = c_s.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.rolling(14).mean() / loss.rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + rs))
    prev_c = c_s.shift(1)
    tr = pd.concat([h_s - l_s, (h_s - prev_c).abs(), (l_s - prev_c).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["turn20"] = (c_s * v_s).rolling(20, min_periods=1).mean()
    df["atr60"] = df["atr"].rolling(60, min_periods=1).mean()
    for n in (30, 20, 10, 5, 2):
        df[f"v{n}"] = v_s.rolling(n, min_periods=1).mean()
    df["prev_close"] = prev_c
    df["prev_vol"] = v_s.shift(1)
    df["ma25_prev"] = df["ma25"].shift(1)
    df["high10"] = c_s.rolling(10, min_periods=1).max()
    df["high5"] = c_s.rolling(5, min_periods=1).max()
    df["low5"] = c_s.rolling(5, min_periods=1).min()
    # 本番の「4か月分」の窓に入る本数（日報の日の4か月前から、その日まで）
    start = (pd.DatetimeIndex(report_day) - pd.DateOffset(months=WINDOW_MONTHS)).values.astype("datetime64[D]")
    pos = np.arange(len(dates))
    first = np.searchsorted(dates, start, side="left")
    df["window"] = pos - first + 1
    df.loc[df["window"] < 75, "ma75"] = np.nan     # 本番は4か月に75本そろわないと75日線が出ない
    df["report_day"] = report_day
    return df


def judge(ticker: str, df: pd.DataFrame) -> pd.DataFrame:
    """毎日の判定（足切り・Core/Watch と売買の目安）。"""
    c, o, h, l = df["close"], df["open"], df["high"], df["low"]
    ma5, ma10, ma25, ma75 = df["ma5"], df["ma10"], df["ma25"], df["ma75"]
    rsi, atr = df["rsi"], df["atr"]
    out = pd.DataFrame(index=df.index)

    # 足切り（流動性・値動きの荒さ）
    liquid = df["turn20"] >= MIN_AVG_TURNOVER
    atr_ok = np.isfinite(atr) & np.isfinite(c) & (c > 0)
    vol_ok = atr_ok & (atr / c <= MAX_ATR_RATIO) & ~(np.isfinite(df["atr60"]) & (atr > df["atr60"] * MAX_ATR_MULTIPLE))
    vol_ok &= df["atr60"].notna()
    base = liquid & vol_ok & (df["window"] >= 60)

    # 上昇トレンド
    finite_trend = np.isfinite(ma10) & np.isfinite(ma25) & np.isfinite(ma75) & np.isfinite(c) & np.isfinite(df["ma25_prev"])
    slope = (ma25 - df["ma25_prev"]) / df["ma25_prev"]
    trend = finite_trend & (ma10 >= ma25) & (ma25 >= ma75) & (c >= ma75) & (slope > 0)

    # 押し目
    tol = _tolerance(ticker)
    dist = ((c - ma25).abs() / ma25).where(ma25 != 0, np.inf)
    finite_pb = np.isfinite(c) & np.isfinite(ma25) & np.isfinite(rsi)
    pullback = finite_pb & (dist <= tol) & (rsi >= RSI_MIN) & (rsi <= RSI_MAX)

    # Edge（calc_entry_edge）
    edge = pd.Series(0, index=df.index, dtype=float)
    edge += np.where(trend, 20, 0)
    ts = pd.Series(0.0, index=df.index)
    ok_ts = np.isfinite(ma25) & np.isfinite(df["ma25_prev"]) & np.isfinite(ma75)
    spread = (ma25 - ma75) / ma75
    ts += np.where(ok_ts & (slope > 0), np.minimum(10, slope * 2000), 0)
    ts += np.where(ok_ts & (spread > 0), np.minimum(10, spread * 50), 0)
    ts = np.floor(np.clip(ts, 0, 20))       # int() と同じ（0 以上なので切り捨て）
    edge += ts
    finite_d = np.isfinite(c) & np.isfinite(ma25) & (ma25 > 0)
    edge += np.where(finite_d & (dist <= tol * 0.5), 20,
                     np.where(finite_d & (dist <= tol), 15, np.where(finite_d & (dist <= tol * 2), 5, 0)))
    rsi_f = np.isfinite(rsi)
    edge += np.where(rsi_f & (rsi >= RSI_MIN) & (rsi <= 32), 15, np.where(rsi_f & (rsi > 32) & (rsi <= RSI_MAX), 5, 0))
    v30, v20, v10, v5, last2, last = df["v30"], df["v20"], df["v10"], df["v5"], df["v2"], df["vol"]
    has30 = df["window"] >= 30
    soldout = has30 & np.isfinite(v30) & (last < v30 * VOLUME_SOLDOUT_RATIO)
    weak = has30 & np.isfinite(v30) & (v5 > v30 * VOLUME_SPIKE_WEAK)
    strong = has30 & np.isfinite(v30) & (last > v30 * VOLUME_SPIKE_STRONG)
    cycle = has30 & (v20 > v10) & (v10 > v5) & (last2 > v5)
    edge += np.where(cycle & ~strong, 20, 0) + np.where(soldout, 5, 0) - np.where(weak, 15, 0) - np.where(strong, 20, 0)
    body = (c - o).abs()
    rng = h - l
    lower = np.where(c > o, c - l, o - l)
    long_lower = np.isfinite(rng) & (rng > 0) & np.isfinite(lower) & np.isfinite(body) & (lower / rng > 0.35) & (lower > body)
    edge += np.where(long_lower, 10, 0)
    edge = np.clip(edge, 0, 100).astype(int)

    # 売買の目安（calc_entry_price / calc_take_profit / calc_stop_loss）
    ok_e = np.isfinite(ma5) & np.isfinite(ma10) & np.isfinite(ma25)
    entry = np.where(ok_e, np.floor(ma5 * 0.2 + ma10 * 0.2 + ma25 * 0.6), np.nan)
    ok_tp = np.isfinite(df["high10"]) & np.isfinite(ma10)
    tp = np.where(ok_tp, np.floor(df["high10"] * 0.6 + ma10 * 0.4), np.floor(c))
    cands = np.vstack([df["low5"].to_numpy(), (ma25 * 0.985).to_numpy(), (c * 0.97).to_numpy()])
    sl = np.floor(np.nanmin(np.where(np.isfinite(cands), cands, np.inf), axis=0))
    risk = np.maximum(0, entry - sl)
    reward = np.maximum(0, tp - entry)
    rr = np.where((risk > 0) & (reward > 0), reward / np.where(risk > 0, risk, 1), 0.0)
    rr = np.where(np.isfinite(entry), rr, 0.0)
    rr_edge = np.where(rr < 0.8, np.maximum(0, edge - 10), np.where(rr >= 1.5, np.minimum(100, edge + 5), edge))

    cw = base & trend & pullback
    cls = np.where(cw & (edge >= L["core_min_edge"]), "core", np.where(cw & (edge >= L["watch_min_edge"]), "watch", ""))

    out["base"] = base
    out["cls"] = cls
    out["edge_raw"] = edge
    out["edge"] = rr_edge
    out["entry"], out["tp"], out["sl"], out["rr"] = entry, tp, sl, rr
    out["price"] = np.where(np.isfinite(c), np.floor(c), 0)
    out["report_day"] = df["report_day"]
    return out


# ==========================================
# 答え合わせ（stockbot/record.py の evaluate_pick と同じルール。速さのため配列で）
# ==========================================

def evaluate(o, h, l, c, s: int, entry: float, tp: float, sl: float, market_entry: bool, horizon: int,
             fill_days: int) -> tuple:
    """戻り値: (状態, 買った位置, 買値, 売った位置, 売値)。位置は配列の添字。s は日報の日の位置。"""
    n = len(o)
    if s >= n:
        return ST_OPEN, -1, np.nan, -1, np.nan
    if market_entry:
        fi, fill = s, float(o[s])
    else:
        if not np.isfinite(entry):
            return ST_OPEN, -1, np.nan, -1, np.nan
        fi = -1
        for i in range(s, min(n, s + fill_days)):
            if l[i] <= entry:
                fi, fill = i, float(min(o[i], entry))
                break
        if fi < 0:
            return (ST_NOFILL if n - s >= fill_days else ST_OPEN), -1, np.nan, -1, np.nan
    last = fi + horizon - 1
    for j in range(fi, min(n, last + 1)):
        first = j == fi
        if np.isfinite(sl) and l[j] <= sl:
            return ST_SL, fi, fill, j, ((sl if fill > sl else fill) if first else min(o[j], sl))
        if np.isfinite(tp) and h[j] >= tp:
            return ST_TP, fi, fill, j, (tp if first else max(o[j], tp))
    if n > last:
        return ST_TIME, fi, fill, last, float(c[last])
    return ST_OPEN, fi, fill, n - 1, float(c[n - 1])


# ==========================================
# 過去の毎日に当てはめる
# ==========================================

def _theme_fit_rank(sector: str, regime: str, edge: int) -> tuple[int, int, float]:
    market = {"regime": regime}
    theme = calc_theme_score(sector, market)
    fit = calc_market_fit(sector, market)
    if regime == "risk_on":
        w = (0.60, 0.20, 0.15)
    elif regime == "risk_off":
        w = (0.50, 0.25, 0.20)
    else:
        w = (0.55, 0.25, 0.15)
    return theme, fit, float(edge * w[0] + theme * w[1] + fit * w[2])


def default_variants() -> tuple[str, ...]:
    """本番と同じ選び方: 足切りが filter ならその段階、そうでなければ足切りなし（off）。"""
    s = tq.settings()
    return (s["tier"],) if s["mode"] == "filter" else ("off",)


def replay(h: dict, universe: pd.DataFrame, first_day: str, last_day: str, sample: int = 60,
           seed: int = 20261217, log=print, variants: tuple[str, ...] | None = None) -> dict:
    """戻り値: {"picks": 候補ごとの結果, "pool": 同じ日の比べる相手の結果, "days": 日ごとの地合い}

    variants: 右肩上がりの足切りの入れ方（"off" = 足切りなし、"loose" / "standard" / "strict" = その段階で外す）。
    既定は本番と同じ（default_variants）。picks の variant 列に、どの入れ方で選んだかが入る。
    """
    variants = tuple(variants or default_variants())
    tq_s = tq.settings()
    dates = h["dates"]
    tickers = h["tickers"]
    col = {t: j for j, t in enumerate(tickers)}
    report_next = np.empty(len(dates), dtype="datetime64[D]")
    report_next[:-1] = dates[1:]
    report_next[-1] = np.datetime64("NaT")
    fd, ld = np.datetime64(first_day), np.datetime64(last_day)
    in_range = (dates >= fd) & (dates <= ld) & ~np.isnat(report_next)
    days = dates[in_range]
    # 地合いは日報の日 D で決める（米国は D より前の最後の2日）。表は「日足の最後の日」で引けるようにする
    reg = regimes(h, report_next[in_range])
    reg["report_day"] = reg["date"]
    reg["date"] = days
    reg = reg.set_index("date")
    rng = np.random.default_rng(seed)
    hold, fill_days = R["hold_days"], R["fill_days"]

    tj = col.get(TOPIX_ETF)
    topix = None
    bench = None
    if tj is not None:
        ok = np.isfinite(h["C"][:, tj])
        topix = pd.DataFrame({"open": h["O"][ok, tj], "close": h["C"][ok, tj]}, index=pd.DatetimeIndex(dates[ok]))
        bench = topix["close"]

    uni = universe[universe["ticker"].isin(col)].reset_index(drop=True)
    per = {}           # 銘柄 → (足のある日, o, h, l, c)
    cand_rows, pool_rows = [], []
    t0 = time.time()
    for ui, row in uni.iterrows():
        t = row["ticker"]
        j = col[t]
        ok = np.isfinite(h["C"][:, j]) & np.isfinite(h["O"][:, j])
        if ok.sum() < 75:      # 75日線が出ない銘柄は候補にならない
            continue
        d = dates[ok]
        o_, h_, l_, c_, v_ = (h[k][ok, j] for k in ("O", "H", "L", "C", "V"))
        rd = report_next[ok]
        feat = ticker_days(t, d, o_, h_, l_, c_, v_, rd)
        jd = judge(t, feat)
        per[t] = (d, o_, h_, l_, c_)
        sel = jd[(jd.index >= pd.Timestamp(first_day)) & (jd.index <= pd.Timestamp(last_day))]
        sel = sel[sel["base"]]
        if len(sel) == 0:
            continue
        sel = sel.assign(ticker=t, name=row["name"], sector=row["sector"], uorder=ui)
        cand_rows.append(sel[sel["cls"] != ""])
        pool_rows.append(sel[["ticker", "uorder", "entry", "tp", "sl", "report_day"]])
        if ui % 500 == 0:
            log(f"backtest: 判定 {ui}/{len(uni)} 銘柄（{time.time() - t0:.0f}秒）")
    cands = pd.concat(cand_rows) if cand_rows else pd.DataFrame()
    pool = pd.concat(pool_rows) if pool_rows else pd.DataFrame()
    log(f"backtest: 判定おわり（{time.time() - t0:.0f}秒）。候補の行 {len(cands)}、比べる相手の行 {len(pool)}")

    tq_cache: dict = {}

    def trend(t, day) -> dict:
        """その日（日報の前の営業日）までの終値で測った右肩上がりの指標（本番と同じ関数）。"""
        key = (t, day)
        if key not in tq_cache:
            d, *_, c_ = per[t]
            k = int(np.searchsorted(d, np.datetime64(day, "D"), side="right"))
            close = pd.Series(c_[:k], index=pd.DatetimeIndex(d[:k]))
            tq_cache[key] = tq.evaluate(close, bench, tq_s)
        return tq_cache[key]

    def run_eval(t, rday, entry, tp, sl):
        d, o_, h_, l_, c_ = per[t]
        s = int(np.searchsorted(d, np.datetime64(rday, "D"), side="left"))
        st, fi, fill, ei, ex = evaluate(o_, h_, l_, c_, s, entry, tp, sl, False, hold, fill_days)
        ret = (ex / fill - 1) * 100 if st in (ST_TP, ST_SL, ST_TIME) else np.nan
        # 単純に「日報の日の寄りで買って、20営業日目の引けで売る」
        simple = (c_[s + hold - 1] / o_[s] - 1) * 100 if s + hold - 1 < len(c_) else np.nan
        tpx = tpx_simple = np.nan
        if topix is not None:
            if st in (ST_TP, ST_SL, ST_TIME):
                a, b = pd.Timestamp(d[fi]), pd.Timestamp(d[ei])
                if a in topix.index and b in topix.index:
                    tpx = (topix.at[b, "close"] / topix.at[a, "open"] - 1) * 100
            if s + hold - 1 < len(c_):
                a, b = pd.Timestamp(d[s]), pd.Timestamp(d[s + hold - 1])
                if a in topix.index and b in topix.index:
                    tpx_simple = (topix.at[b, "close"] / topix.at[a, "open"] - 1) * 100
        return {
            "status": st, "fill_date": str(d[fi]) if fi >= 0 else "", "exit_date": str(d[ei]) if st in (ST_TP, ST_SL, ST_TIME) else "",
            "ret": ret, "days": (ei - fi + 1) if st in (ST_TP, ST_SL, ST_TIME) else np.nan,
            "simple": simple, "topix": tpx, "topix_simple": tpx_simple,
        }

    # 日ごとに、本番と同じ並べ方で上位を選ぶ（右肩上がりの足切りは上位を選ぶ前）
    picks, pool_out = [], []
    t0 = time.time()
    by_day = dict(tuple(cands.groupby(level=0))) if len(cands) else {}
    pool_by_day = dict(tuple(pool.groupby(level=0))) if len(pool) else {}
    eval_cache: dict = {}
    for n_day, day in enumerate(days):
        ts = pd.Timestamp(day)
        regime = reg.at[day, "regime"] if day in reg.index else "neutral"
        g = by_day.get(ts)
        rows = []
        if g is not None:
            for _, r in g.iterrows():
                theme, fit, fr = _theme_fit_rank(r["sector"], regime, int(r["edge"]))
                rows.append((r["cls"], -fr, r["uorder"], r, theme, fit, fr))
        need_tq = any(v != "off" for v in variants)
        for variant in variants:
            for kind, top in (("core", L["max_core"]), ("watch", L["max_watch"])):
                pool_k = [x for x in rows if x[0] == kind]
                if variant != "off" and tq_s.get(f"apply_{kind}", True):
                    pool_k = [x for x in pool_k if trend(x[3]["ticker"], day)["pass"][variant]]
                lst = sorted(pool_k, key=lambda x: (x[1], x[2]))[:top]
                for rank, x in enumerate(lst, 1):
                    r = x[3]
                    key = (r["ticker"], day)
                    if key not in eval_cache:
                        eval_cache[key] = run_eval(r["ticker"], r["report_day"], r["entry"], r["tp"], r["sl"])
                    m = trend(r["ticker"], day) if need_tq else {}
                    picks.append({
                        "variant": variant, "data_date": str(day), "date": str(np.datetime64(r["report_day"], "D")),
                        "list": kind, "rank": rank, "ticker": r["ticker"], "name": r["name"], "sector": r["sector"],
                        "regime": regime, "edge": int(r["edge"]), "price": r["price"], "entry": r["entry"], "tp": r["tp"],
                        "sl": r["sl"], "rr": r["rr"], "theme": x[4], "fit": x[5], "final_rank": x[6],
                        "tq_annual": m.get("annual"), "tq_r2": m.get("r2"), "tq_recent": m.get("recent_share"),
                        "tq_dd": m.get("max_dd"), **{f"tq_{k}": m["pass"][k] for k in (tq.TIERS if m else ())},
                        **eval_cache[key],
                    })
        # 比べる相手: その日に足切りを通った銘柄から（多ければ sample 銘柄をくじ引き）。同じルールで答え合わせ
        pg = pool_by_day.get(ts)
        if pg is not None and len(pg):
            idx = np.arange(len(pg))
            if len(idx) > sample:
                idx = rng.choice(idx, size=sample, replace=False)
            for i in idx:
                r = pg.iloc[i]
                res = run_eval(r["ticker"], r["report_day"], r["entry"], r["tp"], r["sl"])
                pool_out.append({"data_date": str(day), "date": str(np.datetime64(r["report_day"], "D")),
                                 "kind": "cw", "ticker": r["ticker"], "regime": regime, **res})
        if n_day % 250 == 0:
            log(f"backtest: 日報 {n_day}/{len(days)} 日（{time.time() - t0:.0f}秒）")
    return {"picks": pd.DataFrame(picks), "pool": pd.DataFrame(pool_out), "days": reg.reset_index()}


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd = argv[0]
    if cmd == "download":
        download(argv[1])
        return 0
    if cmd == "run":
        from .data import load_universe

        hist, outdir = argv[1], Path(argv[2])
        first_day = argv[3] if len(argv) > 3 else "2017-04-03"
        last_day = argv[4] if len(argv) > 4 else "2025-12-25"
        outdir.mkdir(parents=True, exist_ok=True)
        variants = tuple(argv[5].split(",")) if len(argv) > 5 else None
        sample = int(argv[6]) if len(argv) > 6 else 60        # 比べる相手のくじ引きの数（0 なら作らない）
        h = drop_holidays(load(hist))
        res = replay(h, load_universe(), first_day, last_day, sample=sample, variants=variants)
        res["picks"].to_csv(outdir / "picks.csv.gz", index=False)
        res["pool"].to_csv(outdir / "pool.csv.gz", index=False)
        res["days"].to_csv(outdir / "days.csv", index=False)
        print(f"backtest: 候補 {len(res['picks'])} 件、比べる相手 {len(res['pool'])} 件 → {outdir}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
