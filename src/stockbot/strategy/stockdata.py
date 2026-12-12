"""Stock data for stage 3 and sector data for stage 1 (docs/STRATEGY.md §5).

All numbers use bars up to the previous business day's close (``as_of``). The
formulas are the ones in stage 3's 「言葉の決まり」 so that the check in §6 and
the AI read the same definitions:

- moving average: simple mean of closes
- RSI(14): sum of gains / (sum of gains + sum of losses) over the last 14 changes x 100
- ATR(14): mean of the true range over the last 14 bars
- relative strength (20 days): stock 20-day return - index 20-day return (%pt)

Tick size: the TSE table for "other" stocks is used for every stock. TOPIX500
stocks have finer ticks, but every price on the coarse grid is also valid for
them, and ``listed_latest.csv`` carries no size class (§5.1, Q-S2).
"""
from __future__ import annotations

import json
import math
from datetime import date
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Callable, Iterable, Optional

import pandas as pd

TICK_TABLE_OTHER: tuple[tuple[float, float], ...] = (
    (3_000, 1), (5_000, 5), (30_000, 10), (50_000, 50), (300_000, 100),
    (500_000, 500), (3_000_000, 1_000), (5_000_000, 5_000), (30_000_000, 10_000),
    (50_000_000, 50_000), (math.inf, 100_000),
)
IDX_KEY = "__IDX__"  # same as stockbot.data.store.IDX_TICKER


def tick_size(price: float) -> float:
    """TSE tick for "other" stocks at this price level (§5.1)."""
    for upper, tick in TICK_TABLE_OTHER:
        if price <= upper:
            return float(tick)
    return float(TICK_TABLE_OTHER[-1][1])


def floor_tick(x: float, tick: float) -> float:
    """Round down to the tick grid (stage 3: 呼値の単位に合わせて切り下げる).

    ``x`` is first rounded to 6 decimals so that float noise (0.8999999999999999)
    does not drop a whole tick.
    """
    q = (Decimal(str(round(x, 6))) / Decimal(str(tick))).to_integral_value(rounding=ROUND_FLOOR)
    return float(q * Decimal(str(tick)))


def floor_price(x: float) -> float:
    """Round down using the tick of the price level of ``x`` itself (§6)."""
    return floor_tick(x, tick_size(x))


def ticker_of(code: str) -> str:
    """``7203`` -> ``7203.T``."""
    return f"{code}.T"


def _window(df: pd.DataFrame, as_of: date) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame()
    x = df[df.index <= pd.Timestamp(as_of)]
    return x.dropna(subset=["Open", "High", "Low", "Close"])


def _r(v: Optional[float], nd: int = 2) -> Optional[float]:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    return round(float(v), nd)


def rsi_simple(close: pd.Series, n: int = 14) -> Optional[float]:
    """RSI(14) by stage 3's definition (simple sums, not Wilder)."""
    if len(close) < n + 1:
        return None
    d = close.diff().iloc[-n:]
    up = float(d.clip(lower=0).sum())
    down = float((-d.clip(upper=0)).sum())
    return None if up + down == 0 else up / (up + down) * 100.0


def atr_simple(df: pd.DataFrame, n: int = 14) -> Optional[float]:
    """ATR(14) by stage 3's definition (simple mean of the true range)."""
    if len(df) < n + 1:
        return None
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(),
                    (prev - df["Low"]).abs()], axis=1).max(axis=1)
    return float(tr.iloc[-n:].mean())


def ret_n(close: pd.Series, n: int) -> Optional[float]:
    """n-business-day return in % (close_t / close_{t-n} - 1)."""
    if len(close) < n + 1:
        return None
    base = float(close.iloc[-n - 1])
    return None if base == 0 else (float(close.iloc[-1]) / base - 1.0) * 100.0


def compute_indicators(df: pd.DataFrame, as_of: date,
                       idx: Optional[pd.DataFrame] = None) -> dict:
    """Indicators of §5.1 from daily bars (index: dates; columns Open/High/Low/Close/Volume)."""
    w = _window(df, as_of)
    if len(w) == 0:
        return {"error": "株価がない"}
    c, h, lo = w["Close"], w["High"], w["Low"]
    vol = w["Volume"] if "Volume" in w.columns else pd.Series(0.0, index=w.index)
    turnover = c * vol.fillna(0)
    last = w.index[-1]
    out: dict = {
        "as_of": last.date().isoformat(),
        "close": _r(float(c.iloc[-1])),
        "ma5": _r(float(c.iloc[-5:].mean())) if len(c) >= 5 else None,
        "ma25": _r(float(c.iloc[-25:].mean())) if len(c) >= 25 else None,
        "ma75": _r(float(c.iloc[-75:].mean())) if len(c) >= 75 else None,
        "rsi14": _r(rsi_simple(c), 1),
        "atr14": _r(atr_simple(w)),
        "high20": _r(float(h.iloc[-20:].max())) if len(w) >= 20 else None,
        "low20": _r(float(lo.iloc[-20:].min())) if len(w) >= 20 else None,
        "ytd_high": _r(float(h[w.index.year == last.year].max())),
        "turnover_prev": _r(float(turnover.iloc[-1]), 0),
        "turnover_avg20": _r(float(turnover.iloc[-20:].mean()), 0) if len(w) >= 20 else None,
        "rs20": None,
    }
    if idx is not None and len(idx) and len(c) >= 21:
        # Same start and end dates for the stock and the index (halted days shift positions)
        iw = _window(idx, last.date())
        start = w.index[-21]
        i_start = iw["Close"][iw.index <= start]
        if len(iw) and iw.index[-1] == last and len(i_start) and float(i_start.iloc[-1]) > 0:
            r_s = (float(c.iloc[-1]) / float(c.iloc[-21]) - 1.0) * 100.0
            r_i = (float(iw["Close"].iloc[-1]) / float(i_start.iloc[-1]) - 1.0) * 100.0
            out["rs20"] = _r(r_s - r_i)
    if last.date() < as_of:
        out["note"] = f"前営業日（{as_of.isoformat()}）の株価ではない。データが古い"
    return out


def load_csv(path: Path) -> pd.DataFrame:
    """CSV as strings (BOM tolerant). Missing file -> empty frame."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")


def next_earnings_date(code: str, earnings: pd.DataFrame, target: date) -> Optional[str]:
    """Earliest scheduled date on/after ``target`` from ``earnings_schedule.csv`` (§5.1)."""
    if earnings is None or len(earnings) == 0 or "code" not in earnings.columns:
        return None
    rows = earnings[earnings["code"].astype(str).str.strip() == code]
    dates = sorted(d for d in rows.get("date", pd.Series(dtype=str)).astype(str).str.strip()
                   if d >= target.isoformat())
    return dates[0] if dates else None


def build_stock_data(codes: Iterable[str], *, ohlcv: dict[str, pd.DataFrame],
                     as_of: date, target: date, listed: Optional[pd.DataFrame] = None,
                     earnings: Optional[pd.DataFrame] = None,
                     fetch_missing: Optional[Callable[[list[str]], dict[str, pd.DataFrame]]] = None,
                     fetch_ath: Optional[Callable[[str], Optional[float]]] = None) -> dict[str, dict]:
    """Rows of §5.1 keyed by code. Missing tickers are fetched with ``fetch_missing``."""
    codes = [c for c in dict.fromkeys(str(x).strip() for x in codes) if c]
    frames = {c: ohlcv.get(ticker_of(c)) for c in codes}
    missing = [c for c, f in frames.items() if f is None or len(f) == 0]
    if missing and fetch_missing is not None:
        try:
            got = fetch_missing([ticker_of(c) for c in missing])
        except Exception as e:  # network failure must not stop the run (§1)
            print(f"[strategy] 株価の追加取得に失敗: {type(e).__name__}: {e}")
            got = {}
        for c in missing:
            frames[c] = got.get(ticker_of(c))
    idx = ohlcv.get(IDX_KEY)
    names = {}
    if listed is not None and len(listed) and "code" in listed.columns:
        names = {str(r["code"]).strip(): r for _, r in listed.iterrows()}
    out: dict[str, dict] = {}
    for c in codes:
        info = names.get(c)
        row: dict = {"code": c,
                     "name": str(info["name"]) if info is not None else None,
                     "sector33": str(info["sector33"]) if info is not None else None}
        row.update(compute_indicators(frames.get(c), as_of, idx))
        ath = None
        if fetch_ath is not None and "error" not in row:
            try:
                ath = fetch_ath(ticker_of(c))
            except Exception as e:
                print(f"[strategy] 上場来高値の取得に失敗 {c}: {type(e).__name__}: {e}")
        row["all_time_high"] = _r(ath)
        row["next_earnings_date"] = next_earnings_date(c, earnings, target)
        row["tick_size"] = tick_size(row["close"]) if row.get("close") else None
        out[c] = row
    return out


def stock_data_text(data: dict[str, dict]) -> str:
    """``{{STOCK_DATA}}``: JSON, one stock per line (§3)."""
    if not data:
        return "（なし）"
    lines = [f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}"
             for k, v in data.items()]
    return "{\n" + ",\n".join(lines) + "\n}"


def build_sector_data(universe: pd.DataFrame, ohlcv: dict[str, pd.DataFrame],
                      as_of: date) -> Optional[str]:
    """``{{SECTOR_DATA}}`` (§5.2): per 33-sector equal-weight returns of the universe.

    Only stocks whose last bar is ``as_of`` are used. Returns None when nothing usable.
    """
    if universe is None or len(universe) == 0 or "sector33" not in universe.columns:
        return None
    u = universe
    if "passes" in u.columns:
        u = u[u["passes"].astype(str).str.lower() == "true"]
    idx = _window(ohlcv.get(IDX_KEY), as_of)
    idx_r5 = ret_n(idx["Close"], 5) if len(idx) and idx.index[-1].date() == as_of else None
    rows = []
    for _, r in u.iterrows():
        w = _window(ohlcv.get(str(r["ticker"])), as_of)
        if len(w) < 6 or w.index[-1].date() != as_of:
            continue
        rows.append((str(r["sector33"]), ret_n(w["Close"], 1), ret_n(w["Close"], 5)))
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["sector", "r1", "r5"]).dropna()
    g = df.groupby("sector").agg(r1=("r1", "mean"), r5=("r5", "mean"), n=("r1", "size"))
    g = g.sort_values("r1", ascending=False)
    head = (f"（{as_of.isoformat()} の引けまで。ユニバース {len(df)} 銘柄の業種ごとの単純平均。"
            + (f"TOPIX の5日騰落率 {idx_r5:+.2f}%）" if idx_r5 is not None else "TOPIX は取れなかった）"))
    lines = [head]
    for sector, x in g.iterrows():
        rs = f"{x['r5'] - idx_r5:+.2f}%pt" if idx_r5 is not None else "不明"
        lines.append(f"{sector}：前日 {x['r1']:+.2f}%、5日の相対強度 {rs}（{int(x['n'])}銘柄）")
    return "\n".join(lines)


def load_store(store_dir: Path, daily_dir: Path) -> dict[str, pd.DataFrame]:
    """Read the price store (read only, §0)."""
    from stockbot.data.store import OhlcvStore, from_long

    if not store_dir.exists():
        return {}
    return from_long(OhlcvStore(store_dir, daily_dir).load())


def fetch_missing_yf(tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Daily bars of tickers missing from the store (yfinance, lazy import)."""
    from stockbot.data.yf_fetch import fetch_ohlcv

    got, _meta = fetch_ohlcv(tickers, history_days=200, deadline_sec=180, min_bars=30)
    return got


def all_time_high_yf(ticker: str, as_of: date) -> Optional[float]:
    """Highest high over the full yfinance history up to ``as_of`` (split-adjusted)."""
    import yfinance as yf  # lazy import

    h = yf.Ticker(ticker).history(period="max", auto_adjust=False)
    if h is None or len(h) == 0 or "High" not in h.columns:
        return None
    days = pd.DatetimeIndex(h.index)
    if days.tz is not None:
        days = days.tz_localize(None)
    h = h[days.normalize() <= pd.Timestamp(as_of)]
    if len(h) == 0:
        return None
    v = float(h["High"].max())
    return v if math.isfinite(v) else None
