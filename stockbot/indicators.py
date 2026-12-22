"""テクニカル指標（移動平均・RSI・ATR・売買代金・大商いの急落）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG

RSI_PERIOD = 14
RSI_BARS = 75                 # RSI の計算に使う本数（75日線が出る銘柄なら必ずそろう）
PLUNGE = CFG["plunge"]


def safe_float(x, default=np.nan) -> float:
    if isinstance(x, pd.Series):
        x = x.iloc[-1]
    try:
        return float(x)
    except Exception:
        return float(default)


def column(df: pd.DataFrame, name: str) -> pd.Series:
    """列を1本の Series で取り出す（yfinance の2段の列名では、名前で引くと表が返るため）。"""
    s = df[name]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s.astype(float)


def _wilder_weights(period: int, bars: int) -> np.ndarray:
    """直近 bars − 1 個の値幅にかける重み（古い → 新しい）。最初の period 個は単純平均、その後は 1/period ずつ混ぜる。"""
    m, a = bars - 1, 1.0 / period
    k = m - period
    w = np.empty(m)
    w[:period] = a * (1 - a) ** k
    w[period:] = a * (1 - a) ** np.arange(k - 1, -1, -1)
    return w


def wilder_rsi(close, period: int = RSI_PERIOD, bars: int = RSI_BARS) -> np.ndarray:
    """RSI（Wilder 式。TradingView などと同じ平滑化）。毎日の値の配列で、bars 本に足りない日は NaN。

    どの日も、その日までの直近 bars 本だけで計算する（取った日足の長さが違っても同じ値になる。もっと長い日足で
    計算した値との差は、ふつう 0.5 もない）。
    """
    c = np.asarray(close, dtype=float)
    out = np.full(len(c), np.nan)
    if len(c) < bars:
        return out
    d = np.diff(c)
    w = _wilder_weights(period, bars)[::-1]
    up = np.convolve(np.maximum(d, 0), w, mode="valid")
    down = np.convolve(np.maximum(-d, 0), w, mode="valid")
    total = up + down
    with np.errstate(divide="ignore", invalid="ignore"):
        out[bars - 1:] = np.where(total > 1e-12, 100 * up / total, np.nan)
    return out


def plunge_days(close, volume, s: dict | None = None) -> np.ndarray:
    """大商いの急落の日: 終値が前の日から drop 以上下げ、出来高が直前 volume_days 日の平均の volume_multiple 倍以上。"""
    s = s or PLUNGE
    c = np.asarray(close, dtype=float)
    v = np.asarray(volume, dtype=float)
    out = np.zeros(len(c), dtype=bool)
    n = int(s["volume_days"])
    if len(c) <= n:
        return out
    avg = pd.Series(v).rolling(n).mean().shift(1).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.r_[np.nan, c[1:] / c[:-1] - 1]
        out = (ret <= -float(s["drop"])) & (avg > 0) & (v >= float(s["volume_multiple"]) * avg)
    return out


def after_plunge(close, volume, s: dict | None = None) -> np.ndarray:
    """その日を含む直近 within_days 本に、大商いの急落の日があるか（毎日の配列）。"""
    s = s or PLUNGE
    p = plunge_days(close, volume, s).astype(int)
    n = int(s["within_days"])
    total = np.r_[0, np.cumsum(p)]
    i = np.arange(1, len(p) + 1)
    return total[i] - total[np.maximum(i - n, 0)] > 0


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    df["tr"] = tr
    df["atr"] = tr.rolling(period).mean()
    return df


def enrich_technicals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["close"] = df["Close"].astype(float)
    df["ma10"] = df["close"].rolling(10).mean()
    df["ma25"] = df["close"].rolling(25).mean()
    df["ma75"] = df["close"].rolling(75).mean()
    df["rsi"] = wilder_rsi(column(df, "close"))
    df = add_atr(df, period=14)

    vol = df["Volume"]
    if isinstance(vol, pd.DataFrame):
        vol = vol.iloc[:, 0]
    df["turnover"] = df["close"] * vol.astype(float)

    return df
