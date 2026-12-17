"""テクニカル指標（移動平均・RSI・ATR・売買代金）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def safe_float(x, default=np.nan) -> float:
    if isinstance(x, pd.Series):
        x = x.iloc[-1]
    try:
        return float(x)
    except Exception:
        return float(default)


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    # 2025-11 版のまま: 平均は単純移動平均（チャートアプリでよく使う Wilder 式とは少し値がずれる）
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))
    return df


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
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma10"] = df["close"].rolling(10).mean()
    df["ma25"] = df["close"].rolling(25).mean()
    df["ma75"] = df["close"].rolling(75).mean()
    df = add_rsi(df, period=14)
    df = add_atr(df, period=14)

    vol = df["Volume"]
    if isinstance(vol, pd.DataFrame):
        vol = vol.iloc[:, 0]
    df["turnover"] = df["close"] * vol.astype(float)

    return df
