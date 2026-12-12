"""共通の小物（表の整え方・移動平均・山と谷・線の値など）。"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


def _f(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _ok(*vals) -> bool:
    return all(np.isfinite(_f(v)) for v in vals)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    x = df[name]
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, 0]
    return pd.to_numeric(x, errors="coerce").astype(float)


def ohlcv(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Open/High/Low/Close/Volume だけの平らな表にする（列が二段でも可）。"""
    if df is None or len(df) == 0:
        return None
    try:
        out = pd.DataFrame(
            {k: _col(df, k) for k in ("Open", "High", "Low", "Close", "Volume")},
            index=df.index,
        )
    except Exception:
        return None
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0.0)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out if len(out) else None


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def true_range(h: pd.Series, l: pd.Series, c: pd.Series) -> pd.Series:
    pc = c.shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def obv(c: pd.Series, v: pd.Series) -> pd.Series:
    return (np.sign(c.diff()).fillna(0.0) * v).cumsum()


def swing_points(h: np.ndarray, l: np.ndarray, k: int) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """前後 k 本の中で一番高い/安い足を山・谷とする。確定には後ろに k 本が要る。"""
    highs: List[Tuple[int, float]] = []
    lows: List[Tuple[int, float]] = []
    n = len(h)
    for i in range(k, n - k):
        if h[i] >= h[i - k:i].max() and h[i] > h[i + 1:i + 1 + k].max():
            highs.append((i, float(h[i])))
        if l[i] <= l[i - k:i].min() and l[i] < l[i + 1:i + 1 + k].min():
            lows.append((i, float(l[i])))
    return highs, lows


def line_at(p: Tuple[int, float], q: Tuple[int, float], x: float) -> float:
    """2点 p=(i, 値), q=(j, 値) を通る直線の x での値。"""
    (i, a), (j, b) = p, q
    if j == i:
        return float(b)
    return float(a + (b - a) * (x - i) / (j - i))


def rr(entry: float, tp: float, sl: float) -> float:
    """損益比（利幅 / 損幅）。成り立たないときは 0。"""
    risk = entry - sl
    reward = tp - entry
    if not _ok(entry, tp, sl) or risk <= 0 or reward <= 0:
        return 0.0
    return float(reward / risk)
