"""地合い（スコア・レバ目安）と強いセクター（TOPIX-17 ETF）。"""
from __future__ import annotations

import numpy as np
import yfinance as yf

from .config import CFG
from .data import fetch_last_and_change, trim_to
from .indicators import safe_float

M = CFG["market"]
RISK_OFF_THRESHOLD = M["risk_off_threshold"]
RISK_ON_THRESHOLD = M["risk_on_threshold"]

TOPIX17_ETFS: dict[str, str] = dict(CFG["topix17"])


# ==========================================
# 地合い
# ==========================================

def ten_year_yield(tnx: float) -> float:
    """^TNX の値を米10年金利（%）にする。Yahoo は 4.2 のような % 表示。昔の10倍表示（42）にも対応。"""
    if not np.isfinite(tnx):
        return np.nan
    return tnx / 10.0 if tnx > 20 else tnx


def calc_market_summary() -> dict:
    """地合いスコア: 50 点から、米国株（4指数）の前日比・VIX の水準・米10年金利の水準で足し引きする。

    2026-12-17 修正: それまでは VIX と金利の「前日比（%）」を水準として比べていたため、
    ほぼ毎日 +15 点され、「やや強め・攻め寄り」ばかりになっていた。
    """
    score = 50

    us_moves = []
    for t in M["us_tickers"]:
        _, chg = fetch_last_and_change(t)
        us_moves.append(chg)

    vix_last, _ = fetch_last_and_change(M["vix_ticker"])
    tnx_last, _ = fetch_last_and_change(M["tnx_ticker"])
    y10 = ten_year_yield(tnx_last)

    us_valid = [x for x in us_moves if np.isfinite(x)]
    us_avg = np.nan
    if us_valid:
        us_avg = sum(us_valid) / len(us_valid)
        score += max(-15, min(15, us_avg * 5))

    if np.isfinite(vix_last):
        if vix_last < M["vix_low"]:
            score += 10
        elif vix_last > M["vix_high"]:
            score -= 20

    if np.isfinite(y10):
        if y10 < M["y10_low"]:
            score += 5
        elif y10 > M["y10_high"]:
            score -= 5

    score = int(max(0, min(100, score)))

    if score >= RISK_ON_THRESHOLD:
        label = "やや強め"
        regime = "risk_on"
    elif score <= RISK_OFF_THRESHOLD:
        label = "弱め"
        regime = "risk_off"
    else:
        label = "中立"
        regime = "neutral"

    return {
        "score": score,
        "label": label,
        "regime": regime,
        # 記録用（文面には出さない）
        "us_moves": dict(zip(M["us_tickers"], [round(float(x), 3) if np.isfinite(x) else None for x in us_moves])),
        "us_avg": round(float(us_avg), 3) if np.isfinite(us_avg) else None,
        "vix": round(float(vix_last), 2) if np.isfinite(vix_last) else None,
        "y10": round(float(y10), 3) if np.isfinite(y10) else None,
    }


def decide_risk_regime_action(market: dict) -> dict:
    regime = market["regime"]

    if regime == "risk_off":
        return {
            "regime_label": "守り優先",
            "max_leverage": 1.2,
            "max_positions": 2,
            "comment": "新規はかなり厳選。サイズ小さめを基本に。",
        }
    elif regime == "risk_on":
        return {
            "regime_label": "攻め寄り",
            "max_leverage": 2.0,
            "max_positions": 4,
            "comment": "押し目狙い自体は追い風。ただしルール外のINはしない。",
        }
    else:
        return {
            "regime_label": "中立",
            "max_leverage": 1.5,
            "max_positions": 3,
            "comment": "軽めのスイングは可。イベント前に無理なフルベットは不要。",
        }


# ==========================================
# セクター（TOPIX-17 ETF）TOP3
# ==========================================

def fetch_topix17_moves(cutoff=None) -> tuple[list[dict], str]:
    results: list[dict] = []

    for etf, name in TOPIX17_ETFS.items():
        try:
            df = yf.download(
                etf,
                period="5d",
                interval="1d",
                auto_adjust=False,
                progress=False,
            )
        except Exception:
            continue
        df = trim_to(df, cutoff)
        if df is None or df.empty or len(df) < 2:
            continue
        close = df["Close"].astype(float)
        last = safe_float(close.iloc[-1])
        prev = safe_float(close.iloc[-2])
        if not np.isfinite(last) or not np.isfinite(prev) or prev == 0:
            continue
        chg = (last / prev - 1.0) * 100.0
        results.append(
            {"ticker": etf, "name": name, "last": last, "chg": chg}
        )

    if not results:
        return [], "なし"

    positives = [r for r in results if r["chg"] > 0]
    positives.sort(key=lambda x: x["chg"], reverse=True)
    top3 = positives[:3]

    if not top3:
        return [], "なし"

    top1_name = top3[0]["name"]
    return top3, top1_name
