"""地合い（スコア・レバ目安）と強いセクター（TOPIX-17 ETF）、セクターの地合い適合。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from .config import CFG
from .data import fetch_last_and_change
from .indicators import safe_float

M = CFG["market"]
RISK_OFF_THRESHOLD = M["risk_off_threshold"]
RISK_ON_THRESHOLD = M["risk_on_threshold"]

TOPIX17_ETFS: dict[str, str] = dict(CFG["topix17"])
DEFENSIVE_SECTORS: list[str] = list(CFG["sectors"]["defensive"])
RISK_SECTORS: list[str] = list(CFG["sectors"]["risk"])


# ==========================================
# 地合い
# ==========================================

def calc_market_summary() -> dict:
    score = 50

    us_moves = []
    for t in M["us_tickers"]:
        _, chg = fetch_last_and_change(t)
        us_moves.append(chg)

    _, vix_last = fetch_last_and_change(M["vix_ticker"])
    _, tnx_last = fetch_last_and_change(M["tnx_ticker"])

    us_valid = [x for x in us_moves if np.isfinite(x)]
    if us_valid:
        us_avg = sum(us_valid) / len(us_valid)
        score += max(-15, min(15, us_avg * 5))

    if np.isfinite(vix_last):
        if vix_last < M["vix_low"]:
            score += 10
        elif vix_last > M["vix_high"]:
            score -= 20

    if np.isfinite(tnx_last):
        y10 = tnx_last / 10.0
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

def fetch_topix17_moves() -> tuple[list[dict], str]:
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


# ==========================================
# テーマ・地合い適合
# ==========================================

def calc_theme_score(sector: str, market: dict) -> int:
    base = 50
    regime = market["regime"]

    if sector in RISK_SECTORS:
        if regime == "risk_on":
            base += 20
        elif regime == "risk_off":
            base -= 10
    if sector in DEFENSIVE_SECTORS:
        if regime == "risk_off":
            base += 15
        elif regime == "risk_on":
            base -= 5

    base = int(max(0, min(100, base)))
    return base


def calc_market_fit(sector: str, market: dict) -> int:
    regime = market["regime"]
    if regime == "risk_on":
        if sector in RISK_SECTORS:
            return 80
        if sector in DEFENSIVE_SECTORS:
            return 60
        return 65
    elif regime == "risk_off":
        if sector in DEFENSIVE_SECTORS:
            return 80
        if sector in RISK_SECTORS:
            return 45
        return 55
    else:
        return 60


def calc_final_rank(
    entry_edge: int,
    theme_score: int,
    market_fit: int,
    news_score: int,
    market: dict,
) -> float:
    """
    entry_edge / テーマ / 地合い適合 / ニュース を統合した最終スコア。
    ニュースは最大±10点ぶん程度の影響に抑える。
    """
    regime = market["regime"]
    if regime == "risk_on":
        w_e, w_t, w_m, w_n = 0.60, 0.20, 0.15, 0.05
    elif regime == "risk_off":
        w_e, w_t, w_m, w_n = 0.50, 0.25, 0.20, 0.05
    else:
        w_e, w_t, w_m, w_n = 0.55, 0.25, 0.15, 0.05

    # ニューススコアは -10〜+10 にクリップ
    ns = max(-10, min(10, news_score))
    final = entry_edge * w_e + theme_score * w_t + market_fit * w_m + ns * (w_n * 10)
    return float(final)
