"""ニューススコア（2025-11 版のまま）。"""
from __future__ import annotations

from datetime import datetime, timedelta

import yfinance as yf


def fetch_news_score(ticker: str) -> tuple[int, str]:
    """
    yfinanceのnewsをラフにスコアリング。
    直近3日以内のタイトル/サマリーから好材料/悪材料っぽいワードをカウント。
    """
    try:
        tk = yf.Ticker(ticker)
        news_list = getattr(tk, "news", None)
    except Exception:
        return 0, ""

    if not news_list:
        return 0, ""

    now = datetime.utcnow()
    cutoff_ts = (now - timedelta(days=3)).timestamp()

    positive_keywords = [
        "上方修正", "増益", "最高益", "過去最高", "好決算",
        "自社株買い", "自社株取得", "増配", "株式分割",
        "受注", "大型受注", "契約", "提携", "協業",
        "投資判断引き上げ", "レーティング引き上げ",
    ]
    negative_keywords = [
        "下方修正", "減益", "赤字", "通期予想下方",
        "公募増資", "第三者割当増資", "売出", "希薄化",
        "不正", "粉飾", "調査開始",
        "投資判断引き下げ", "レーティング引き下げ",
    ]

    score = 0

    for item in news_list:
        try:
            ts = item.get("providerPublishTime") or item.get("published_at")
        except Exception:
            ts = None

        if isinstance(ts, (int, float)):
            if ts < cutoff_ts:
                continue

        title = str(item.get("title", ""))
        summary = str(item.get("summary", ""))
        text = title + " " + summary

        for kw in positive_keywords:
            if kw in text:
                score += 2
        for kw in negative_keywords:
            if kw in text:
                score -= 3

    # -10〜+10 にクリップ
    score = max(-10, min(10, score))

    if score >= 4:
        flag = "好材料ニュース"
    elif score <= -4:
        flag = "悪材料ニュース"
    else:
        flag = ""

    return int(score), flag
