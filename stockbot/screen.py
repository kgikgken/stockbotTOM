"""スクリーニング: 足切り → 押し目の判定とスコア（Core/Watch） → 短期パターン（ShortTerm）。

判定の中身は 2025-11-26 版の main.py のまま（数字は config.toml に出した）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import shintenchi

from .config import CFG
from .data import fetch_history
from .indicators import safe_float
from .market import calc_final_rank, calc_market_fit, calc_theme_score
from .news import fetch_news_score

F = CFG["filters"]
MIN_AVG_TURNOVER = F["min_avg_turnover"]
MAX_ATR_RATIO = F["max_atr_ratio"]
MAX_ATR_MULTIPLE = F["max_atr_multiple"]

P = CFG["pullback"]
RSI_MIN = P["rsi_min"]
RSI_MAX = P["rsi_max"]
MA_TOL_BASE = P["ma_tol_base"]
HIGH_BETA_A = set(P["high_beta_a"])
HIGH_BETA_B = set(P["high_beta_b"])

V = CFG["volume"]
VOLUME_SOLDOUT_RATIO = V["soldout_ratio"]
VOLUME_SPIKE_STRONG = V["spike_strong"]
VOLUME_SPIKE_WEAK = V["spike_weak"]

L = CFG["lists"]


@dataclass
class Refs:
    """スクリーニングに使う参照データ。"""
    universe: pd.DataFrame
    earnings: pd.DataFrame
    credit: pd.DataFrame


# ==========================================
# ハードフィルター
# ==========================================

def passes_liquidity(df: pd.DataFrame) -> bool:
    recent = df.tail(20)
    avg_turnover = safe_float(recent["turnover"].mean())
    if not np.isfinite(avg_turnover):
        return False
    return avg_turnover >= MIN_AVG_TURNOVER


def passes_volatility(df: pd.DataFrame) -> bool:
    recent = df.tail(60).copy()
    if recent["atr"].isna().all():
        return False

    last = recent.iloc[-1]
    atr = safe_float(last["atr"])
    close = safe_float(last["close"])
    if not np.isfinite(atr) or not np.isfinite(close) or close <= 0:
        return False

    atr_ratio = atr / close
    if atr_ratio > MAX_ATR_RATIO:
        return False

    atr60 = safe_float(recent["atr"].mean())
    if np.isfinite(atr60) and atr > atr60 * MAX_ATR_MULTIPLE:
        return False

    return True


def passes_trend(df: pd.DataFrame) -> bool:
    if len(df) < 3:
        return False
    last = df.iloc[-1]
    prev = df.iloc[-2]
    ma10 = safe_float(last["ma10"])
    ma25 = safe_float(last["ma25"])
    ma75 = safe_float(last["ma75"])
    close = safe_float(last["close"])
    ma25_prev = safe_float(prev["ma25"])

    if not all(np.isfinite(v) for v in [ma10, ma25, ma75, close, ma25_prev]):
        return False

    if not (ma10 >= ma25 >= ma75):
        return False
    if close < ma75:
        return False

    slope = (ma25 - ma25_prev) / ma25_prev
    if slope <= 0:
        return False

    return True


def passes_event_risk(ticker: str, df: pd.DataFrame, earnings: pd.DataFrame) -> bool:
    """決算日 ±3営業日を除外。CSVにない銘柄はスルー。"""
    if earnings.empty:
        return True

    sub = earnings[earnings["ticker"] == ticker]
    if sub.empty:
        return True

    earnings_date = sub["earnings_date"].iloc[0]
    if pd.isna(earnings_date):
        return True

    last_date = df.index[-1].date()
    diff = (earnings_date - last_date).days
    if -3 <= diff <= 3:
        return False

    return True


def passes_credit_risk(ticker: str, df: pd.DataFrame, credit: pd.DataFrame) -> bool:
    """
    信用倍率・信用買残の重さから危険銘柄を除外
      - 信用倍率 <= 5
      - 信用買残 / 直近1週間出来高 <= 20
    """
    if credit.empty:
        return True

    sub = credit[credit["ticker"] == ticker]
    if sub.empty:
        return True

    row = sub.iloc[0]
    margin_ratio = safe_float(row.get("margin_ratio", np.nan))
    margin_buy = safe_float(row.get("margin_buy", np.nan))

    if np.isfinite(margin_ratio) and margin_ratio > 5.0:
        return False

    vol_week = safe_float(df["Volume"].tail(5).sum())
    if np.isfinite(margin_buy) and np.isfinite(vol_week) and vol_week > 0:
        buy_vs_vol = margin_buy / vol_week
        if buy_vs_vol > 20.0:
            return False

    return True


# ==========================================
# 出来高サイクル & スパイク
# ==========================================

def analyze_volume_state(df: pd.DataFrame) -> dict:
    vol = df["Volume"].astype(float)
    if len(vol) < 30:
        return {"ok": False, "soldout": False, "weak_spike": False, "strong_spike": False}

    v30 = safe_float(vol.tail(30).mean())
    v20 = safe_float(vol.tail(20).mean())
    v10 = safe_float(vol.tail(10).mean())
    v5 = safe_float(vol.tail(5).mean())
    last2 = safe_float(vol.tail(2).mean())
    last = safe_float(vol.iloc[-1])

    soldout = np.isfinite(v30) and last < v30 * VOLUME_SOLDOUT_RATIO
    weak_spike = np.isfinite(v30) and v5 > v30 * VOLUME_SPIKE_WEAK
    strong_spike = np.isfinite(v30) and last > v30 * VOLUME_SPIKE_STRONG

    cond_cycle = v20 > v10 > v5 and last2 > v5

    ok = bool(cond_cycle and not strong_spike)

    return {
        "ok": ok,
        "soldout": bool(soldout),
        "weak_spike": bool(weak_spike),
        "strong_spike": bool(strong_spike),
    }


# ==========================================
# 押し目判定 & ローソク足
# ==========================================

def get_ma_tolerance_for_ticker(ticker: str) -> float:
    if ticker in HIGH_BETA_A:
        return MA_TOL_BASE + 0.003  # 約1.3%
    if ticker in HIGH_BETA_B:
        return MA_TOL_BASE + 0.001  # 約1.1%
    return MA_TOL_BASE


def is_deep_pullback(df: pd.DataFrame, ticker: str) -> bool:
    last = df.iloc[-1]
    close = safe_float(last["close"])
    ma25 = safe_float(last["ma25"])
    rsi = safe_float(last["rsi"])

    if not all(np.isfinite(v) for v in [close, ma25, rsi]):
        return False

    tol = get_ma_tolerance_for_ticker(ticker)
    dist = abs(close - ma25) / ma25 if ma25 != 0 else np.inf
    if dist > tol:
        return False

    if not (RSI_MIN <= rsi <= RSI_MAX):
        return False

    return True


def analyze_candle(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    o = safe_float(last["Open"])
    h = safe_float(last["High"])
    l = safe_float(last["Low"])
    c = safe_float(last["Close"])

    body = abs(c - o)
    range_ = h - l
    lower_shadow = c - l if c > o else o - l

    long_lower = False
    if np.isfinite(range_) and range_ > 0 and np.isfinite(lower_shadow) and np.isfinite(body):
        if (lower_shadow / range_ > 0.35) and (lower_shadow > body):
            long_lower = True

    return {"long_lower": long_lower}


# ==========================================
# エントリースコア（中期用）
# ==========================================

def calc_trend_strength(df: pd.DataFrame) -> int:
    if len(df) < 2:
        return 0

    last = df.iloc[-1]
    prev = df.iloc[-2]

    ma25 = safe_float(last["ma25"])
    ma25_prev = safe_float(prev["ma25"])
    ma75 = safe_float(last["ma75"])

    if not all(np.isfinite(v) for v in [ma25, ma25_prev, ma75]):
        return 0

    slope = (ma25 - ma25_prev) / ma25_prev
    spread = (ma25 - ma75) / ma75

    score = 0
    if slope > 0:
        score += min(10, slope * 2000)
    if spread > 0:
        score += min(10, spread * 50)

    score = int(max(0, min(20, score)))
    return score


def calc_entry_edge(df: pd.DataFrame, volume_state: dict, candle: dict, ticker: str) -> tuple[int, list[str]]:
    last = df.iloc[-1]
    close = safe_float(last["close"])
    ma25 = safe_float(last["ma25"])
    rsi = safe_float(last["rsi"])

    score = 0
    reasons: list[str] = []

    if passes_trend(df):
        score += 20
        reasons.append("上昇トレンド継続")

    trend_strength = calc_trend_strength(df)
    if trend_strength > 0:
        score += trend_strength
        reasons.append(f"トレンド強度+{trend_strength}")

    tol = get_ma_tolerance_for_ticker(ticker)
    dist = np.inf
    if np.isfinite(close) and np.isfinite(ma25) and ma25 > 0:
        dist = abs(close - ma25) / ma25
        if dist <= tol * 0.5:
            score += 20
            reasons.append("25MAど真ん中")
        elif dist <= tol:
            score += 15
            reasons.append("25MA近辺")
        elif dist <= tol * 2:
            score += 5
            reasons.append("25MA圏内")

    if np.isfinite(rsi):
        if RSI_MIN <= rsi <= 32:
            score += 15
            reasons.append("RSI深め")
        elif 32 < rsi <= RSI_MAX:
            score += 5
            reasons.append("RSI軽めの押し目")

    if volume_state["ok"]:
        score += 20
        reasons.append("出来高 減→増の反転")
    if volume_state["soldout"]:
        score += 5
        reasons.append("売り枯れ気味")
    if volume_state["weak_spike"]:
        score -= 15
        reasons.append("出来高ややスパイク")
    if volume_state["strong_spike"]:
        score -= 20
        reasons.append("出来高強スパイク")

    if candle["long_lower"]:
        score += 10
        reasons.append("下ヒゲ反転気味")

    score = int(max(0, min(100, score)))
    return score, sorted(set(reasons))


# ==========================================
# 売買レベル（中期＋短期）
# ==========================================

def calc_take_profit(df: pd.DataFrame) -> int:
    """
    中期スイング用TP
    直近10日高値と10MAをブレンドしたシンプルかつ実戦的な目安。
    """
    last = safe_float(df["close"].iloc[-1])
    recent_high = safe_float(df["close"].tail(10).max())
    ma10 = safe_float(df["ma10"].iloc[-1])

    if not np.isfinite(recent_high) or not np.isfinite(ma10):
        return int(last) if np.isfinite(last) else 0

    tp = recent_high * 0.6 + ma10 * 0.4
    return int(tp)


def calc_stop_loss(df: pd.DataFrame) -> int:
    last = safe_float(df["close"].iloc[-1])
    ma25 = safe_float(df["ma25"].iloc[-1])
    recent_low = safe_float(df["close"].tail(5).min())

    candidates: list[float] = []
    if np.isfinite(recent_low):
        candidates.append(recent_low)
    if np.isfinite(ma25):
        candidates.append(ma25 * 0.985)
    if np.isfinite(last):
        candidates.append(last * 0.97)

    if not candidates:
        return int(last) if np.isfinite(last) else 0

    return int(min(candidates))


def calc_entry_price(df: pd.DataFrame) -> int:
    last = df.iloc[-1]
    ma5 = safe_float(last["ma5"])
    ma10 = safe_float(last["ma10"])
    ma25 = safe_float(last["ma25"])

    vals = [v for v in [ma5, ma10, ma25] if np.isfinite(v)]
    if not vals:
        return 0

    entry = ma5 * 0.2 + ma10 * 0.2 + ma25 * 0.6
    return int(entry)


def calc_shortterm_tp(df: pd.DataFrame) -> int:
    """
    短期TP（1〜3日リバウンド想定）
    TP_short = 直近5日高値×0.5 + 10MA×0.5
    """
    last = df.iloc[-1]
    ma10 = safe_float(last.get("ma10", np.nan))
    recent_high = safe_float(df["close"].tail(5).max())

    if not np.isfinite(recent_high) or not np.isfinite(ma10):
        return 0

    tp_short = recent_high * 0.5 + ma10 * 0.5
    return int(tp_short)


def calc_risk_reward(entry: int, tp: int, sl: int) -> float:
    """
    単純なRR比（利幅 / 損幅）。0以下の場合は0扱い。
    """
    try:
        entry_f = float(entry)
        tp_f = float(tp)
        sl_f = float(sl)
    except Exception:
        return 0.0

    risk = max(0.0, entry_f - sl_f)
    reward = max(0.0, tp_f - entry_f)
    if risk <= 0 or reward <= 0:
        return 0.0
    return float(reward / risk)


# ==========================================
# 短期パターン検出（ShortTerm）
# ==========================================

def detect_shortterm_patterns(df: pd.DataFrame) -> list[str]:
    patterns: list[str] = []
    if len(df) < 3:
        return patterns

    last = df.iloc[-1]
    prev = df.iloc[-2]

    o = safe_float(last["Open"])
    h = safe_float(last["High"])
    l = safe_float(last["Low"])
    c = safe_float(last["Close"])
    prev_close = safe_float(prev["Close"])
    vol = df["Volume"].astype(float)
    v_last = safe_float(vol.iloc[-1])
    v_prev = safe_float(vol.iloc[-2])
    v20 = safe_float(vol.tail(20).mean())

    ma5 = safe_float(last.get("ma5", np.nan))
    ma10 = safe_float(last.get("ma10", np.nan))
    ma75 = safe_float(last.get("ma75", np.nan))
    rsi = safe_float(last.get("rsi", np.nan))

    # パターン① 下ヒゲ反発
    if all(np.isfinite(v) for v in [o, h, l, c, prev_close, v_last, v_prev, ma75]):
        change = (c - prev_close) / prev_close
        body = c - o
        range_ = h - l
        lower_shadow = (o if c >= o else c) - l
        if (
            change <= -0.03 and          # 実体で-3％以上
            range_ > 0 and
            lower_shadow / range_ >= 0.4 and
            v_last >= v_prev * 2.0 and   # 出来高2倍以上
            c >= ma75                    # 崩壊は除外
        ):
            patterns.append("下ヒゲ反発")

    # パターン② RSIオーバーシュート＋MA5/10
    if all(np.isfinite(v) for v in [ma5, ma10, ma75, c, rsi, v20]):
        # 短期はやや広めに拾う（勝ちやすさと件数のバランス）
        if rsi <= 34:
            dist5 = abs(c - ma5) / ma5 if ma5 != 0 else np.inf
            dist10 = abs(c - ma10) / ma10 if ma10 != 0 else np.inf
            vol_ratio = v_last / v20 if v20 > 0 else 1.0

            if (
                passes_trend(df) and
                (dist5 <= 0.025 or dist10 <= 0.025) and  # MA5/10近辺（±2.5%）
                0.85 <= vol_ratio <= 1.20                # 出来高は平常〜やや増
            ):
                patterns.append("RSIオーバーシュート")

    return sorted(set(patterns))


# ==========================================
# スクリーニング（中期＋短期）
# ==========================================

def classify_core_watch(entry_edge: int) -> str | None:
    if entry_edge >= L["core_min_edge"]:
        return "core"
    if entry_edge >= L["watch_min_edge"]:
        return "watch"
    return None


def screen_all(market: dict, refs: Refs) -> tuple[list[dict], list[dict], list[dict], dict]:
    core_rows: list[dict] = []
    watch_rows: list[dict] = []
    short_rows: list[dict] = []
    # 新天地流に渡す日足（流動性だけ満たした銘柄。値動きの荒さでは落とさない＝放れを拾うため）
    liquid: dict = {}
    # 新天地流の地合い（騰落レシオ・新高値新安値など）は、取れた全銘柄から数える
    breadth = shintenchi.BreadthCollector()
    # 取れた銘柄の数（取得不足の検知用）と、答え合わせ用の日足
    n_universe = 0
    n_fetched = 0
    frames: dict = {}

    for _, row in refs.universe.iterrows():
        ticker = row["ticker"]
        name = row["name"]
        sector = row["sector"]
        n_universe += 1

        df = fetch_history(ticker)
        if df is None:
            continue
        n_fetched += 1
        frames[ticker] = df
        breadth.add(ticker, df)

        # 共通のハードフィルタ（短期も中期も最低限は通す）
        if not passes_liquidity(df):
            continue
        liquid[ticker] = (name, sector, df)
        if not passes_volatility(df):
            continue
        if not passes_event_risk(ticker, df, refs.earnings):
            continue
        if not passes_credit_risk(ticker, df, refs.credit):
            continue

        volume_state = analyze_volume_state(df)
        candle = analyze_candle(df)
        news_score, news_flag = fetch_news_score(ticker)

        # ---------- 中期（Core / Watch） ----------
        if passes_trend(df) and is_deep_pullback(df, ticker):
            entry_edge, reasons_edge = calc_entry_edge(df, volume_state, candle, ticker)

            class_type = classify_core_watch(entry_edge)
            if class_type is not None:
                theme_score = calc_theme_score(sector, market)
                market_fit = calc_market_fit(sector, market)

                last = df.iloc[-1]
                price = safe_float(last["close"])
                ma5 = safe_float(last["ma5"])
                ma10 = safe_float(last["ma10"])
                ma25 = safe_float(last["ma25"])

                lower_candidates = [v for v in [ma5, ma10, ma25] if np.isfinite(v)]
                if lower_candidates:
                    buy_low = int(min(lower_candidates))
                    buy_high = int(max(lower_candidates))
                else:
                    buy_low = buy_high = int(price)

                tp = calc_take_profit(df)
                sl = calc_stop_loss(df)
                entry_price = calc_entry_price(df)
                rr = calc_risk_reward(entry_price, tp, sl)

                # RRが悪すぎるものは軽く減点
                rr_adj_edge = entry_edge
                if rr < 0.8:
                    rr_adj_edge = max(0, entry_edge - 10)
                elif rr >= 1.5:
                    rr_adj_edge = min(100, entry_edge + 5)

                final_rank = calc_final_rank(rr_adj_edge, theme_score, market_fit, news_score, market)

                rec = {
                    "ticker": ticker,
                    "name": name,
                    "sector": sector,
                    "class": class_type,
                    "entry_edge": rr_adj_edge,
                    "theme_score": theme_score,
                    "market_fit": market_fit,
                    "final_rank": final_rank,
                    "price": int(price) if np.isfinite(price) else 0,
                    "buy_low": buy_low,
                    "buy_high": buy_high,
                    "tp": tp,
                    "sl": sl,
                    "entry_price": entry_price,
                    "rr": rr,
                    "news_score": news_score,
                    "news_flag": news_flag,
                    "reasons": " / ".join(reasons_edge),
                }

                if class_type == "core":
                    core_rows.append(rec)
                else:
                    watch_rows.append(rec)

        # ---------- 短期（ShortTerm） ----------
        patterns = detect_shortterm_patterns(df)
        st_patterns = list(patterns)

        # ニュース＋出来高スパイクの特例パターン（地合いがリスクオン寄りのときだけ）
        if (
            not st_patterns and
            news_score >= 4 and
            (volume_state["weak_spike"] or volume_state["strong_spike"]) and
            market["regime"] == "risk_on"
        ):
            st_patterns.append("ニュース＋出来高")

        if st_patterns:
            last = df.iloc[-1]
            price = safe_float(last["close"])
            ma5 = safe_float(last.get("ma5", np.nan))
            ma10 = safe_float(last.get("ma10", np.nan))
            atr = safe_float(last.get("atr", np.nan))

            # シンプルなスコア付け
            score = 0
            if "下ヒゲ反発" in st_patterns:
                score += 60
            if "RSIオーバーシュート" in st_patterns:
                score += 40
            if "ニュース＋出来高" in st_patterns:
                score += 30
            if passes_trend(df):
                score += 10
            if news_score >= 4:
                score += 10
            if news_score <= -4:
                score -= 20

            # 1〜3日イメージの値幅（MA5/MA10付近＋ATRの1/3）
            if np.isfinite(price) and np.isfinite(ma5) and np.isfinite(ma10) and np.isfinite(atr):
                base_low = min(ma5, ma10)
                base_high = max(ma5, ma10)
                range_low = int(base_low)
                range_high = int(base_high + atr / 3.0)
            elif np.isfinite(price):
                range_low = int(price * 1.01)
                range_high = int(price * 1.03)
            else:
                range_low = range_high = 0

            tp_short = calc_shortterm_tp(df)

            short_rows.append(
                {
                    "ticker": ticker,
                    "name": name,
                    "sector": sector,
                    "price": int(price) if np.isfinite(price) else 0,
                    "patterns": " / ".join(sorted(set(st_patterns))),
                    "score": score,
                    "range_low": range_low,
                    "range_high": range_high,
                    "tp_short": tp_short,
                    "news_score": news_score,
                    "news_flag": news_flag,
                }
            )

    core_rows = sorted(core_rows, key=lambda x: x["final_rank"], reverse=True)[:L["max_core"]]
    watch_rows = sorted(watch_rows, key=lambda x: x["final_rank"], reverse=True)[:L["max_watch"]]
    short_rows = sorted(short_rows, key=lambda x: x["score"], reverse=True)[:L["max_short"]]

    extras = {
        "liquid": liquid,
        "breadth": breadth,
        "frames": frames,
        "n_universe": n_universe,
        "n_fetched": n_fetched,
    }
    return core_rows, watch_rows, short_rows, extras
