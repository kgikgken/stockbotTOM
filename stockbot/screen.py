"""スクリーニング: 足切り → 押し目の判定とスコア（Core/Watch） → 右肩上がりの足切り（Core/Watch）。

押し目の判定の中身は 2025-11-26 版の main.py のまま（数字は config.toml に出した）。
2026-12-22: 右肩上がりの足切り（stockbot/trend_quality.py）を足し、ShortTerm（短期パターン）をやめた。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import shintenchi

from . import trend_quality as tq
from .config import CFG
from .data import HISTORY_BATCH, fetch_histories, fetch_history, trim_to
from .indicators import safe_float
from .market import calc_final_rank, calc_market_fit, calc_theme_score

TOPIX_ETF = "1306.T"

F = CFG["filters"]
MIN_AVG_TURNOVER = F["min_avg_turnover"]
MAX_ATR_RATIO = F["max_atr_ratio"]
MAX_ATR_MULTIPLE = F["max_atr_multiple"]
EARNINGS_WINDOW_DAYS = F["earnings_window_days"]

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
    """決算発表日の前後 N 日（暦日。config の earnings_window_days）を除外。予定が無い銘柄は通す。"""
    if earnings.empty:
        return True

    sub = earnings[earnings["ticker"] == ticker]
    if sub.empty:
        return True

    last_date = df.index[-1].date()
    for earnings_date in sub["earnings_date"]:
        if pd.isna(earnings_date):
            continue
        diff = (earnings_date - last_date).days
        if -EARNINGS_WINDOW_DAYS <= diff <= EARNINGS_WINDOW_DAYS:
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
# 右肩上がりの足切り（Core/Watch）
# ==========================================

def apply_trend_quality(core_rows: list[dict], watch_rows: list[dict], cutoff=None,
                        log=print) -> tuple[list[dict], list[dict], dict]:
    """絞る前の Core/Watch 候補に右肩上がりの指標を付け、mode = "filter" なら通らない候補を外す。

    日足は候補の銘柄だけ period（既定2年）分を取る（取り方は新天地流と同じ shintenchi.fetch_daily）。
    候補の日足が min_coverage（8割）未満しか取れなかった日は、外さずに休む（info["skipped"]）。
    戻り値: (Core, Watch, 記録用のまとめ)
    """
    s = tq.settings()
    mode, tier = s["mode"], s["tier"]
    info = {"mode": mode, "tier": tier}
    if mode == "off":
        return core_rows, watch_rows, info
    targets = (core_rows if s["apply_core"] else []) + (watch_rows if s["apply_watch"] else [])
    tickers = list(dict.fromkeys(r["ticker"] for r in targets))
    info.update(candidates=len(targets), core_before=len(core_rows), watch_before=len(watch_rows))
    frames = {}
    if tickers:
        want = tickers + ([TOPIX_ETF] if s["drawdown_basis"] == "topix" else [])
        try:
            # min_rows=1: 上場して日が浅い銘柄は「取れなかった」に数えず、「240本ない」で外す
            frames = shintenchi.fetch_daily(want, period=s["period"], min_rows=1)
        except Exception as e:
            log(f"trend_quality: 日足の取得に失敗: {e!r}"[:200])
            frames = {}
        frames = {t: trim_to(df, cutoff) for t, df in frames.items()}
    bench = None
    if s["drawdown_basis"] == "topix" and frames.get(TOPIX_ETF) is not None:
        bench = frames[TOPIX_ETF]["Close"]
    fetched = sum(1 for t in tickers if frames.get(t) is not None and len(frames[t]))
    coverage = fetched / len(tickers) if tickers else 1.0
    skipped = bool(tickers) and coverage < s["min_coverage"]
    for r in targets:
        df = frames.get(r["ticker"])
        r["tq"] = tq.evaluate(df["Close"] if df is not None and len(df) else None, bench, s)
        if mode == "mark":
            r["tq_line"] = tq.line(r["tq"], tier)
    removed = []
    if mode == "filter" and not skipped:
        kept = {}
        for key, rows, apply in (("core", core_rows, s["apply_core"]), ("watch", watch_rows, s["apply_watch"])):
            kept[key] = []
            for r in rows:
                if apply and not r["tq"]["pass"][tier]:
                    removed.append({"ticker": r["ticker"], "name": r["name"], "class": key, "why": r["tq"]["why"]})
                else:
                    kept[key].append(r)
        core_rows, watch_rows = kept["core"], kept["watch"]
    passed = sum(1 for r in targets if r["tq"]["pass"][tier])
    info.update(fetched=fetched, coverage=round(coverage, 3), skipped=skipped, passed=passed, removed=removed,
                removed_core=sum(1 for x in removed if x["class"] == "core"),
                removed_watch=sum(1 for x in removed if x["class"] == "watch"))
    log(f"trend_quality: {mode}・{tier} 候補 {len(targets)}（Core {len(core_rows) + info['removed_core']}・"
        f"Watch {len(watch_rows) + info['removed_watch']}）/ 日足 {fetched} / {tq.TIER_NAMES[tier]}を通過 {passed} / "
        f"外した {len(removed)}（Core {info['removed_core']}・Watch {info['removed_watch']}）"
        f"{' / 日足が足りないので今日は休み' if skipped else ''}")
    return core_rows, watch_rows, info


# ==========================================
# スクリーニング
# ==========================================

def classify_core_watch(entry_edge: int) -> str | None:
    if entry_edge >= L["core_min_edge"]:
        return "core"
    if entry_edge >= L["watch_min_edge"]:
        return "watch"
    return None


def screen_all(market: dict, refs: Refs, cutoff=None) -> tuple[list[dict], list[dict], dict]:
    """戻り値: (Core, Watch, extras)。extras は新天地流・フィボナッチ・記録に渡すもの。"""
    core_rows: list[dict] = []
    watch_rows: list[dict] = []
    # 新天地流に渡す日足（流動性だけ満たした銘柄。値動きの荒さでは落とさない＝放れを拾うため）
    liquid: dict = {}
    # 足切り（流動性・値動き・決算・信用）を全部通った銘柄（フィボナッチの枠に使う）
    hard_ok: list[str] = []
    # 新天地流の地合い（騰落レシオ・新高値新安値など）は、取れた全銘柄から数える
    breadth = shintenchi.BreadthCollector()
    # 取れた銘柄の数（取得不足の検知用）と、答え合わせ用の日足
    n_universe = 0
    n_fetched = 0
    frames: dict = {}

    # 日足はまとめて先に取る（config の history.batch が 0 なら、2025-11 版のとおり1銘柄ずつ取る）
    histories = None
    if HISTORY_BATCH:
        histories = fetch_histories(refs.universe["ticker"].astype(str).tolist(), cutoff)

    for _, row in refs.universe.iterrows():
        ticker = row["ticker"]
        name = row["name"]
        sector = row["sector"]
        n_universe += 1

        df = histories.get(ticker) if histories is not None else fetch_history(ticker, cutoff)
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
        hard_ok.append(ticker)

        volume_state = analyze_volume_state(df)
        candle = analyze_candle(df)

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

                final_rank = calc_final_rank(rr_adj_edge, theme_score, market_fit, market)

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
                    "reasons": " / ".join(reasons_edge),
                }

                if class_type == "core":
                    core_rows.append(rec)
                else:
                    watch_rows.append(rec)

    # 右肩上がりの足切り（上位に絞る前。外した枠には次の順位が繰り上がる）
    core_rows, watch_rows, tq_info = apply_trend_quality(core_rows, watch_rows, cutoff)

    core_rows = sorted(core_rows, key=lambda x: x["final_rank"], reverse=True)[:L["max_core"]]
    watch_rows = sorted(watch_rows, key=lambda x: x["final_rank"], reverse=True)[:L["max_watch"]]

    extras = {
        "liquid": liquid,
        "hard_ok": hard_ok,
        "breadth": breadth,
        "frames": frames,
        "n_universe": n_universe,
        "n_fetched": n_fetched,
        "trend_quality": tq_info,
    }
    return core_rows, watch_rows, extras
