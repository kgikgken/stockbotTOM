"""スクリーニング: 足切り → 浅い押し目の判定（Core/Watch） → 右肩上がりの足切り（Core/Watch）。

Core・Watch の考え方は1つ: **1年きれいに上がってきた強い株が、25日線まで浅く休んだ所を買う**。
- 上昇トレンド（10日線 ≥ 25日線 ≥ 75日線、25日線が上向き）の中で、25日線から ±1% まで休み、RSI（Wilder 式）が 40 以上
  （40 を割ったら強さが切れたとみる。低いほど良い、とは数えない）
- 前の日より高い陽線が出た（下げ止まった）ものが Core で、買う目安を出す。まだのものが Watch（見張り）
- 目標は直近20日の高値、損切りは直近の安値の下。目標までの幅が損切りまでの1.5倍に届かないものは出さない
- 大商いの急落の直後は外す
- 並べ方は、上がり方のきれいさ（右肩上がりの足切りで測る R²）の高い順
足切り（売買代金・値動き・決算・信用）は 2025-11-26 版のまま。2026-12-23 に、点数（Edge）で選ぶ形からこの形に組み直した
（決めごとは docs/rebuild_plan_2026-12-23.md）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import shintenchi

from . import trend_quality as tq
from .config import CFG
from .data import HISTORY_BATCH, fetch_histories, fetch_history, trim_to
from .indicators import after_plunge, column, safe_float

TOPIX_ETF = "1306.T"

F = CFG["filters"]
MIN_AVG_TURNOVER = F["min_avg_turnover"]
MAX_ATR_RATIO = F["max_atr_ratio"]
MAX_ATR_MULTIPLE = F["max_atr_multiple"]
EARNINGS_WINDOW_DAYS = F["earnings_window_days"]

P = CFG["pullback"]
RSI_MIN = P["rsi_min"]
MA_TOL_BASE = P["ma_tol_base"]
HIGH_BETA_A = set(P["high_beta_a"])
HIGH_BETA_B = set(P["high_beta_b"])

LV = CFG["levels"]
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
# 浅い押し目・下げ止まり・売買の目安
# ==========================================

def get_ma_tolerance_for_ticker(ticker: str) -> float:
    if ticker in HIGH_BETA_A:
        return MA_TOL_BASE + 0.003  # 約1.3%
    if ticker in HIGH_BETA_B:
        return MA_TOL_BASE + 0.001  # 約1.1%
    return MA_TOL_BASE


def is_shallow_pullback(df: pd.DataFrame, ticker: str) -> bool:
    """25日線のすぐ近く（±1%）まで休み、強さが切れていない（RSI が下限以上）。"""
    last = df.iloc[-1]
    close = safe_float(last["close"])
    ma25 = safe_float(last["ma25"])
    rsi = safe_float(last["rsi"])
    if not all(np.isfinite(v) for v in [close, ma25, rsi]) or ma25 <= 0:
        return False
    if abs(close - ma25) / ma25 > get_ma_tolerance_for_ticker(ticker):
        return False
    return rsi >= RSI_MIN


def turned_up(df: pd.DataFrame) -> bool:
    """下げ止まり: 前の日より高い陽線（終値 > 前の日の終値、終値 ≥ 始値）。"""
    c, o = column(df, "Close"), column(df, "Open")
    return bool(len(c) >= 2 and c.iloc[-1] > c.iloc[-2] and c.iloc[-1] >= o.iloc[-1])


def calc_risk_reward(entry: float, tp: float, sl: float) -> float:
    """損益比（目標までの幅 ÷ 損切りまでの幅）。成り立たないときは 0。"""
    risk, reward = float(entry) - float(sl), float(tp) - float(entry)
    if not (risk > 0 and reward > 0):
        return 0.0
    return float(reward / risk)


def trade_levels(df: pd.DataFrame) -> dict:
    """売買の目安（円）。IN = 今の株価（終値）、目標 = 直近 tp_days 日の高値、
    損切り = 直近 sl_days 日の安値の少し下と、25日線の少し下の、低いほう。"""
    close = safe_float(df["close"].iloc[-1])
    ma25 = safe_float(df["ma25"].iloc[-1])
    high = safe_float(column(df, "High").tail(int(LV["tp_days"])).max())
    low = safe_float(column(df, "Low").tail(int(LV["sl_days"])).min())
    if not all(np.isfinite(v) for v in [close, ma25, high, low]):
        return {"entry": 0, "tp": 0, "sl": 0, "rr": 0.0}
    entry, tp = int(close), int(high)
    sl = int(min(low * (1 - LV["sl_low_margin"]), ma25 * (1 - LV["sl_ma_margin"])))
    return {"entry": entry, "tp": tp, "sl": sl, "rr": calc_risk_reward(entry, tp, sl)}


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

def smoothness(row: dict) -> float:
    """並べ方に使う「上がり方のきれいさ」（R²）。測れなかったものは一番後ろ。"""
    r2 = (row.get("tq") or {}).get("r2")
    return float(r2) if r2 is not None and np.isfinite(r2) else -1.0


def judge_pullback(ticker: str, df: pd.DataFrame) -> dict | None:
    """足切りを通った銘柄が Core/Watch の候補か（右肩上がりの足切りの前）。候補なら区分と売買の目安。"""
    if not passes_trend(df) or not is_shallow_pullback(df, ticker):
        return None
    if after_plunge(column(df, "Close"), column(df, "Volume"))[-1]:
        return None
    lv = trade_levels(df)
    if lv["rr"] < LV["min_rr"]:
        return None
    return {"class": "core" if turned_up(df) else "watch", **lv}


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

        # 共通のハードフィルタ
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

        # ---------- Core / Watch ----------
        got = judge_pullback(ticker, df)
        if got is None:
            continue
        last = df.iloc[-1]
        rec = {
            "ticker": ticker,
            "name": name,
            "sector": sector,
            "class": got["class"],
            "price": int(safe_float(last["close"])),
            "ma25": int(round(safe_float(last["ma25"]))),
            "rsi": round(safe_float(last["rsi"]), 1),
            "entry_price": got["entry"],
            "tp": got["tp"],
            "sl": got["sl"],
            "rr": got["rr"],
        }
        (core_rows if got["class"] == "core" else watch_rows).append(rec)

    # 右肩上がりの足切り（上位に絞る前。外した枠には次の順位が繰り上がる）
    core_rows, watch_rows, tq_info = apply_trend_quality(core_rows, watch_rows, cutoff)

    core_rows = sorted(core_rows, key=smoothness, reverse=True)[:L["max_core"]]
    watch_rows = sorted(watch_rows, key=smoothness, reverse=True)[:L["max_watch"]]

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
