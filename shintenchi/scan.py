"""1銘柄の判定、全体のまとめ、LINE の文面、週足の取得。"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import breadth as br
from . import daily as dl
from . import weekly as wk
from .common import _f, ohlcv, rr

MAX_CANDIDATES = 5
MAX_BOTTOMS = 3
MIN_SCORE = 40               # これ未満の買い候補は出さない（日足のサイン1つだけ、など）
DEAD_RANGE = 0.05            # 60日の値幅が5%未満で、
DEAD_ATR = 0.007             # 1日の値幅の平均も0.7%未満なら、値が張り付いた銘柄として外す
MIN_RR = 0.6                 # 目標が買い目安に近すぎる（損益比0.6未満）候補は出さない
MAX_CHARS = 4800             # LINE の1通は5000文字まで

RIGHT_STAGES = ("天井圏", "下降")
STAGE_POINTS = {"上昇初期": 25, "上昇中": 15, "底練り": 10, "もみ合い": 5, "不明": 5}

# 同じ銘柄に複数のサインが出たとき、買い目安などはこの順で先のサインのものを使う
LEVEL_PRIORITY = (
    "long_high", "retest", "saucer", "base", "asc_triangle_w", "asc_support_w", "tl_w",
    "inv_hs", "double_bottom", "g1", "asc_triangle_up", "triangle_up", "falling_wedge_up",
    "tl_break", "bb_squeeze", "asc_triangle_support", "half", "tl", "g2", "g3", "g3_50",
    "gap_white", "dormant", "obv_bb",
)

DAILY_POINTS = {
    "inv_hs": 25, "double_bottom": 25, "g1": 25,
    "asc_triangle_up": 20, "triangle_up": 20, "falling_wedge_up": 20,
    "tl_break": 20, "bb_squeeze": 20, "tl": 20, "dormant": 20, "half": 20,
    "gap_white": 15, "obv_bb": 15, "asc_triangle_support": 15,
}
WEEKLY_POINTS = {"asc_support_w": 20, "tl_w": 20}   # B5(b)・B6 の週足
MONTHLY_BOTTOM_BONUS = 5     # B12: 月足の底の足はさらに加点
MA_FAMILY = ("g2", "g3", "g3_50")   # 移動平均線での押し目は、どれが出ても1回分（20点）

SIGNAL_LABELS = {
    "g1": "グランビル①（75日線が下げ止まり、上に抜けた）",
    "g2": "グランビル②（上向きの25日線を割って戻した）",
    "g3": "グランビル③（上向きの25日線で反発）",
    "g3_50": "50日線で反発",
    "tl": "上昇トレンドラインで反発",
    "tl_break": "下降トレンドラインを出来高を伴って上抜け",
    "obv_bb": "ボリンジャー−2σ付近でもOBVは上向き",
    "bb_squeeze": "ボリンジャーの収束から上放れ",
    "inv_hs": "逆三尊のネックラインを上抜け",
    "double_bottom": "2番底をつけてネックラインを上抜け",
    "asc_triangle_up": "上昇三角形（下値切り上げ・上値水平）を上放れ",
    "triangle_up": "三角保ち合いを上放れ",
    "falling_wedge_up": "下降ウェッジを上放れ",
    "gap_white": "上放れ並び赤",
    "dormant": "枯れ草に火（久しぶりの大商い）",
    "half": "半値押しで下げ止まり（上げ幅の半分まで押して陽線）",
    "asc_triangle_support": "上昇三角形の下辺で押し目",
    "asc_support_w": "週足の上昇三角形の下辺で押し目",
    "tl_w": "週足の上昇トレンドラインで反発",
}

BOTTOM_LABELS = {
    "selling_climax": "セリングクライマックス",
    "island_bottom": "アイランドリバーサル（底）",
    "tasuki": "急落後のたすき線（目先のリバウンド）",
    "big_bull": "長い下げの後の大陽線",
    "morning_star": "明けの明星",
}
BOTTOM_ORDER = ("selling_climax", "island_bottom", "tasuki", "morning_star", "big_bull")


def _held(months: float) -> str:
    return f"{months / 12:.1f}年" if months >= 18 else f"{months:.0f}か月"


def _levels(kind: str, sig: dict, d: pd.DataFrame) -> Tuple[float, float, float, float]:
    """買い目安（下・上）、損切り、目標。"""
    c = float(d["Close"].iloc[-1])
    hi60 = float(d["High"].iloc[-60:].max())
    lo10 = float(d["Low"].iloc[-10:].min())
    atr = float(d["atr20"].iloc[-1]) if np.isfinite(d["atr20"].iloc[-1]) else c * 0.03
    m25 = float(d["ma25"].iloc[-1])

    def above(target: float, fallback: float) -> float:
        return target if np.isfinite(target) and target > c * 1.03 else fallback

    if kind in ("long_high", "base", "saucer", "asc_triangle_w"):
        level = sig["level"]
        buy_lo, buy_hi = level, max(level, min(c, level * 1.05))
        sl = level * 0.94
        if kind == "saucer" and sig.get("platform"):
            sl = max(sl, sig["platform"]["low"] * 0.98)
        height = level - sig["base_low"]
        tp = min(level + height, level * 1.35)
        tp = max(tp, c * 1.08)
        return buy_lo, buy_hi, sl, tp
    if kind == "retest":
        level = sig["level"]
        tp = max(sig["since_high"], level + (level - sig["base_low"]) * 0.5)
        return level, level * 1.03, level * 0.95, max(tp, c * 1.06)
    if kind in ("inv_hs", "double_bottom"):
        neck = sig["neck"]
        tp = neck + (neck - sig["low"])
        return neck, max(neck, c), neck * 0.96, max(tp, c * 1.06)
    if kind in ("asc_triangle_up", "triangle_up", "falling_wedge_up"):
        line = sig["line"]
        tp = line + sig["height"]
        return line, max(line, c), sig["low"] * 0.98, max(tp, c * 1.06)
    if kind == "g1":
        line = sig["line"]
        return line, max(line, c), line * 0.96, above(hi60, c + 3.0 * atr)
    if kind == "tl_break":
        return sig["line"], max(sig["line"], c), sig["swing_low"] * 0.99, above(sig["swing_high"], c + 3.0 * atr)
    if kind == "bb_squeeze":
        return sig["ma25"] + sig["band"] * 0.5, c, sig["ma25"] * 0.98, c + 2.0 * sig["band"]
    if kind == "tl":
        line = sig["line"]
        tp = above(sig.get("channel_top", float("nan")), above(hi60, c + 2.0 * atr))
        return line, line * 1.02, line * 0.97, tp
    if kind in ("g2", "g3", "g3_50"):
        line = sig["line"]
        return line, line * 1.02, min(lo10, line * 0.97), above(hi60, c + 2.0 * atr)
    if kind == "gap_white":
        return sig["gap_top"], c, sig["gap_top"] * 0.98, c + 3.0 * atr
    if kind == "dormant":
        return c * 0.97, c, sig["low5"] * 0.98, above(float(d["High"].iloc[-245:].max()), c + 3.0 * atr)
    if kind in ("asc_triangle_support", "asc_support_w"):
        line = sig["line"]
        return line, line * 1.02, min(sig["low"], line) * 0.97, above(sig["top"], c + 2.0 * atr)
    if kind == "tl_w":
        line = sig["line"]
        return line, line * 1.03, line * 0.95, above(float(d["High"].iloc[-120:].max()), c + 3.0 * atr)
    if kind == "half":
        return max(sig["half"], sig["low"]), c, sig["low"] * 0.98, above(sig["high"], c + 2.0 * atr)
    if kind == "obv_bb":
        return min(c, sig["bb_low"]), c, lo10 * 0.98, above(m25, c + 2.0 * atr)
    return c, c, c * 0.95, c * 1.05


def evaluate(ticker: str, name: str, sector: str, d_raw: pd.DataFrame,
             w_raw: Optional[pd.DataFrame], m_raw: Optional[pd.DataFrame] = None,
             today: Optional[pd.Timestamp] = None) -> Optional[dict]:
    """1銘柄を判定する。買い候補・底打ち候補・危険サインの情報を返す。m_raw は月足（あれば）。"""
    d = dl.daily_frame(d_raw)
    if d is None:
        return None
    # ほとんど値が動かない銘柄（TOB で値段が張り付いている等）は見ない
    rng60 = float(d["High"].iloc[-60:].max() / d["Low"].iloc[-60:].min() - 1.0)
    if rng60 < DEAD_RANGE and _f(d["atr20_pct"].iloc[-1]) < DEAD_ATR:
        return None
    w = wk.analyze_weekly(w_raw, m_raw, today)
    stage = w["stage"]

    f = dl.formations(d)
    tl = dl.trendlines(d)
    dangers = dl.danger_signals(d, f, tl) + list(w.get("tops", []))

    signals: Dict[str, dict] = {}
    for key in ("long_high", "retest", "saucer", "base"):
        if w.get(key):
            signals[key] = w[key]
    if w.get("asc_triangle"):
        signals["asc_triangle_w"] = {**w["asc_triangle"], "level": w["asc_triangle"]["line"],
                                     "base_low": w["asc_triangle"]["low"]}
    if w.get("asc_support"):
        signals["asc_support_w"] = w["asc_support"]
    if w.get("trendline"):
        signals["tl_w"] = w["trendline"]
    signals.update(dl.granville(d))
    signals.update({k: v for k, v in tl.items() if k in ("tl", "tl_break")})
    ob = dl.obv_bollinger(d)
    if ob:
        signals["obv_bb"] = ob
    sq = dl.bb_squeeze_breakout(d)
    if sq:
        signals["bb_squeeze"] = sq
    dm = dl.dormant_ignition(d)
    if dm:
        signals["dormant"] = dm
    hr = dl.half_retrace(d)
    if hr:
        signals["half"] = hr
    signals.update(dl.candle_buys(d))
    signals.update(dl.formation_buys(d, f))
    acc = dl.accumulation(d)
    bottoms = dl.bottom_signals(d)
    weekly_bottoms = list(w.get("bottoms", []))

    c = float(d["Close"].iloc[-1])
    rec = {
        "ticker": ticker, "name": name, "sector": sector, "price": c, "stage": stage,
        "dangers": dangers, "candidate": None, "bottom": None,
        "signal_keys": list(signals) + list(weekly_bottoms) + list(bottoms),   # ログ用（出た数を数える）
    }

    # 買い候補（左側）: 右側の局面と売り抜けの形は除く。
    # ただし長い足の高値・底練りを抜けたばかりなら、値動きが大きくなるのは当然なので
    # 「高値圏で値動きが荒い」だけでは外さない
    fresh_break = any(k in signals for k in ("long_high", "base", "saucer", "asc_triangle_w"))
    gate = [x for x in dangers if not (fresh_break and x == "高値圏で値動きが荒い")]
    if (signals or weekly_bottoms) and stage not in RIGHT_STAGES and not gate:
        score = STAGE_POINTS.get(stage, 5)
        labels: List[str] = []
        notes: List[str] = []
        lh = signals.get("long_high")
        if lh:
            score += 30 + min(20, int(round(lh["level_months"] / 12 * 8)))
            held = _held(lh["level_months"])
            if lh["beyond_history"]:
                labels.append(f"{held}抜けなかった高値を突破（取れた約{lh['years']:.0f}年で最高値）")
            elif lh["years"] >= 1.5:
                labels.append(f"{held}抜けなかった高値を突破（約{lh['years']:.0f}年ぶりの高値）")
            else:
                labels.append(f"{held}抜けなかった高値を突破")
            if lh.get("higher_lows"):
                score += 5
                notes.append("長い目で下値が切り上がっている")
        rt = signals.get("retest")
        if rt:
            score += 25 + min(15, int(round(rt["level_months"] / 12 * 6)))
            labels.append(f"{rt['weeks_ago']}週前に抜けた高値まで押して支え（抵抗線が支持線に）")
        sc = signals.get("saucer")
        if sc:
            score += 30 + (10 if sc.get("platform") else 0) + min(10, int(round(sc["weeks"] / 52 * 5)))
            labels.append("ラウンドボトム＋プラットフォームを上放れ" if sc.get("platform") else "ラウンドボトムの縁を上放れ")
        bs = signals.get("base")
        if bs:
            score += 30 + min(20, int(round(bs["weeks"] / 52 * 10)))
            labels.append(f"{bs['weeks']}週の底練りを上放れ")
        if "asc_triangle_w" in signals:
            score += 25
            labels.append("週足の上昇三角形を上放れ")
        for key, pts in WEEKLY_POINTS.items():
            if key in signals:
                score += pts
                labels.append(SIGNAL_LABELS[key])
        vol_notes = [s for s in (lh, sc, bs) if s and s.get("vol_ok")]
        if vol_notes:
            score += 10
            notes.append(f"週の出来高{vol_notes[0]['vol_ratio']:.1f}倍")
        for key, pts in DAILY_POINTS.items():
            if key in signals:
                score += pts + (5 if key == "tl" and np.isfinite(signals[key].get("channel_top", float("nan"))) else 0)
                labels.append(SIGNAL_LABELS[key] + ("（チャネルの下限）" if key == "tl" and np.isfinite(signals[key].get("channel_top", float("nan"))) else ""))
        ma_hits = [k for k in MA_FAMILY if k in signals]
        if ma_hits:
            score += 20
            labels.extend(SIGNAL_LABELS[k] for k in ma_hits)
        if weekly_bottoms:
            score += 15 + (MONTHLY_BOTTOM_BONUS if w.get("monthly_bottoms") else 0)
            labels.extend(weekly_bottoms)
        if acc["ok"]:
            score += 10
            notes.append(f"上げた日の出来高が下げた日の{acc['ratio']:.1f}倍（買い集めの形）")
        if acc["obv_lead"]:
            score += 5
            notes.append("OBVが株価より先に高値更新")

        kinds = [k for k in LEVEL_PRIORITY if k in signals]
        if kinds:
            kind = kinds[0]
            buy_lo, buy_hi, sl, tp = _levels(kind, signals[kind], d)
        else:   # 週足の底の足だけ
            buy_lo, buy_hi, sl, tp = c * 0.98, c, float(d["Low"].iloc[-20:].min()) * 0.98, float(d["ma50"].iloc[-1])
        entry = (buy_lo + buy_hi) / 2.0
        r = rr(entry, tp, sl)
        if r >= 1.5:
            score += 5
        elif r < 0.8:
            score -= 10
        if r < MIN_RR:
            score = -1      # 目標が近すぎる: 出さない
        rec["candidate"] = {
            "score": int(score), "labels": labels, "notes": notes,
            "buy_low": buy_lo, "buy_high": buy_hi, "sl": sl, "tp": tp, "rr": r,
        }

    # 底打ち候補（右側のピンポイント）
    if bottoms and not dangers:
        kind = next(k for k in BOTTOM_ORDER if k in bottoms)
        low = bottoms[kind]["low"]
        m25 = float(d["ma25"].iloc[-1])
        tp = m25 if np.isfinite(m25) and m25 > c * 1.03 else c * 1.06
        sl = low * 0.98
        rec["bottom"] = {
            "kind": "・".join(BOTTOM_LABELS[k] for k in BOTTOM_ORDER if k in bottoms),
            "sl": sl, "tp": tp, "rr": rr(c, tp, sl),
        }
    return rec


def screen(daily: Dict[str, Tuple[str, str, pd.DataFrame]],
           weekly: Dict[str, pd.DataFrame],
           breadth: Optional[dict] = None,
           log: Callable[[str], None] = print,
           monthly: Optional[Dict[str, pd.DataFrame]] = None,
           today: Optional[pd.Timestamp] = None) -> dict:
    """daily: {ticker: (name, sector, 日足)}、weekly: {ticker: 週足}、breadth: 地合いの数字、monthly: {ticker: 月足}。"""
    monthly = monthly or {}
    cands: List[dict] = []
    bottoms: List[dict] = []
    info: Dict[str, dict] = {}
    errors = 0
    sig_counts: Dict[str, int] = {}
    danger_counts: Dict[str, int] = {}
    for ticker, (name, sector, d_raw) in daily.items():
        try:
            rec = evaluate(ticker, name, sector, d_raw, weekly.get(ticker), monthly.get(ticker), today)
        except Exception as e:  # 1銘柄の失敗で全体を止めない
            errors += 1
            if errors <= 3:
                log(f"shintenchi: {ticker} の判定でエラー: {e!r}")
            continue
        if rec is None:
            continue
        info[ticker] = {"stage": rec["stage"], "dangers": rec["dangers"]}
        for k in rec.get("signal_keys", []):
            sig_counts[k] = sig_counts.get(k, 0) + 1
        for k in rec["dangers"]:
            danger_counts[k] = danger_counts.get(k, 0) + 1
        base = {k: rec[k] for k in ("ticker", "name", "sector", "price", "stage")}
        if rec["candidate"] and rec["candidate"]["score"] >= MIN_SCORE:
            cands.append({**base, **rec["candidate"]})
        if rec["bottom"]:
            bottoms.append({**base, **rec["bottom"]})
    cands.sort(key=lambda r: (r["score"], r["rr"]), reverse=True)
    bottoms.sort(key=lambda r: r["rr"], reverse=True)
    stages: Dict[str, int] = {}
    for v in info.values():
        stages[v["stage"]] = stages.get(v["stage"], 0) + 1
    return {
        "candidates": cands[:MAX_CANDIDATES],
        "n_candidates": len(cands),
        "bottoms": bottoms[:MAX_BOTTOMS],
        "info": info,
        "stages": stages,
        "breadth": breadth or {},
        "weekly_ok": len(weekly) > 0,
        "n_daily": len(daily),
        "n_weekly": sum(1 for t in daily if t in weekly),
        "n_monthly": sum(1 for t in daily if t in monthly),
        "errors": errors,
        "signal_counts": dict(sorted(sig_counts.items(), key=lambda x: -x[1])),
        "danger_counts": dict(sorted(danger_counts.items(), key=lambda x: -x[1])),
    }


def warning_line(info: Optional[dict]) -> str:
    """本命・注目・短期の候補に添える一行（右側の局面か売り抜けの形があるときだけ）。"""
    if not info:
        return ""
    parts: List[str] = []
    if info["stage"] in RIGHT_STAGES:
        parts.append(f"週足は{info['stage']}（相場の一生の右側）")
    parts.extend(info["dangers"][:2])
    if not parts:
        return ""
    return "   ⚠ 新天地流: " + " / ".join(parts)


def _yen(x: float) -> str:
    return f"{int(round(x))}"


def build_message(result: Optional[dict], error: str = "") -> str:
    lines: List[str] = ["◆ 相場の一生チェック（新天地流）"]
    if result is None:
        lines.append("今日はエラーで作れませんでした（本命・注目・短期には影響なし）。")
        if error:
            lines.append(f"理由: {error[:120]}")
        return "\n".join(lines)
    lines.append("")
    lines.append("◇ 地合い")
    lines.extend(br.lines(result.get("breadth") or {}))
    lines.append("")
    lines.append("◇ 左側の買い候補（底練り→上昇で買う）")
    if not result["weekly_ok"]:
        lines.append("※週足が取れず、今日は日足だけで判定。")
    cands = result["candidates"]
    if cands:
        for i, r in enumerate(cands, 1):
            lines.append(f"{i}. {r['ticker']} {r['name']} / {r['sector']}")
            lines.append(f"   局面: {r['stage']} ／ " + "・".join(r["labels"][:2]))
            if r["notes"]:
                lines.append("   " + "・".join(r["notes"][:2]))
            buy = _yen(r["buy_low"]) if abs(r["buy_high"] - r["buy_low"]) < 1 else f"{_yen(r['buy_low'])}〜{_yen(r['buy_high'])}"
            lines.append(f"   買い目安: {buy}円 / 現値: {_yen(r['price'])}円")
            lines.append(f"   損切り: {_yen(r['sl'])}円 / 目標: {_yen(r['tp'])}円 / RR: {r['rr']:.2f}")
            lines.append("")
        if result["n_candidates"] > len(cands):
            lines.append(f"（ほか {result['n_candidates'] - len(cands)} 銘柄が条件を満たした）")
    else:
        lines.append("今日は左側の買いサインなし。")
    if result["bottoms"]:
        lines.append("")
        lines.append("◇ 右側のピンポイント（慎重に・小さく）")
        for i, r in enumerate(result["bottoms"], 1):
            lines.append(f"{i}. {r['ticker']} {r['name']}: {r['kind']}")
            lines.append(f"   現値: {_yen(r['price'])}円 / 損切り: {_yen(r['sl'])}円 / 目標: {_yen(r['tp'])}円")
    st = result["stages"]
    if st:
        order = ("底練り", "上昇初期", "上昇中", "もみ合い", "天井圏", "下降", "不明")
        summary = " ".join(f"{k}{st[k]}" for k in order if st.get(k))
        lines.append("")
        lines.append(f"局面の分布（流動性を満たす{result['n_daily']}銘柄）: {summary}")
    text = "\n".join(lines).rstrip()
    if len(text) > MAX_CHARS:
        cut = text.rfind("\n", 0, MAX_CHARS - 20)
        text = text[:cut if cut > 0 else MAX_CHARS - 20] + "\n（長いので以下省略）"
    return text


# ==========================================
# 週足の取得（ネットワーク）
# ==========================================

def _extract(raw: Optional[pd.DataFrame], ticker: str, n_req: int) -> Optional[pd.DataFrame]:
    if raw is None or len(raw) == 0:
        return None
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            lv0 = set(raw.columns.get_level_values(0))
            lvn = set(raw.columns.get_level_values(-1))
            if ticker in lv0:
                sub = raw[ticker]
            elif ticker in lvn:
                sub = raw.xs(ticker, axis=1, level=-1)
            elif n_req == 1:
                sub = raw.droplevel(0, axis=1) if "Close" in lvn else raw.droplevel(-1, axis=1)
            else:
                return None
        else:
            if n_req != 1:
                return None
            sub = raw
        return ohlcv(sub)
    except Exception:
        return None


def _fetch_batch(tickers: List[str], period: str, interval: str, min_rows: int, label: str,
                 chunk: int, pause: float, log: Callable[[str], None],
                 downloader: Optional[Callable[..., pd.DataFrame]]) -> Dict[str, pd.DataFrame]:
    """まとめて取る。何も返らなかった銘柄だけ、小さい塊で1回だけ取り直す。"""
    if downloader is None:
        import yfinance as yf

        def downloader(part):
            return yf.download(
                part, period=period, interval=interval, group_by="ticker",
                auto_adjust=False, progress=False, threads=4,
            )

    out: Dict[str, pd.DataFrame] = {}
    seen: set = set()          # 何かしら返ってきた銘柄（上場して日が浅いだけの銘柄は取り直さない）
    for size in (chunk, 20):
        missing = [t for t in tickers if t not in seen]
        if not missing:
            break
        for i in range(0, len(missing), size):
            part = missing[i:i + size]
            try:
                raw = downloader(part)
            except Exception as e:
                log(f"shintenchi: {label}の取得に失敗（{len(part)}銘柄）: {e!r}")
                continue
            for t in part:
                df = _extract(raw, t, len(part))
                if df is None or df["Close"].notna().sum() == 0:
                    continue
                seen.add(t)
                if len(df) >= min_rows:
                    out[t] = df
            if pause:
                time.sleep(pause)
    log(f"shintenchi: {label} {len(out)}/{len(tickers)} 銘柄（{min_rows}本未満 {len(seen) - len(out)}、取れず {len(tickers) - len(seen)}）")
    return out


def fetch_weekly(tickers: List[str], period: str = "10y", chunk: int = 100,
                 pause: float = 1.0, log: Callable[[str], None] = print,
                 downloader: Optional[Callable[..., pd.DataFrame]] = None) -> Dict[str, pd.DataFrame]:
    """週足（既定10年）。"""
    return _fetch_batch(tickers, period, "1wk", wk.MIN_WEEKS, "週足", chunk, pause, log, downloader)


def fetch_daily(tickers: List[str], period: str = "2y", chunk: int = 100,
                pause: float = 1.0, log: Callable[[str], None] = print,
                downloader: Optional[Callable[..., pd.DataFrame]] = None) -> Dict[str, pd.DataFrame]:
    """日足（既定2年。C2）。日報の銘柄ループは4か月分なので、52週高値や年初来高値の数に使う分を別に取る。
    年初来は1〜3月だと前年の1月から数えるので、1年では足りない。"""
    return _fetch_batch(tickers, period, "1d", dl.MIN_DAYS, "日足2年", chunk, pause, log, downloader)


def fetch_monthly(tickers: List[str], period: str = "10y", chunk: int = 100,
                  pause: float = 1.0, log: Callable[[str], None] = print,
                  downloader: Optional[Callable[..., pd.DataFrame]] = None) -> Dict[str, pd.DataFrame]:
    """月足（既定10年。C2）。月足の天井・底の足に使う。今月の途中の足は判定のときに外す。"""
    return _fetch_batch(tickers, period, "1mo", wk.MIN_MONTHS, "月足", chunk, pause, log, downloader)
