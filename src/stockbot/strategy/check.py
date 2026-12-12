"""Arithmetic check of stage 3 (docs/STRATEGY.md §6).

Follows stage 3's 「売買の目安の決め方」 with code, using the stock data of §5.1
and the AI's own base target (``target_12m.base``) and ``is_fresh``, then compares
the result with the AI's numbers. Stage 3's output is never rewritten.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Optional

from .inputs import business_days_inclusive, previous_business_day
from .stockdata import floor_price, tick_size

TOL_RR = 0.05
TOL_UPSIDE = 0.5
TOL_HORIZON = 1
MAX_HORIZON = 15
MIN_RR = 1.5
MAX_STOP_PCT = 8.0
MIN_UPSIDE = 10.0
MIN_TURNOVER = 1e8
EARNINGS_EXCLUDE_DAYS = 5
PREV_YEAR_RE = re.compile(r"前年は\s*(\d{4}-\d{2}-\d{2})")


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None  # NaN -> None


def resistances(row: dict) -> list[float]:
    """上の抵抗 of stage 3: 20-day high, YTD high, all-time high."""
    return [v for v in (_num(row.get(k)) for k in ("high20", "ytd_high", "all_time_high"))
            if v is not None]


def first_above(levels: list[float], ref: float, atr: float) -> Optional[float]:
    """Lowest resistance at least one ATR above ``ref`` (closer ones count as broken)."""
    c = [x for x in levels if x >= ref + atr and x > ref]
    return min(c) if c else None


def _parse_date(s: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


def earnings_reference(pick: dict, row: dict, holidays: set[date]) -> tuple[Optional[date], str]:
    """Next earnings date used by the rules (stage 3 「数字の出どころ」).

    Confirmed date (data, then the pick's own field), else the estimate from
    ``earnings_basis`` (previous year's date + 1 year, moved 5 business days earlier).
    """
    for src, v in (("data", row.get("next_earnings_date")), ("pick", pick.get("next_earnings_date"))):
        d = _parse_date(v)
        if d is not None:
            return d, src
    m = PREV_YEAR_RE.search(str(pick.get("earnings_basis") or ""))
    if not m:
        return None, "unknown"
    prev = _parse_date(m.group(1))
    if prev is None:
        return None, "unknown"
    try:
        est = prev.replace(year=prev.year + 1)
    except ValueError:  # Feb 29
        est = prev.replace(year=prev.year + 1, day=28)
    for _ in range(5):
        est = previous_business_day(est, holidays)
    return est, "estimate"


def expected_levels(pick: dict, row: dict, *, target: date, holidays: set[date]) -> tuple[Optional[dict], str]:
    """Code version of stage 3's trading levels. Returns (values, reason if None)."""
    close, atr = _num(row.get("close")), _num(row.get("atr14"))
    base = _num((pick.get("target_12m") or {}).get("base"))
    if close is None or atr is None or base is None or close <= 0:
        return None, "前日終値・ATR・基本の目標株価のどれかがない"
    tick = tick_size(close)
    res = resistances(row)
    cap_t1 = close + 4 * atr
    fresh = bool(pick.get("is_fresh"))
    out: dict = {"tick": tick}
    if fresh:
        stop = floor_price(close * 0.99)
        kari = floor_price(min(base / 1.1, stop / 0.92))
        t1 = first_above(res, kari, atr)
        if t1 is None:
            t1 = (kari + base) / 2
        t1 = floor_price(min(t1, base, cap_t1))
        buy_limit = floor_price(min(kari, (t1 + 1.5 * stop) / 2.5))
        ref, entry_low, entry_high = buy_limit, close, buy_limit
        out.update(kari=kari, buy_limit=buy_limit)
    else:
        if pick.get("category") == "リバウンド":
            low20 = _num(row.get("low20"))
            if low20 is None:
                return None, "直近の安値がない"
            stop = floor_price(min(low20 * 0.99, close - 1.5 * atr))
            ma25 = _num(row.get("ma25"))
            if ma25 is not None and ma25 > close:
                t1 = ma25
            else:
                t1 = first_above(res, close, atr)
                if t1 is None:
                    t1 = (close + base) / 2
            entry_low = low20 * 1.01
        else:
            stop = floor_price(close - 1.5 * atr)
            t1 = first_above(res, close, atr)
            if t1 is None:
                t1 = (close + base) / 2
            entry_low = close * 0.97
        t1 = floor_price(min(t1, base, cap_t1))
        ref, entry_high = close, close
        out["buy_limit"] = None
    t2 = first_above(res, t1, atr)
    t2 = floor_price(min(t2 if t2 is not None else base, base))
    entry_low = floor_price(entry_low)
    if not (stop < entry_low <= entry_high):
        entry_low = floor_price((stop + entry_high) / 2)
    rr = (t1 - ref) / (ref - stop) if ref > stop else None
    out.update(stop=stop, t1=t1, t2=t2, entry_low=entry_low, entry_high=entry_high,
               risk_reward=None if rr is None else round(rr, 3), risk_reward_raw=rr,
               upside_pct=round((base - close) / close * 100, 2),
               stop_pct=round((ref - stop) / ref * 100, 2), ref=ref)
    edate, esrc = earnings_reference(pick, row, holidays)
    out["earnings_date"], out["earnings_source"] = (edate.isoformat() if edate else None), esrc
    if edate is not None:
        last_day = previous_business_day(edate, holidays)
        out["horizon_days"] = min(MAX_HORIZON, business_days_inclusive(target, last_day, holidays))
        out["earnings_within_days"] = business_days_inclusive(target, edate, holidays)
    else:
        out["horizon_days"] = None
        out["earnings_within_days"] = None
    return out, ""


def _ai_values(pick: dict) -> dict:
    t = pick.get("targets") or {}
    e = pick.get("entry") or {}
    return {
        "close": _num((pick.get("price_ref") or {}).get("close")),
        "stop": _num((pick.get("stop_loss") or {}).get("price")),
        "buy_limit": _num(pick.get("buy_limit")),
        "t1": _num((t.get("t1") or {}).get("price")),
        "t2": _num((t.get("t2") or {}).get("price")),
        "entry_low": _num(e.get("low")),
        "entry_high": _num(e.get("high")),
        "risk_reward": _num(pick.get("risk_reward")),
        "upside_pct": _num(pick.get("upside_pct")),
        "horizon_days": _num(pick.get("horizon_days")),
    }


def compare(ai: dict, exp: dict, row: dict) -> list[dict]:
    """Differences beyond the tolerances of §6."""
    diffs: list[dict] = []

    def add(field: str, a: Any, b: Any) -> None:
        diffs.append({"field": field, "ai": a, "code": b})

    def off(a: Optional[float], b: Optional[float]) -> bool:
        if a is None or b is None:
            return True
        tol = max(tick_size(a), tick_size(b))  # one tick of either price level
        return abs(a - b) > tol + 1e-9

    close = _num(row.get("close"))
    if off(ai["close"], close):
        add("price_ref.close", ai["close"], close)
    for f in ("stop", "t1", "t2", "entry_low", "entry_high"):
        if off(ai[f], exp[f]):
            add(f, ai[f], exp[f])
    if exp.get("buy_limit") is None:
        if ai["buy_limit"] is not None:
            add("buy_limit", ai["buy_limit"], None)
    elif off(ai["buy_limit"], exp["buy_limit"]):
        add("buy_limit", ai["buy_limit"], exp["buy_limit"])
    if exp["risk_reward"] is not None and (
            ai["risk_reward"] is None or abs(ai["risk_reward"] - exp["risk_reward"]) > TOL_RR):
        add("risk_reward", ai["risk_reward"], exp["risk_reward"])
    if ai["upside_pct"] is None or abs(ai["upside_pct"] - exp["upside_pct"]) > TOL_UPSIDE:
        add("upside_pct", ai["upside_pct"], exp["upside_pct"])
    if exp["horizon_days"] is not None and (
            ai["horizon_days"] is None or abs(ai["horizon_days"] - exp["horizon_days"]) > TOL_HORIZON):
        add("horizon_days", ai["horizon_days"], exp["horizon_days"])
    return diffs


def violations(exp: dict, row: dict, pick: dict, budget_yen: int) -> list[str]:
    """Conditions under which stage 3 should not have picked the stock (選ばないもの)."""
    out = []
    close = _num(row.get("close")) or 0.0
    base = _num((pick.get("target_12m") or {}).get("base")) or 0.0
    rr = exp.get("risk_reward_raw")
    if rr is None or rr < MIN_RR - 1e-9:
        out.append(f"リスクリワードが1.5未満（{exp.get('risk_reward')}）")
    if exp["stop_pct"] > MAX_STOP_PCT + 1e-9:
        out.append(f"損切りまでの幅が8%を超える（{exp['stop_pct']}%）")
    if exp["upside_pct"] < MIN_UPSIDE - 1e-9:
        out.append(f"上値余地が+10%未満（{exp['upside_pct']}%）")
    if base > 2 * close:
        out.append("基本の目標株価が前日終値の2倍を超える")
    if pick.get("is_fresh") and exp.get("buy_limit") is not None and exp["buy_limit"] <= close:
        out.append("買う上限が前日終値以下")
    price = exp["buy_limit"] if exp.get("buy_limit") is not None else close
    if price * 100 > budget_yen:
        out.append(f"100株で予算を超える（{price * 100:,.0f}円）")
    turnover = _num(row.get("turnover_avg20"))
    turnover = turnover if turnover is not None else _num(row.get("turnover_prev"))
    if turnover is None or turnover < MIN_TURNOVER:
        out.append(f"売買代金が1億円未満か不明（{turnover}）")
    within = exp.get("earnings_within_days")
    if within is not None and within <= EARNINGS_EXCLUDE_DAYS:
        out.append(f"次回決算が5営業日以内（{exp.get('earnings_date')}）")
    return out


def check_picks(s3: dict, stock_data: dict[str, dict], *, target: date,
                holidays: set[date], budget_yen: int) -> dict:
    """Check every pick of stage 3 (§6). Returns the content of ``check.json``."""
    results = []
    for p in s3.get("picks") or []:
        if not isinstance(p, dict):
            continue
        code = str(p.get("code"))
        row = stock_data.get(code) or {}
        exp, why = expected_levels(p, row, target=target, holidays=holidays)
        item: dict = {"code": code, "name": p.get("name"), "category": p.get("category"),
                      "is_fresh": p.get("is_fresh")}
        if exp is None:
            item.update(checked=False, reason=why, diffs=[], violations=[])
        else:
            item.update(checked=True, expected=exp, diffs=compare(_ai_values(p), exp, row),
                        violations=violations(exp, row, p, budget_yen))
        results.append(item)
    return {
        "date": target.isoformat(),
        "picks": results,
        "mismatch_count": sum(1 for r in results if r["diffs"]),
        "violation_count": sum(1 for r in results if r["violations"]),
        "unchecked_count": sum(1 for r in results if not r["checked"]),
    }


def unchecked_codes(check: Optional[dict]) -> set[str]:
    """Codes that could not be checked (no price, ATR or base target), shown on LINE (§8.2)."""
    if not check:
        return set()
    return {r["code"] for r in check.get("picks") or [] if not r.get("checked")}


def flagged_codes(check: Optional[dict]) -> set[str]:
    """Codes shown as 「計算違い」 on LINE (§8.2): differences or violations."""
    if not check:
        return set()
    return {r["code"] for r in check.get("picks") or [] if r.get("diffs") or r.get("violations")}


__all__ = ["check_picks", "expected_levels", "flagged_codes", "unchecked_codes", "first_above",
           "resistances", "earnings_reference"]
