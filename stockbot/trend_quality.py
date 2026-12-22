"""右肩上がりの足切り（Core/Watch）。ネットにはつながない（日足は呼ぶ側が渡す）。

直近 window 本（既定240本、約1年）の終値で見て、全部を満たしたら通過。段階は loose / standard / strict で、
数字は config.toml の [trend_quality.<段階>]。本番（stockbot/screen.py）と過去の当てはめ（stockbot/backtest.py）で
同じ関数を使う。

- 傾き（年率）: 対数終値の回帰直線の傾き × 245 を exp したもの − 1
- R²: 同じ回帰の決定係数（直線のきれいさ）
- 直近集中度: ln(終値[e] ÷ 終値[e−60]) ÷ ln(終値[e] ÷ 窓の最初の終値)。窓の上げが0以下なら不合格
  （「横ばい → 直近だけ急騰」を弾く）
- 傾き・R²・直近集中度は直近 skip_recent 本（既定10本）を除いて測る。e は今日の10本前。今の押しを形に入れない
- 最大下落率: 窓の中で、それまでの最高値から終値で何%下げたか（「暴落 → V字」を弾く）。こちらは今日まで。
  drawdown_basis = "topix" なら 1306.T との比で測る（全体の急落に巻き込まれただけの下げを数えない）
- 移動平均の向き: ma_slope_days 本前（既定20本前）より上なら上向き。段階ごとの決まりは ma_rule
- 窓の中に、1日で終値が ±max_daily_move（既定50%）を超えて動いた日がある銘柄（データの誤りよけ）、
  window 本ない銘柄（上場1年未満など）は通さない
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG

TIERS = ("loose", "standard", "strict")
TIER_NAMES = {"loose": "緩め", "standard": "標準", "strict": "厳しめ"}
DAYS_PER_YEAR = 245
DEFAULTS = {
    "mode": "off", "tier": "standard", "apply_core": True, "apply_watch": True, "period": "2y",
    "window": 240, "skip_recent": 10, "recent_days": 60, "ma_slope_days": 20, "drawdown_basis": "price",
    "max_daily_move": 0.50, "min_coverage": 0.8,
}
TIER_DEFAULTS = {
    "loose": {"min_annual_return": 0.10, "min_r2": 0.50, "max_recent_share": 0.75, "max_drawdown": 0.25,
              "ma_rule": "ma75_up"},
    "standard": {"min_annual_return": 0.15, "min_r2": 0.70, "max_recent_share": 0.60, "max_drawdown": 0.20,
                 "ma_rule": "ma75_200_up"},
    "strict": {"min_annual_return": 0.20, "min_r2": 0.85, "max_recent_share": 0.50, "max_drawdown": 0.15,
               "ma_rule": "perfect"},
}


def settings(overrides: dict | None = None) -> dict:
    """config.toml の [trend_quality]（無い項目は既定値）。overrides で一部を差し替えられる（テスト・当てはめ用）。"""
    raw = CFG.get("trend_quality", {})
    s = dict(DEFAULTS)
    s.update({k: v for k, v in raw.items() if not isinstance(v, dict)})
    s["tiers"] = {t: {**TIER_DEFAULTS[t], **raw.get(t, {})} for t in TIERS}
    if overrides:
        s.update(overrides)
    return s


def _sma(c: np.ndarray, n: int, back: int = 0) -> float:
    """最後から back 本前の時点の n 本の単純移動平均（足りなければ NaN）。"""
    end = len(c) - back
    if end < n or n <= 0:
        return np.nan
    return float(c[end - n:end].mean())


def _series(x) -> pd.Series | None:
    if x is None:
        return None
    s = pd.Series(x).astype(float).dropna()
    s = s[s > 0]
    return s if len(s) else None


def measure(close, bench=None, s: dict | None = None) -> dict:
    """終値の並び（古い → 新しい。最後が判定の日）から指標を出す。

    close・bench は pandas の Series（日付の index）。bench は drawdown_basis = "topix" のときの 1306.T の終値。
    戻り値の ok が False なら判定できない（why に理由）。
    """
    s = s or settings()
    c = _series(close)
    if c is None:
        return {"ok": False, "why": "日足が取れない", "n": 0}
    n = len(c)
    window, skip, recent = int(s["window"]), int(s["skip_recent"]), int(s["recent_days"])
    if n < window:
        return {"ok": False, "why": f"日足が{window}本ない", "n": n}
    w = c.iloc[-window:]
    wv = w.to_numpy()
    moves = np.abs(wv[1:] / wv[:-1] - 1)
    big_move = bool(moves.max() > float(s["max_daily_move"])) if len(moves) else False

    # 傾き・R²（直近 skip 本を除く）
    seg = np.log(wv[:window - skip])
    x = np.arange(len(seg), dtype=float)
    slope, inter = np.polyfit(x, seg, 1)
    fit = slope * x + inter
    ss_res = float(((seg - fit) ** 2).sum())
    ss_tot = float(((seg - seg.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    annual = float(np.exp(slope * DAYS_PER_YEAR) - 1)

    # 直近集中度（e は今日の skip 本前）
    e = window - 1 - skip
    up = float(np.log(wv[e] / wv[0]))
    recent_share = np.nan
    if up > 0 and e - recent >= 0:
        recent_share = float(np.log(wv[e] / wv[e - recent]) / up)

    # 最大下落率（今日まで）
    basis = "price"
    base = wv
    if s.get("drawdown_basis") == "topix":
        b = _series(bench)
        if b is not None:
            ratio = (w / b.reindex(w.index)).dropna()
            if len(ratio) >= 0.9 * window:
                base, basis = ratio.to_numpy(), "topix"
    max_dd = float((1 - base / np.maximum.accumulate(base)).max())

    # 移動平均の向き（日足全部から。今日と ma_slope_days 本前）
    cv = c.to_numpy()
    back = int(s["ma_slope_days"])
    ma = {}
    for k in (25, 75, 200):
        ma[k], ma[f"{k}_prev"] = _sma(cv, k), _sma(cv, k, back)
    up_flag = {k: bool(np.isfinite(ma[k]) and np.isfinite(ma[f"{k}_prev"]) and ma[k] > ma[f"{k}_prev"])
               for k in (25, 75, 200)}
    return {
        "ok": True, "n": n, "annual": annual, "r2": float(r2), "recent_share": recent_share, "max_dd": max_dd,
        "dd_basis": basis, "big_move": big_move,
        "ma25": ma[25], "ma75": ma[75], "ma200": ma[200],
        "ma25_up": up_flag[25], "ma75_up": up_flag[75], "ma200_up": up_flag[200],
    }


def _ma_ok(m: dict, rule: str) -> bool:
    if rule == "none":
        return True
    if rule == "ma75_up":
        return m["ma75_up"]
    if rule == "ma75_200_up":
        return bool(m["ma75"] > m["ma200"]) and m["ma75_up"] and m["ma200_up"]
    if rule == "perfect":
        return bool(m["ma25"] > m["ma75"] > m["ma200"]) and m["ma25_up"] and m["ma75_up"] and m["ma200_up"]
    raise ValueError(f"trend_quality: ma_rule が分からない: {rule}")


def passes(m: dict, tier: str, s: dict | None = None) -> tuple[bool, list[str]]:
    """段階 tier の合否と、通らなかった理由（短い言葉）。"""
    s = s or settings()
    if not m.get("ok"):
        return False, [m.get("why", "判定できない")]
    t = s["tiers"][tier]
    why = []
    if m["big_move"]:
        why.append("1日で±50%超の動き")
    if not (m["annual"] >= t["min_annual_return"]):
        why.append(f"傾き 年{m['annual'] * 100:+.0f}%")
    if not (m["r2"] >= t["min_r2"]):
        why.append(f"R² {m['r2']:.2f}")
    rs = m["recent_share"]
    if not np.isfinite(rs):
        why.append("1年で上げていない")
    elif rs > t["max_recent_share"]:
        why.append(f"直近集中 {rs:.2f}")
    if not (m["max_dd"] <= t["max_drawdown"]):
        why.append(f"最大下落 {m['max_dd'] * 100:.0f}%")
    if not _ma_ok(m, t["ma_rule"]):
        why.append("移動平均の向き")
    return not why, why


def evaluate(close, bench=None, s: dict | None = None) -> dict:
    """指標と、段階ごとの合否（pass）、使う段階（s['tier']）で通らなかった理由（why）。"""
    s = s or settings()
    m = measure(close, bench, s)
    m["pass"] = {t: passes(m, t, s)[0] for t in TIERS}
    m["why"] = passes(m, s["tier"], s)[1]
    return m


def brief(m: dict | None) -> dict | None:
    """記録に残す形（数字を丸める）。"""
    if not m:
        return None
    out = {"ok": m.get("ok", False), "pass": m.get("pass"), "why": m.get("why")}
    if m.get("ok"):
        for k, nd in (("annual", 3), ("r2", 3), ("recent_share", 3), ("max_dd", 3)):
            v = m.get(k)
            out[k] = round(float(v), nd) if v is not None and np.isfinite(v) else None
        out["dd_basis"] = m.get("dd_basis")
        out["ma"] = {k: m.get(f"{k}_up") for k in ("ma25", "ma75", "ma200")}
    return out


def line(m: dict | None, tier: str) -> str:
    """mode = "mark" のとき候補に添える一行。"""
    if not m or not m.get("ok"):
        return f"   右肩上がり: 判定できない（{(m or {}).get('why', '日足なし')}）"
    ok = "○" if m["pass"][tier] else "×"
    rs = m["recent_share"]
    rs_txt = f"{rs:.2f}" if np.isfinite(rs) else "-"
    return (f"   右肩上がり: 年{m['annual'] * 100:+.0f}% / R² {m['r2']:.2f} / 直近集中 {rs_txt} / "
            f"最大下落 {m['max_dd'] * 100:.0f}% → {TIER_NAMES[tier]}{ok}")
