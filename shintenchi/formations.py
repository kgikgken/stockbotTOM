"""チャートの形（三尊・2番天井・ネックライン・三角保ち合い・ウェッジ・ブロードニング・ダイヤモンド）。

山と谷（前後 k 本で一番高い/安い足）から形を探し、「今日（最後の足）に形が決まったか」を見る。
ネックラインや線を抜けたのはここ数本のうち（FRESH 本以内）に限る。古い形は拾わない。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .common import line_at, swing_points

FRESH = 3            # 線を抜けたのが最後の何本以内か
SHOULDER_TOL = 0.06  # 三尊: 両肩の高さの差
HEAD_MIN = 0.03      # 三尊: 頭が肩より何%高いか
PEAK_TOL = 0.03      # 2番天井・2番底: 2つの山（谷）の差
MIN_GAP = 8          # 2つの山（谷）のあいだの最低本数
MIN_DEPTH = 0.05     # 2つの山のあいだの谷の深さ
FLAT_TOL = 0.02      # 上昇三角形: 上値がほぼ水平
VOL_BREAK = 1.2      # 上に抜けた足の出来高がふだんの何倍か
SUPPORT_TOUCH = 0.02  # 上昇三角形の下辺: 線の+2%以内まで押した（B5(b)）


def _crossed_down(c: np.ndarray, level_fn, t: int) -> bool:
    """今日の終値が線の下で、ここ FRESH 本のどこかではまだ線の上にいた。"""
    if not c[t] < level_fn(t) * 0.995:
        return False
    return any(c[i] >= level_fn(i) for i in range(max(0, t - FRESH), t))


def _crossed_up(c: np.ndarray, level_fn, t: int) -> bool:
    if not c[t] > level_fn(t) * 1.005:
        return False
    return any(c[i] <= level_fn(i) for i in range(max(0, t - FRESH), t))


def detect(h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray, vol20: np.ndarray,
           k: int = 5, window: int = 160, top_ref: float = float("nan"),
           bottom_ref: float = float("nan")) -> Dict[str, dict]:
    """最後の足で決まった形を返す。

    top_ref: 高値圏かどうかの基準（52週高値など）。天井の形は山がこの近くのときだけ数える。
    bottom_ref: 安値圏の基準（52週安値など）。底の形は谷がこの近くのときだけ数える。
    """
    out: Dict[str, dict] = {}
    n = len(c)
    s = max(0, n - window)
    hh, ll, cc = h[s:], l[s:], c[s:]
    vv, v20 = v[s:], vol20[s:]
    t = len(cc) - 1
    if t < 3 * k + 10:
        return out
    highs, lows = swing_points(hh, ll, k)
    vol_ok = np.isfinite(v20[t - 1]) and v20[t - 1] > 0 and vv[t] >= v20[t - 1] * VOL_BREAK

    def near_top(x: float) -> bool:
        return not np.isfinite(top_ref) or x >= top_ref * 0.95

    def near_bottom(x: float) -> bool:
        return not np.isfinite(bottom_ref) or x <= bottom_ref * 1.10

    # ---------------- 三尊（ヘッドアンドショルダーズ）のネックライン割れ
    if len(highs) >= 3:
        (ia, a), (ib, b), (ic, cpk) = highs[-3:]
        if (b >= a * (1 + HEAD_MIN) and b >= cpk * (1 + HEAD_MIN)
                and abs(a - cpk) / max(a, cpk) <= SHOULDER_TOL and t - ic <= 40 and near_top(b)):
            ta = ia + int(np.argmin(ll[ia:ib + 1]))
            tb = ib + int(np.argmin(ll[ib:ic + 1]))
            p, q = (ta, float(ll[ta])), (tb, float(ll[tb]))
            if _crossed_down(cc, lambda x: line_at(p, q, x), t):
                out["hs_top"] = {"neck": line_at(p, q, t), "head": b}

    # ---------------- 2番天井・トリプルトップのネックライン割れ
    if len(highs) >= 2 and "hs_top" not in out:
        (i1, p1), (i2, p2) = highs[-2:]
        if (abs(p1 - p2) / max(p1, p2) <= PEAK_TOL and i2 - i1 >= MIN_GAP
                and t - i2 <= 40 and near_top(max(p1, p2))):
            trough = float(ll[i1:i2 + 1].min())
            if trough <= min(p1, p2) * (1 - MIN_DEPTH) and _crossed_down(cc, lambda x: trough, t):
                triple = False
                if len(highs) >= 3:
                    i0, p0 = highs[-3]
                    triple = abs(p0 - p2) / max(p0, p2) <= PEAK_TOL and i1 - i0 >= MIN_GAP
                out["triple_top" if triple else "double_top"] = {"neck": trough, "peak": max(p1, p2)}

    # ---------------- 逆三尊のネックライン上抜け
    if len(lows) >= 3:
        (ia, a), (ib, b), (ic, cpk) = lows[-3:]
        if (b <= a * (1 - HEAD_MIN) and b <= cpk * (1 - HEAD_MIN)
                and abs(a - cpk) / min(a, cpk) <= SHOULDER_TOL and t - ic <= 40 and near_bottom(b)):
            pa = ia + int(np.argmax(hh[ia:ib + 1]))
            pb = ib + int(np.argmax(hh[ib:ic + 1]))
            p, q = (pa, float(hh[pa])), (pb, float(hh[pb]))
            if _crossed_up(cc, lambda x: line_at(p, q, x), t):
                out["inv_hs"] = {"neck": line_at(p, q, t), "low": b, "vol_ok": vol_ok}

    # ---------------- 2番底（ダブルボトム）のネックライン上抜け
    if len(lows) >= 2 and "inv_hs" not in out:
        (i1, p1), (i2, p2) = lows[-2:]
        if (abs(p1 - p2) / min(p1, p2) <= PEAK_TOL and i2 - i1 >= MIN_GAP
                and t - i2 <= 40 and near_bottom(min(p1, p2))):
            peak = float(hh[i1:i2 + 1].max())
            if peak >= max(p1, p2) * (1 + MIN_DEPTH) and _crossed_up(cc, lambda x: peak, t):
                out["double_bottom"] = {"neck": peak, "low": min(p1, p2), "vol_ok": vol_ok}

    # ---------------- 三角保ち合い・ウェッジ・ブロードニング（直近の山2つ・谷2つ）
    if len(highs) >= 2 and len(lows) >= 2:
        H1, H2 = highs[-2], highs[-1]
        L1, L2 = lows[-2], lows[-1]
        start = min(H1[0], L1[0])
        span_ok = t - start >= 15 and t - max(H2[0], L2[0]) <= 30
        if span_ok:
            ref = cc[t]
            sh = (H2[1] - H1[1]) / (H2[0] - H1[0]) / ref if H2[0] != H1[0] else 0.0
            sl = (L2[1] - L1[1]) / (L2[0] - L1[0]) / ref if L2[0] != L1[0] else 0.0
            upper = lambda x: line_at(H1, H2, x)  # noqa: E731
            lower = lambda x: line_at(L1, L2, x)  # noqa: E731
            height = max(H1[1], H2[1]) - min(L1[1], L2[1])
            flat_top = abs(H2[1] - H1[1]) / max(H1[1], H2[1]) <= FLAT_TOL
            info_up = {"line": upper(t), "low": float(min(L1[1], L2[1])), "height": height, "vol_ok": vol_ok}
            if flat_top and sl > 0:
                top_line = max(H1[1], H2[1])
                lo_now = lower(t)
                if _crossed_up(cc, lambda x: top_line, t) and vol_ok:
                    out["asc_triangle_up"] = {**info_up, "line": top_line}      # B5(a) 放れにつけ
                elif (lo_now > 0 and ll[t] <= lo_now * (1.0 + SUPPORT_TOUCH) and cc[t] >= lo_now
                      and cc[t] > cc[t - 1] and cc[t] < top_line and L2[0] > H1[0]):
                    # B5(b) 下辺（切り上がる安値の線）まで押して、前の足より高く引けた
                    out["asc_triangle_support"] = {"line": lo_now, "top": top_line, "low": float(L2[1])}
            elif sh < 0 < sl:
                if _crossed_up(cc, upper, t) and vol_ok:
                    out["triangle_up"] = info_up
                elif _crossed_down(cc, lower, t):
                    out["triangle_down"] = {"line": lower(t)}
            elif sh > 0 and sl > 0 and sl > sh:
                if _crossed_down(cc, lower, t):
                    out["rising_wedge_down"] = {"line": lower(t)}
            elif sh < 0 and sl < 0 and sh < sl:
                if _crossed_up(cc, upper, t) and vol_ok:
                    out["falling_wedge_up"] = info_up
    # ダイヤモンド（S10）: 高値圏で振れ幅が広がってから狭まり、右下の線（いちばん安い谷→次の谷）を割った
    if len(highs) >= 3 and len(lows) >= 3 and np.isfinite(top_ref):
        (a1i, a1), (a2i, a2), (a3i, a3) = highs[-3:]
        (b1i, b1), (b2i, b2), (b3i, b3) = lows[-3:]
        widen = a2 > a1 and b2 < b1
        narrow = a3 < a2 and b3 > b2
        order = a1i < b2i < a3i and b1i < a2i < b3i and t - max(a3i, b3i) <= 25
        if widen and narrow and order and a2 >= top_ref * 0.97 and (a3 - b3) < (a2 - b2) * 0.8:
            edge = lambda x: line_at((b2i, b2), (b3i, b3), x)  # noqa: E731
            if _crossed_down(cc, edge, t):
                out["diamond_down"] = {"line": edge(t), "top": a2}
    # ブロードニング: 山が3つ続けて切り上がり（1%以上ずつ）、谷が2つ続けて切り下がる。最後の山が52週高値
    if len(highs) >= 3 and len(lows) >= 2 and np.isfinite(top_ref):
        (j1, a1), (j2, a2), (j3, a3) = highs[-3:]
        (m1, b1), (m2, b2) = lows[-2:]
        rising = a2 >= a1 * 1.01 and a3 >= a2 * 1.01
        falling = b2 <= b1 * 0.99
        interleaved = j1 < m1 < j3 and j1 < m2 and t - j3 <= 30
        if rising and falling and interleaved and a3 >= top_ref * 0.99 and (a3 - b2) >= (a2 - b1) * 1.2:
            out["broadening"] = {"high": a3, "low": b2}
    return out


def channel_top(h: np.ndarray, lows: List[Tuple[int, float]], highs: List[Tuple[int, float]], t: int) -> float:
    """上昇トレンドライン（直近の切り上がる谷2つ）に平行な線を、そのあいだ以降の一番高い山に引く。"""
    if len(lows) < 2:
        return float("nan")
    p, q = lows[-2], lows[-1]
    after = [(i, v) for i, v in highs if i >= p[0]]
    if not after:
        return float("nan")
    offset = max(v - line_at(p, q, i) for i, v in after)
    if offset <= 0:
        return float("nan")
    return line_at(p, q, t) + offset
