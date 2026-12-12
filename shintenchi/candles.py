"""ローソク足の形（酒田五法ほか）。日足にも週足にも使う。

どれも配列 o, h, l, c と見る位置 t（最後の足なら len-1）を受け取り、形が出ていれば True。
unit は「大きい足」の目安にする値幅（日足なら20日の平均値幅、週足なら13週の平均値幅）。
"""
from __future__ import annotations

import numpy as np

LONG = 0.8        # 実体が平均値幅の0.8倍以上なら「大きい足」
SMALL = 0.35      # 前の足の実体の35%以下なら「小さい足」


def body(o, c, i) -> float:
    return abs(c[i] - o[i])


def bull(o, c, i) -> bool:
    return c[i] > o[i]


def bear(o, c, i) -> bool:
    return c[i] < o[i]


def upper_shadow(o, h, c, i) -> float:
    return h[i] - max(o[i], c[i])


def lower_shadow(o, l, c, i) -> float:
    return min(o[i], c[i]) - l[i]


def _long(o, c, i, unit) -> bool:
    return np.isfinite(unit) and unit > 0 and body(o, c, i) >= LONG * unit


# ---------------------------------------------------------------- 天井の足
def bearish_engulfing(o, h, l, c, t, unit) -> bool:
    """陰の包み足: 陽線を、次の大きめの陰線の実体がまるごと包む。"""
    return (
        bull(o, c, t - 1) and bear(o, c, t)
        and o[t] >= c[t - 1] and c[t] <= o[t - 1]
        and body(o, c, t) >= body(o, c, t - 1) * 1.2
        and _long(o, c, t, unit)
    )


def bearish_harami(o, h, l, c, t, unit) -> bool:
    """はらみ足（天井）: 大きい陽線の翌日に、その実体の中に収まる小さい足。"""
    return (
        bull(o, c, t - 1) and _long(o, c, t - 1, unit)
        and max(o[t], c[t]) <= c[t - 1] and min(o[t], c[t]) >= o[t - 1]
        and body(o, c, t) <= body(o, c, t - 1) * 0.4
    )


def evening_star(o, h, l, c, t, unit) -> bool:
    """宵の明星: 大きい陽線 → 上で小さい足 → 1本目の実体の半分より下まで戻す陰線。"""
    return (
        bull(o, c, t - 2) and _long(o, c, t - 2, unit)
        and body(o, c, t - 1) <= body(o, c, t - 2) * SMALL
        and min(o[t - 1], c[t - 1]) >= c[t - 2] * 0.998
        and bear(o, c, t) and c[t] < (o[t - 2] + c[t - 2]) / 2.0
    )


def dark_cloud(o, h, l, c, t, unit) -> bool:
    """かぶせ線: 大きい陽線の翌日、上で始まって前日の実体の半分より下で引ける陰線。"""
    return (
        bull(o, c, t - 1) and _long(o, c, t - 1, unit)
        and o[t] >= c[t - 1] * 1.005 and bear(o, c, t)
        and c[t] < (o[t - 1] + c[t - 1]) / 2.0 and c[t] > o[t - 1]
    )


def bearish_meeting(o, h, l, c, t, unit) -> bool:
    """出会い線（陰）: 大きい陽線の翌日、高く始まって前日と同じ値段で引ける陰線。"""
    return (
        bull(o, c, t - 1) and _long(o, c, t - 1, unit)
        and o[t] >= c[t - 1] * 1.01 and bear(o, c, t)
        and abs(c[t] / c[t - 1] - 1.0) <= 0.003
    )


def on_neck(o, h, l, c, t, unit) -> bool:
    """あて首線: 大きい陰線の翌日、安く始まって前日の安値あたりまでしか戻らない陽線（まだ下げる）。"""
    return (
        bear(o, c, t - 1) and _long(o, c, t - 1, unit)
        and o[t] < l[t - 1] and bull(o, c, t)
        and abs(c[t] / l[t - 1] - 1.0) <= 0.004
    )


def three_black_crows(o, h, l, c, t, unit) -> bool:
    """黒三兵（三羽がらす）: 陰線が3本、少しずつ安く引ける。"""
    for i in (t - 2, t - 1, t):
        if not bear(o, c, i) or body(o, c, i) < 0.5 * unit:
            return False
    for i in (t - 1, t):
        if not (c[i] < c[i - 1] and o[i] <= o[i - 1] and o[i] >= c[i - 1] * 0.99):
            return False
    return True


def tweezer_top(o, h, l, c, t, tol) -> bool:
    """毛抜き天井: 陽線の翌日に同じ高値（±tol）で陰線、前の実体の半分より下で引ける。"""
    return (
        h[t - 1] > 0 and abs(h[t] - h[t - 1]) / h[t - 1] <= tol
        and bull(o, c, t - 1) and bear(o, c, t)
        and c[t] < (o[t - 1] + c[t - 1]) / 2.0
    )


def hanging_man(o, h, l, c, t) -> bool:
    """首つり線の形（高値圏で出たときだけ意味がある）: 小さい実体、長い下ひげ、上ひげほぼなし。"""
    rng = h[t] - l[t]
    b = body(o, c, t)
    return (
        rng > 0 and b <= rng * 0.3
        and lower_shadow(o, l, c, t) >= b * 2.0
        and upper_shadow(o, h, c, t) <= rng * 0.1
    )


def gap_down_black_pair(o, h, l, c, t) -> bool:
    """下放れ並び黒: 窓を開けて下げ、陰線が2本並ぶ。"""
    return (
        h[t - 1] < l[t - 2] and bear(o, c, t - 1) and bear(o, c, t)
        and abs(o[t] / o[t - 1] - 1.0) <= 0.015 and h[t] < l[t - 2]
    )


# ---------------------------------------------------------------- 底・上昇の足
def bullish_engulfing(o, h, l, c, t, unit) -> bool:
    return (
        bear(o, c, t - 1) and bull(o, c, t)
        and o[t] <= c[t - 1] and c[t] >= o[t - 1]
        and body(o, c, t) >= body(o, c, t - 1) * 1.2
        and _long(o, c, t, unit)
    )


def morning_star(o, h, l, c, t, unit) -> bool:
    """明けの明星: 大きい陰線 → 下で小さい足 → 1本目の実体の半分より上まで戻す陽線。"""
    return (
        bear(o, c, t - 2) and _long(o, c, t - 2, unit)
        and body(o, c, t - 1) <= body(o, c, t - 2) * SMALL
        and max(o[t - 1], c[t - 1]) <= c[t - 2] * 1.002
        and bull(o, c, t) and c[t] > (o[t - 2] + c[t - 2]) / 2.0
    )


def red_three_soldiers(o, h, l, c, t, unit) -> bool:
    """赤三兵: 陽線が3本、少しずつ高く引け、始値は前の実体の中か近く。"""
    for i in (t - 2, t - 1, t):
        if not bull(o, c, i) or body(o, c, i) < 0.4 * unit:
            return False
    for i in (t - 1, t):
        if not (c[i] > c[i - 1] and o[i] >= o[i - 1] and o[i] <= c[i - 1] * 1.01):
            return False
    return True


def gap_up_white_pair(o, h, l, c, t) -> bool:
    """上放れ並び赤: 窓を開けて上げ、同じくらいの陽線が2本並ぶ（窓は埋めない）。"""
    if not (l[t - 1] > h[t - 2] and l[t] > h[t - 2]):
        return False
    if not (bull(o, c, t - 1) and bull(o, c, t)):
        return False
    b1, b2 = body(o, c, t - 1), body(o, c, t)
    return abs(o[t] / o[t - 1] - 1.0) <= 0.01 and b1 > 0 and 0.6 <= b2 / b1 <= 1.6


def bullish_tasuki(o, h, l, c, t) -> bool:
    """たすき線（陽）: 陰線の翌日、その実体の中で始まり、陰線の始値を上回って引ける陽線。"""
    return (
        bear(o, c, t - 1) and bull(o, c, t)
        and c[t - 1] <= o[t] <= o[t - 1] and c[t] > o[t - 1]
    )


def one_mon_new_high(o, h, l, c, t, prior_high) -> bool:
    """一文新値: 前の高値をほんの少し（0.5%以内）だけ上回って、押し戻されて陰線。"""
    return (
        np.isfinite(prior_high) and prior_high > 0
        and prior_high < h[t] <= prior_high * 1.005
        and c[t] < prior_high and bear(o, c, t)
    )
