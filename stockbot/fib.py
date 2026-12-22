"""フィボナッチ23.6%の枠（来た・来そう）。ネットにはつながない（日足は呼ぶ側が渡す）。

最後の大きな上げの波の下値を0%・高値を100%にして、23.6%の線に「来た」「来そう」な銘柄を出す。数字は config.toml の [fib]。

- 下値・高値: 終値のジグザグ（その時点の高値・安値から zigzag＝15% 戻したら向きが変わったとみなす）で、その日までの
  足だけで「最後の上げの波」を決める。高値が確定した後の下げ中は「最後の確定高値とその前の確定安値」、上げ中は
  「最後の確定安値とその後の最高値」。始めの向きが決まる前（最初の15%の動きの前）と、確定安値より前の高値は波にしない。
- ジグザグは直近 lookback 本（既定245本、日足1年分）だけで回す（本番と過去の当てはめを同じにするため）。
- 波: 高値 ÷ 下値 − 1 が min_swing（20%）以上。高値から max_high_age（120）本以内、下値から max_low_age（240）本以内。
- 位置 =（終値 − 下値）÷（高値 − 下値）
- 来た: 位置が level ± band（0.186〜0.286）
- 来そう: 位置が level + band より上で near_level（0.382）以下、かつ falling_days（5）本前の終値より下
- その波（下値と高値の組）で初めて「来た」に入った日、初めて「来そう」に入った日だけ出す（first_only）
- 売買の目安（答え合わせ用）: IN目安 = 23.6%の線、目標 = target_level（50%）の線、損切り = 下値 × (1 − stop_below_low)
- 並べ方: 来た → 来そう、それぞれ位置が 0.236 に近い順（同じなら銘柄コード順）。最大 max_list 銘柄
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG

DEFAULTS = {
    "mode": "off", "level": 0.236, "band": 0.05, "near_level": 0.382, "falling_days": 5, "zigzag": 0.15,
    "min_swing": 0.20, "max_high_age": 120, "max_low_age": 240, "first_only": True, "max_list": 5,
    "target_level": 0.5, "stop_below_low": 0.01, "lookback": 245,
}
KITA, KISOU = 1, 2
KIND_NAMES = {KITA: "来た", KISOU: "来そう"}


def settings(overrides: dict | None = None) -> dict:
    s = {**DEFAULTS, **CFG.get("fib", {})}
    if overrides:
        s.update(overrides)
    return s


def classify_all(c: np.ndarray, s: dict | None = None) -> dict:
    """毎日の判定（その日までの足だけで決める）。c は終値（古い → 新しい）。

    戻り値は配列の dict: low_i・high_i（波の下値・高値の位置。波が無ければ −1）、pos（位置）、
    kind（0: なし、1: 来た、2: 来そう）、first（その波でその区分に初めて入った日か）。
    """
    s = s or settings()
    c = np.asarray(c, dtype=float)
    n = len(c)
    r = float(s["zigzag"])
    lv, band, near = float(s["level"]), float(s["band"]), float(s["near_level"])
    fd = int(s["falling_days"])
    low_i = np.full(n, -1)
    high_i = np.full(n, -1)
    pos = np.full(n, np.nan)
    kind = np.zeros(n, dtype=int)
    first = np.zeros(n, dtype=bool)
    if n == 0:
        return {"low_i": low_i, "high_i": high_i, "pos": pos, "kind": kind, "first": first}
    state = 0                                  # 0: 向きがまだ決まらない、1: 上げ中、−1: 下げ中
    mx_v = mn_v = c[0]
    mx_i = mn_i = 0
    up_low = hi_v = hi_i = -1                  # 上げ中: 確定安値と、その後の最高値
    dn_high = dn_low = lo_v = lo_i = -1        # 下げ中: 確定高値とその前の確定安値、確定高値の後の最安値
    seen = set()
    for i in range(n):
        x = c[i]
        if state == 0:
            if x > mx_v:
                mx_v, mx_i = x, i
            if x < mn_v:
                mn_v, mn_i = x, i
            if x >= mn_v * (1 + r):
                state, up_low, hi_v, hi_i = 1, mn_i, x, i
            elif x <= mx_v * (1 - r):
                state, dn_high, dn_low, lo_v, lo_i = -1, mx_i, -1, x, i
        elif state == 1:
            if x > hi_v:
                hi_v, hi_i = x, i
            elif x <= hi_v * (1 - r):
                state, dn_high, dn_low, lo_v, lo_i = -1, hi_i, up_low, x, i
        else:
            if x < lo_v:
                lo_v, lo_i = x, i
            elif x >= lo_v * (1 + r):
                state, up_low, hi_v, hi_i = 1, lo_i, x, i
        if state == 1:
            wl, wh = up_low, hi_i
        elif state == -1:
            wl, wh = dn_low, dn_high
        else:
            continue
        if wl < 0 or wh <= wl:
            continue
        lo, hi = c[wl], c[wh]
        if hi / lo - 1 < s["min_swing"] or i - wh > s["max_high_age"] or i - wl > s["max_low_age"]:
            continue
        p = (x - lo) / (hi - lo)
        low_i[i], high_i[i], pos[i] = wl, wh, p
        k = 0
        if lv - band <= p <= lv + band:
            k = KITA
        elif lv + band < p <= near and i >= fd and x < c[i - fd]:
            k = KISOU
        if k:
            kind[i] = k
            key = (wl, wh, k)
            first[i] = key not in seen
            seen.add(key)
    return {"low_i": low_i, "high_i": high_i, "pos": pos, "kind": kind, "first": first}


def levels(low: float, high: float, s: dict | None = None) -> dict:
    """売買の目安（円、四捨五入）。"""
    s = s or settings()
    span = high - low
    return {
        "entry": int(round(low + s["level"] * span)),
        "line382": int(round(low + s["near_level"] * span)),
        "tp": int(round(low + s["target_level"] * span)),
        "sl": int(round(low * (1 - s["stop_below_low"]))),
    }


def scan(close: pd.Series, s: dict | None = None) -> dict | None:
    """最後の日（日報の前の営業日）に出すかどうか。出すなら中身、出さないなら None。"""
    s = s or settings()
    c = pd.Series(close).astype(float).dropna()
    c = c[c > 0].tail(int(s["lookback"]))
    if len(c) < 2:
        return None
    arr = c.to_numpy()
    res = classify_all(arr, s)
    i = len(arr) - 1
    k = int(res["kind"][i])
    if not k or (s["first_only"] and not res["first"][i]):
        return None
    wl, wh = int(res["low_i"][i]), int(res["high_i"][i])
    low, high = float(arr[wl]), float(arr[wh])
    return {
        "kind": KIND_NAMES[k], "pos": float(res["pos"][i]), "low": low, "high": high,
        "low_date": pd.Timestamp(c.index[wl]).strftime("%Y-%m-%d"),
        "high_date": pd.Timestamp(c.index[wh]).strftime("%Y-%m-%d"),
        "swing": high / low - 1, "price": int(round(arr[i])), **levels(low, high, s),
    }


def rank_key(r: dict, s: dict) -> tuple:
    return (0 if r["kind"] == KIND_NAMES[KITA] else 1, abs(r["pos"] - s["level"]), r["ticker"])


def screen(daily: dict, s: dict | None = None) -> dict:
    """daily: 銘柄 → (名前, 業種, 日足)。戻り値: 出す候補（上から max_list）と数。"""
    s = s or settings()
    rows = []
    for t, (name, sector, df) in daily.items():
        if df is None or len(df) == 0:
            continue
        sig = scan(df["Close"], s)
        if sig:
            rows.append({"ticker": t, "name": name, "sector": sector, **sig})
    rows.sort(key=lambda r: rank_key(r, s))
    n_kita = sum(1 for r in rows if r["kind"] == KIND_NAMES[KITA])
    return {"candidates": rows[:int(s["max_list"])], "n": len(rows), "n_kita": n_kita, "n_kisou": len(rows) - n_kita,
            "n_checked": len(daily)}
