"""フィボナッチ23.6%の枠。ネットにはつながない（日足は呼ぶ側が渡す）。

考え方は1つ: **大きく上げた株が、売られすぎまで下げて、止まった所を拾う（反発を取る）**。
最後の大きな上げの波の下値を0%・高値を100%にして、23.6%の線のあたりまで下げた銘柄を見る。数字は config.toml の [fib]。
2026-12-23 に組み直した（売られすぎの条件と「止まった」を足し、損切りを近くした。docs/rebuild_plan_2026-12-23.md）。

- 下値・高値: 終値のジグザグ（その時点の高値・安値から zigzag＝15% 戻したら向きが変わったとみなす）で、その日までの
  足だけで「最後の上げの波」を決める。高値が確定した後の下げ中は「最後の確定高値とその前の確定安値」、上げ中は
  「最後の確定安値とその後の最高値」。始めの向きが決まる前（最初の15%の動きの前）と、確定安値より前の高値は波にしない。
- ジグザグは直近 lookback 本（既定245本、日足1年分）だけで回す（本番と過去の当てはめを同じにするため）。
- 波: 高値 ÷ 下値 − 1 が min_swing（20%）以上。高値から max_high_age（120）本以内、下値から max_low_age（240）本以内。
- 位置 =（終値 − 下値）÷（高値 − 下値）
- 売られすぎ: 波の高値の日から今日までに、RSI（14日・Wilder 式）が一度は rsi_max（30）以下になった。3つの区分すべての条件。
- 来た（見張り）: 位置が level ± band（18.6〜28.6%）
- 来そう（見張り）: 位置がその上で near_level（38.2%）以下、かつ falling_days（5）本前の終値より下
- 止まった（買う目安を出す）: その波で初めて「来た」の帯に入った日（売られすぎかどうかは問わない）から stop_within（10）本以内で、
  その間の終値が下値を割っておらず、位置が near_level 以下の日に、終値が始値と前日の高値の両方を上回った。損益比が min_rr 以上。
- どの区分も、その波で条件がそろった最初の日だけ出す。
- 大商いの急落の直後（config の [plunge]）は外す。
- 売買の目安: IN = その日の終値、目標 = target_level（50%）の線、損切り = 初めて「来た」に入った日の stop_low_from（3）本前から
  今日までの安値 ×(1 − stop_below_low)
- 並べ方: 止まったは、下げの途中の RSI が低い順に max_list 銘柄。見張りは、来た → 来そう、23.6%に近い順に max_watch 銘柄。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG
from .indicators import after_plunge, column, wilder_rsi

DEFAULTS = {
    "mode": "off", "level": 0.236, "band": 0.05, "near_level": 0.382, "falling_days": 5, "zigzag": 0.15,
    "min_swing": 0.20, "max_high_age": 120, "max_low_age": 240, "max_list": 5, "max_watch": 5,
    "rsi_max": 30, "stop_within": 10, "stop_low_from": 3, "stop_below_low": 0.01, "target_level": 0.5,
    "min_rr": 1.5, "lookback": 245,
}
KITA, KISOU, TOMATTA = 1, 2, 3
KIND_NAMES = {KITA: "来た", KISOU: "来そう", TOMATTA: "止まった"}
FIELDS = ("Open", "High", "Low", "Close", "Volume")


def settings(overrides: dict | None = None) -> dict:
    s = {**DEFAULTS, **CFG.get("fib", {})}
    if overrides:
        s.update(overrides)
    return s


def bars(df: pd.DataFrame) -> pd.DataFrame:
    """判定に使う Open/High/Low/Close/Volume だけの表（終値の無い日は捨てる）。"""
    out = pd.DataFrame({k: column(df, k) for k in FIELDS})
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    return out[out["Close"] > 0]


def levels(low: float, high: float, price: float, stop_low: float, s: dict | None = None) -> dict:
    """売買の目安（円、四捨五入）。"""
    s = s or settings()
    entry = int(round(price))
    tp = int(round(low + s["target_level"] * (high - low)))
    sl = int(round(stop_low * (1 - s["stop_below_low"])))
    risk, reward = entry - sl, tp - entry
    return {"entry": entry, "tp": tp, "sl": sl, "rr": reward / risk if risk > 0 and reward > 0 else 0.0,
            "line236": int(round(low + s["level"] * (high - low)))}


def classify_all(o, h, l, c, v, s: dict | None = None) -> dict:
    """毎日の判定（その日までの足だけで決める）。引数は古い → 新しい。

    戻り値は配列の dict: low_i・high_i（波の下値・高値の位置。波が無ければ −1）、pos（位置）、
    kind（0: なし、1: 来た、2: 来そう、3: 止まった。どれも条件がそろった最初の日だけ）、
    zone（帯: 1 か 2。売られすぎかどうかや初めてかは問わない）、rsi（その日の RSI）、
    rsi_low（波の高値からその日までの RSI の一番低い値）、stop_low（止まったの損切りの元になる安値）。
    """
    s = s or settings()
    o, h, l, c, v = (np.asarray(x, dtype=float) for x in (o, h, l, c, v))
    n = len(c)
    r = float(s["zigzag"])
    lv, band, near = float(s["level"]), float(s["band"]), float(s["near_level"])
    fd, within, back = int(s["falling_days"]), int(s["stop_within"]), int(s["stop_low_from"])
    rsi = wilder_rsi(c)
    plunged = after_plunge(c, v)
    out = {"low_i": np.full(n, -1), "high_i": np.full(n, -1), "pos": np.full(n, np.nan),
           "kind": np.zeros(n, dtype=int), "zone": np.zeros(n, dtype=int), "rsi": rsi,
           "rsi_low": np.full(n, np.nan), "stop_low": np.full(n, np.nan)}
    if n == 0:
        return out
    cl, ol, hl = c.tolist(), o.tolist(), h.tolist()      # 1本ずつ見るので、配列よりリストのほうが速い
    state = 0                                  # 0: 向きがまだ決まらない、1: 上げ中、−1: 下げ中
    mx_v = mn_v = cl[0]
    mx_i = mn_i = 0
    up_low = hi_v = hi_i = -1                  # 上げ中: 確定安値と、その後の最高値
    dn_high = dn_low = lo_v = lo_i = -1        # 下げ中: 確定高値とその前の確定安値、確定高値の後の最安値
    arrived: dict = {}                         # 波 → 初めて「来た」の帯に入った日
    seen = set()                               # 出し終えた（波, 区分）
    for i in range(n):
        x = cl[i]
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
        lo, hi = cl[wl], cl[wh]
        if hi / lo - 1 < s["min_swing"] or i - wh > s["max_high_age"] or i - wl > s["max_low_age"]:
            continue
        p = (x - lo) / (hi - lo)
        out["low_i"][i], out["high_i"][i], out["pos"][i] = wl, wh, p
        wave = (wl, wh)
        if lv - band <= p <= lv + band:
            out["zone"][i] = KITA
            arrived.setdefault(wave, i)
        elif lv + band < p <= near and i >= fd and x < cl[i - fd]:
            out["zone"][i] = KISOU
        if p > near:
            continue
        low_rsi = rsi[wh:i + 1]
        low_rsi = low_rsi[np.isfinite(low_rsi)]
        if not len(low_rsi):
            continue
        out["rsi_low"][i] = low_rsi.min()
        if out["rsi_low"][i] > s["rsi_max"] or plunged[i]:
            continue
        # 止まった
        j = arrived.get(wave, -1)
        if (j >= 0 and i - j <= within and (wave, TOMATTA) not in seen
                and x > ol[i] and x > hl[i - 1] and c[j:i + 1].min() >= lo):
            stop_low = l[max(j - back, 0):i + 1].min()
            if levels(lo, hi, x, stop_low, s)["rr"] >= s["min_rr"]:
                out["kind"][i], out["stop_low"][i] = TOMATTA, stop_low
                seen.add((wave, TOMATTA))
                continue
        # 見張り
        k = int(out["zone"][i])
        if k and (wave, k) not in seen:
            out["kind"][i] = k
            seen.add((wave, k))
    return out


def signal(o, h, l, c, v, dates, s: dict | None = None) -> dict | None:
    """最後の日に出すかどうか。出すなら中身、出さないなら None。配列は直近 lookback 本（古い → 新しい）。"""
    s = s or settings()
    if len(c) < 2:
        return None
    res = classify_all(o, h, l, c, v, s)
    k = int(res["kind"][-1])
    if not k:
        return None
    wl, wh = int(res["low_i"][-1]), int(res["high_i"][-1])
    low, high, price = float(c[wl]), float(c[wh]), float(c[-1])
    out = {
        "kind": KIND_NAMES[k], "pos": float(res["pos"][-1]), "low": low, "high": high,
        "low_date": pd.Timestamp(dates[wl]).strftime("%Y-%m-%d"),
        "high_date": pd.Timestamp(dates[wh]).strftime("%Y-%m-%d"),
        "swing": high / low - 1, "price": int(round(price)),
        "rsi": float(res["rsi"][-1]), "rsi_low": float(res["rsi_low"][-1]),
        "line236": int(round(low + s["level"] * (high - low))),
    }
    if k == TOMATTA:
        out.update(levels(low, high, price, float(res["stop_low"][-1]), s))
    return out


def scan(df: pd.DataFrame, s: dict | None = None) -> dict | None:
    """日足の表の最後の日（日報の前の営業日）で signal を呼ぶ。"""
    s = s or settings()
    b = bars(df).tail(int(s["lookback"]))
    return signal(*(b[k].to_numpy() for k in FIELDS), b.index, s)


def rank_key(r: dict, s: dict) -> tuple:
    """並べ方: 止まったは売られた順（下げの途中の RSI が低い順）、見張りは 来た → 来そう で23.6%に近い順。"""
    if r["kind"] == KIND_NAMES[TOMATTA]:
        return (0, r["rsi_low"], r["ticker"])
    return (1 if r["kind"] == KIND_NAMES[KITA] else 2, abs(r["pos"] - s["level"]), r["ticker"])


def screen(daily: dict, s: dict | None = None) -> dict:
    """daily: 銘柄 → (名前, 業種, 日足)。戻り値: 買う目安を出す候補（止まった）、見張り（来た・来そう）と数。"""
    s = s or settings()
    rows = []
    for t, (name, sector, df) in daily.items():
        if df is None or len(df) == 0:
            continue
        sig = scan(df, s)
        if sig:
            rows.append({"ticker": t, "name": name, "sector": sector, **sig})
    rows.sort(key=lambda r: rank_key(r, s))
    n = {k: sum(1 for r in rows if r["kind"] == name) for k, name in KIND_NAMES.items()}
    stopped = [r for r in rows if r["kind"] == KIND_NAMES[TOMATTA]]
    watching = [r for r in rows if r["kind"] != KIND_NAMES[TOMATTA]]
    return {"candidates": stopped[:int(s["max_list"])], "watch": watching[:int(s["max_watch"])],
            "n": len(stopped), "n_watch": len(watching), "n_tomatta": n[TOMATTA], "n_kita": n[KITA],
            "n_kisou": n[KISOU], "n_checked": len(daily)}
