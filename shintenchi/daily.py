"""日足: 買いのサイン・売り抜けの形・底打ちの形。"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import candles as cd
from . import formations as fm
from .common import _ok, line_at, obv, ohlcv, sma, swing_points, true_range

MIN_DAYS = 80                # 日足の判定に最低限ほしい本数
GRANVILLE_SLOPE_DAYS = 5     # 移動平均線の向きを見る日数
G3_TOUCH = 0.015             # グランビル③: 安値が線の+1.5%以内まで来た
G3_MAX_ABOVE = 0.04          # グランビル③: 終値が線の+4%以内
SWING_K = 5                  # 山・谷（前後5本で一番高い/安い）
TL_TOUCH = 0.015             # トレンドラインに+1.5%以内まで近づいた
BB_DAYS = 25                 # ボリンジャーバンドの期間（真ん中が25日線）
ACC_DAYS = 60                # 買い集めの出来高を見る日数
ACC_RATIO = 1.4              # 上げた日の出来高合計 / 下げた日の出来高合計
SC_VOL = 3.0                 # セリングクライマックス: 出来高がふだんの何倍か
SC_DROP_FROM_MA25 = 0.85     # 25日線の85%以下まで売られた後
TOP_ZONE = 0.90              # 52週高値の90%以上を高値圏とみなす
ATR_EXPAND = 1.5             # 高値圏の値動きが1年の中央値の何倍で「荒い」か
TOP_RUNUP_DAILY = 0.60       # 同: 1年の安値から60%以上上げた後だけ（底練りからの放れは除く）
FAIL_DROP = 0.88             # 戻りが高値を抜けない: 高値から12%以上下げた後
SPIKE_RET = 0.07             # 高値後の急落→急伸: 1日で+7%以上
SPIKE_VOL = 2.0              # 同: 出来高がふだんの2倍以上
DIV_VOL = 0.70               # 出来高ダイバージェンス: 出来高が山の7割以下
RUNUP_10D = 0.20             # 急騰中の窓開け寄り: 10日で+20%以上
GAP_NEWS = 0.02              # 材料で高く始まった: 前日終値より2%以上高い寄り付き
NEWS_VOL = 1.8               # 同: 出来高がふだんの1.8倍以上
DORMANT = 0.6                # 枯れ草: 60日の出来高平均が1年の平均の6割以下
IGNITE = 4.0                 # 火がつく: その日の出来高が60日平均の4倍以上
PARABOLA_20D = 0.40          # 放物線: 20日で+40%以上、しかも加速
CRASH_DAY = -0.05            # 急落した日: 1日で−5%以下
OVERLAP_DAYS = 10            # 売りのサインの重なりを見る日数（S13）
OBV_DIV = 0.10               # OBV が60日の最高から値幅の10%以上下（S12）
PULLBACK_RISE = 0.40         # 上昇の中でいちばん大きな下げ: 120日の安値から40%以上上げたあと（S9）
PULLBACK_MIN_PRIOR = 0.03    # 同: 数える押しは3%以上
PULLBACK_RATIO = 1.2         # 同: それまでの最大の押しの1.2倍以上
PULLBACK_MIN_NOW = 0.08      # 同: しかも8%以上


def daily_frame(d_raw: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    d = ohlcv(d_raw)
    if d is None or len(d) < MIN_DAYS:
        return None
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    d["ma5"] = sma(c, 5)      # 本人のチャートの表示: 5・25・50日線（C3）
    d["ma25"] = sma(c, 25)
    d["ma50"] = sma(c, 50)
    std = c.rolling(BB_DAYS, min_periods=BB_DAYS).std(ddof=0)
    d["bb_low"] = d["ma25"] - 2.0 * std
    d["bb_up"] = d["ma25"] + 2.0 * std
    d["bb_width"] = (d["bb_up"] - d["bb_low"]) / d["ma25"]
    d["obv"] = obv(c, v)
    d["obv_ma20"] = sma(d["obv"], 20)
    d["vol20"] = sma(v, 20)
    tr = true_range(h, l, c)
    d["atr20"] = sma(tr, 20)
    d["atr20_pct"] = d["atr20"] / c
    return d


def _arr(d: pd.DataFrame):
    return (d["Open"].to_numpy(float), d["High"].to_numpy(float), d["Low"].to_numpy(float),
            d["Close"].to_numpy(float), d["Volume"].to_numpy(float))


# ==========================================
# 買いのサイン
# ==========================================

def granville(d: pd.DataFrame) -> Dict[str, dict]:
    """グランビルの買い（B7）。①は50日線、②③は25日線、50日線でのリバウンドも③と同じ扱い。"""
    out: Dict[str, dict] = {}
    c = d["Close"].to_numpy(float)
    lo = d["Low"].to_numpy(float)
    m25 = d["ma25"].to_numpy(float)
    m50 = d["ma50"].to_numpy(float)
    n = len(d)
    k = GRANVILLE_SLOPE_DAYS

    # ① 下げていた50日線が横ばい・上向きに変わり、株価が上に抜けた（ここ5日以内）
    if n >= 50 + 41 and _ok(m50[-1], m50[-6], m50[-21], m50[-41]):
        was_falling = m50[-21] < m50[-41]
        now_flat_up = m50[-1] >= m50[-6] * 0.999
        crossed = c[-1] > m50[-1] and np.nanmin(c[-6:-1] - m50[-6:-1]) <= 0
        if was_falling and now_flat_up and crossed:
            out["g1"] = {"line": float(m50[-1])}

    def bounce(ma) -> bool:
        return (
            np.nanmin(lo[-3:] - ma[-3:] * (1.0 + G3_TOUCH)) <= 0
            and np.nanmin(c[-5:] - ma[-5:]) >= 0
            and c[-1] > c[-2]
            and c[-1] <= ma[-1] * (1.0 + G3_MAX_ABOVE)
        )

    if _ok(m25[-1], m25[-1 - k], m50[-1]) and m25[-1] > m25[-1 - k] and c[-1] > m50[-1]:
        # ② 上向きの25日線を一時割れて、また上に戻した
        if np.nanmin(c[-6:-1] - m25[-6:-1]) < 0 and c[-1] > m25[-1]:
            out["g2"] = {"line": float(m25[-1])}
        # ③ 上向きの25日線まで下げたが割らずに反発（今日は前日より高く引けた）
        elif bounce(m25):
            out["g3"] = {"line": float(m25[-1])}
    # 50日線（米国勢がよく見る線）でのリバウンド
    if _ok(m50[-1], m50[-1 - k]) and m50[-1] > m50[-1 - k] and "g3" not in out and "g2" not in out:
        if bounce(m50):
            out["g3_50"] = {"line": float(m50[-1])}
    return out


def trendlines(d: pd.DataFrame) -> Dict[str, dict]:
    """上昇トレンドライン（チャネルの下限）での反発・割れ込みと、下降トレンドラインの上抜け（直近120日）。"""
    out: Dict[str, dict] = {}
    seg = d.iloc[-120:]
    o = seg["Open"].to_numpy(float)
    h = seg["High"].to_numpy(float)
    lo = seg["Low"].to_numpy(float)
    c = seg["Close"].to_numpy(float)
    v = seg["Volume"].to_numpy(float)
    vol20 = seg["vol20"].to_numpy(float)
    n = len(seg)
    highs, lows = swing_points(h, lo, SWING_K)
    t = n - 1

    # 上昇トレンドライン: 切り上がる直近2つの谷を結ぶ
    if len(lows) >= 2:
        p, q = lows[-2], lows[-1]
        if q[1] > p[1] and q[0] > p[0]:
            line_now = line_at(p, q, t)
            idx = np.arange(q[0] + 1, t)
            lines_between = np.array([line_at(p, q, i) for i in idx])
            between = c[q[0] + 1:t]
            unbroken = len(between) == 0 or np.all(between >= lines_between * 0.98)
            slope = (q[1] - p[1]) / (q[0] - p[0])
            not_steep = slope / q[1] <= 0.005
            if unbroken and not_steep and line_now > 0:
                touched = lo[t] <= line_now * (1.0 + TL_TOUCH) and c[t] >= line_now
                bullish = c[t] >= o[t] or c[t] > c[t - 1]
                if touched and bullish:
                    top = fm.channel_top(h, lows, highs, t)
                    out["tl"] = {"line": float(line_now), "swing_low": float(q[1]),
                                 "channel_top": float(top) if np.isfinite(top) else float("nan")}
                elif c[t] < line_now * 0.98 and c[t - 1] >= line_at(p, q, t - 1) * 0.98:
                    out["tl_broken"] = {"line": float(line_now)}

    # 下降トレンドライン: 切り下がる直近2つの山を結び、今日の終値で上抜け
    if len(highs) >= 2:
        p, q = highs[-2], highs[-1]
        if q[1] < p[1] and q[0] > p[0]:
            line_now = line_at(p, q, t)
            line_prev = line_at(p, q, t - 1)
            idx = np.arange(q[0] + 1, t)
            lines_between = np.array([line_at(p, q, i) for i in idx])
            between = c[q[0] + 1:t]
            respected = len(between) == 0 or np.all(between <= lines_between * 1.005)
            broke = c[t] > line_now * 1.005 and c[t - 1] <= line_prev
            vol_ok = np.isfinite(vol20[t - 1]) and v[t] >= vol20[t - 1] * 1.2
            if respected and broke and vol_ok and line_now > 0:
                recent_low = float(lo[q[0]:t + 1].min())
                out["tl_break"] = {"line": float(line_now), "swing_high": float(p[1]), "swing_low": recent_low}
    return out


def obv_bollinger(d: pd.DataFrame) -> Optional[dict]:
    """株価はボリンジャーの−2σ近くまで売られたのに、OBV は上向き（資金が抜けていない）。"""
    c = d["Close"].to_numpy(float)
    bbl = d["bb_low"].to_numpy(float)
    ob = d["obv"].to_numpy(float)
    obm = d["obv_ma20"].to_numpy(float)
    if not _ok(bbl[-1], bbl[-2], obm[-1], ob[-11]):
        return None
    near_low = c[-1] <= bbl[-1] * 1.01 or c[-2] <= bbl[-2] * 1.01
    obv_up = ob[-1] > obm[-1] and ob[-1] > ob[-11]
    if near_low and obv_up:
        return {"bb_low": float(bbl[-1])}
    return None


def bb_squeeze_breakout(d: pd.DataFrame) -> Optional[dict]:
    """ボリンジャーバンドが半年で一番細くなった直後に、出来高を伴って上に放れた。"""
    c = d["Close"].to_numpy(float)
    v = d["Volume"].to_numpy(float)
    width = d["bb_width"].to_numpy(float)
    up = d["bb_up"].to_numpy(float)
    vol20 = d["vol20"].to_numpy(float)
    if len(c) < 130 or not _ok(width[-1], up[-1], vol20[-2]):
        return None
    w120 = width[-130:-10]
    if not np.isfinite(np.nanmin(w120)):
        return None
    squeezed = np.nanmin(width[-10:-1]) <= np.nanmin(w120) * 1.1   # 半年で一番細い水準のあたり
    broke = c[-1] > up[-1] and c[-2] <= up[-2]
    if squeezed and broke and v[-1] >= vol20[-2] * 1.5:
        return {"ma25": float(d["ma25"].iloc[-1]), "band": float(up[-1] - d["ma25"].iloc[-1])}
    return None


def accumulation(d: pd.DataFrame) -> dict:
    """上がる日に出来高が増え、下がる日に減る（買い集め）と、OBV の先行高値更新。"""
    seg = d.iloc[-ACC_DAYS:]
    c = seg["Close"]
    v = seg["Volume"]
    chg = c.diff()
    up = float(v[chg > 0].sum())
    down = float(v[chg < 0].sum())
    ratio = up / down if down > 0 else float("nan")
    ob = seg["obv"]
    obv_lead = bool(
        len(ob) == ACC_DAYS
        and ob.iloc[-1] >= ob.max() * 0.999
        and c.iloc[-1] <= c.max() * 0.97
    )
    return {"ratio": ratio, "ok": bool(np.isfinite(ratio) and ratio >= ACC_RATIO), "obv_lead": obv_lead}


def dormant_ignition(d: pd.DataFrame) -> Optional[dict]:
    """枯れ草に火がつく: 何か月も商いが細っていた銘柄に、久しぶりの大商いで陽線・20日高値。"""
    o, h, l, c, v = _arr(d)
    if len(v) < 200:
        return None
    vol60 = float(np.mean(v[-61:-1]))
    vol_long = float(np.mean(v[:-61]))
    if vol_long <= 0 or vol60 <= 0:
        return None
    if vol60 <= vol_long * DORMANT and v[-1] >= vol60 * IGNITE and c[-1] > o[-1] and c[-1] >= np.max(c[-20:]):
        return {"low5": float(np.min(l[-5:])), "vol_mult": float(v[-1] / vol60)}
    return None


def candle_buys(d: pd.DataFrame) -> Dict[str, dict]:
    """日足の買いの足: 上放れ並び赤（上昇の途中で）。"""
    out: Dict[str, dict] = {}
    o, h, l, c, v = _arr(d)
    m25 = d["ma25"].to_numpy(float)
    t = len(c) - 1
    if _ok(m25[t]) and c[t] > m25[t] and cd.gap_up_white_pair(o, h, l, c, t):
        out["gap_white"] = {"gap_top": float(h[t - 2])}
    return out


HALF_MIN_RISE = 0.25         # 半値押し: 押す前に25%以上上げていた
HALF_BAND = 0.08             # 上げ幅の半分 ±8%（42〜58%押し）で下げ止まった


def half_retrace(d: pd.DataFrame) -> Optional[dict]:
    """半値押し: 大きく上げた後、上げ幅の半分くらいまで押して、陽線で前日の高値を超えた（下げ止まり）。"""
    o, h, l, c, v = _arr(d)
    n = len(c)
    t = n - 1
    if n < 120:
        return None
    ih = int(np.nanargmax(h[-120:])) + n - 120
    if not 5 <= t - ih <= 60:
        return None
    H = float(h[ih])
    start = max(0, ih - 120)
    if ih - start < 10:
        return None
    il = int(np.nanargmin(l[start:ih])) + start
    L0 = float(l[il])
    rise = H - L0
    if not (L0 > 0 and rise / L0 >= HALF_MIN_RISE):
        return None
    ip = int(np.nanargmin(l[ih + 1:])) + ih + 1
    Lp = float(l[ip])
    half = H - 0.5 * rise
    if not (half - HALF_BAND * rise <= Lp <= half + HALF_BAND * rise):
        return None
    if t - ip > 5 or not (c[t] > o[t] and c[t] > h[t - 1]):
        return None
    return {"half": half, "low": Lp, "high": H, "start": L0}


def formation_buys(d: pd.DataFrame, f: Dict[str, dict]) -> Dict[str, dict]:
    """形から出る買い: 逆三尊・2番底のネックライン上抜け、三角保ち合い・下降ウェッジの上放れ、上昇三角形。"""
    out: Dict[str, dict] = {}
    for key in ("inv_hs", "double_bottom", "triangle_up", "falling_wedge_up", "asc_triangle_up",
                "asc_triangle_support"):
        if key in f:
            out[key] = f[key]
    return out


# ==========================================
# 底打ちの形（右側のピンポイント）
# ==========================================

def bottom_signals(d: pd.DataFrame) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    o, h, lo, c, v = _arr(d)
    m25 = d["ma25"].to_numpy(float)
    m50 = d["ma50"].to_numpy(float)
    atr = d["atr20"].to_numpy(float)
    vol20 = d["vol20"].to_numpy(float)
    n = len(d)
    t = n - 1

    # セリングクライマックス: 大きく売られた後、ふだんの3倍以上の出来高で長い下ヒゲ
    for i in range(n - 3, n):
        prior = v[max(0, i - 20):i]
        if len(prior) < 10 or prior.mean() <= 0 or not _ok(m25[i]):
            continue
        rng = h[i] - lo[i]
        if rng <= 0:
            continue
        sold_off = c[i - 1] <= m25[i - 1] * SC_DROP_FROM_MA25 or c[i] / c[max(0, i - 20)] - 1.0 <= -0.20
        big_vol = v[i] >= prior.mean() * SC_VOL
        lower_wick = (min(o[i], c[i]) - lo[i]) / rng >= 0.5
        holding = c[-1] >= c[i]
        if sold_off and big_vol and lower_wick and holding:
            out["selling_climax"] = {"low": float(lo[i])}
            break

    # アイランドリバーサル（底）: 窓を開けて下げ、数日後に窓を開けて上げた（ここ2日以内）
    for j in (n - 1, n - 2):
        for i in range(j - 1, max(j - 7, 1), -1):
            if not h[i] < lo[i - 1]:
                continue
            island_hi = h[i:j].max()
            if lo[j] > island_hi and _ok(m25[i - 1]) and c[i - 1] <= m25[i - 1] * 0.95:
                out["island_bottom"] = {"low": float(lo[i:j].min())}
            break
        if "island_bottom" in out:
            break

    # 急落の後の出来高を伴うたすき線（目先リバウンドが多い）
    if t >= 11 and _ok(vol20[t - 1]):
        crash = c[t - 1] / c[t - 6] - 1.0 <= -0.08 or c[t - 1] / c[t - 11] - 1.0 <= -0.12
        if crash and cd.bullish_tasuki(o, h, lo, c, t) and v[t] >= vol20[t - 1] * 1.5:
            out["tasuki"] = {"low": float(min(lo[t - 1], lo[t]))}

    # 長く下げてきた銘柄の大陽線
    hi52 = float(np.nanmax(h[-245:]))
    if t >= 60 and _ok(m50[t], m50[t - 20], atr[t], vol20[t - 1]):
        long_down = c[t - 1] <= hi52 * 0.75 and m50[t] < m50[t - 20]
        if long_down and c[t] > o[t] and (c[t] - o[t]) >= 2.0 * atr[t] and v[t] >= vol20[t - 1] * 2.0:
            out["big_bull"] = {"low": float(lo[t])}

    # 明けの明星（下げた後）
    if t >= 4 and _ok(m25[t - 3], atr[t]) and c[t - 3] <= m25[t - 3] * 0.95:
        if cd.morning_star(o, h, lo, c, t, atr[t]):
            out["morning_star"] = {"low": float(min(lo[t - 2:t + 1]))}
    return out


# ==========================================
# 売り抜けの形（右側）
# ==========================================

def danger_signals(d: pd.DataFrame, f: Optional[Dict[str, dict]] = None,
                   tl: Optional[Dict[str, dict]] = None) -> List[str]:
    """売り抜けの形。当てはまるものを短い言葉で返す。f は formations.detect の結果、tl は trendlines の結果。"""
    found: List[str] = []
    o, h, lo, c, v = _arr(d)
    vol20 = d["vol20"].to_numpy(float)
    atrp = d["atr20_pct"].to_numpy(float)
    atr = d["atr20"].to_numpy(float)
    m25 = d["ma25"].to_numpy(float)
    n = len(d)
    hi52 = float(np.nanmax(h[-245:]))
    t = n - 1

    # 大きく上げた後の高値圏で値動きが荒い（激しい上下動は相場の終わり）
    med = float(np.nanmedian(atrp[-245:]))
    lo52 = float(np.nanmin(lo[-245:]))
    extended = lo52 > 0 and c[t] / lo52 - 1.0 >= TOP_RUNUP_DAILY
    if extended and c[t] >= hi52 * TOP_ZONE and np.isfinite(atrp[t]) and med > 0 and atrp[t] >= med * ATR_EXPAND:
        found.append("高値圏で値動きが荒い")

    # 戻りが高値を抜けない（52週高値圏で付けた60日高値から12%以上下げ、半値以上戻したが届かない）
    seg_h = h[-60:]
    ih = int(np.nanargmax(seg_h))
    H = float(seg_h[ih])
    if ih <= len(seg_h) - 11 and H >= hi52 * 0.97:
        after_lo = lo[-60:][ih + 1:]
        if len(after_lo):
            il = int(np.nanargmin(after_lo)) + ih + 1
            L = float(lo[-60:][il])
            if L <= H * FAIL_DROP and il < len(seg_h) - 1:
                R = float(np.nanmax(h[-60:][il + 1:]))
                if R >= L + 0.5 * (H - L) and R < H and c[t] < H * 0.98 and c[t] <= R * 0.97:
                    found.append("戻りが高値を抜けない")   # 戻りの高値からも下げ始めた

    # 高値後に急落し、材料で急伸（ここ3日）。反発に乗らず持ち越さない
    ih25 = int(np.nanargmax(h[-25:])) + (n - 25)
    if ih25 < t:
        dip = float(np.nanmin(lo[ih25:t + 1]))
        if dip <= h[ih25] * 0.85:
            for i in range(t - 2, t + 1):
                if i > ih25 and c[i] / c[i - 1] - 1.0 >= SPIKE_RET and np.isfinite(vol20[i - 1]) and v[i] >= vol20[i - 1] * SPIKE_VOL:
                    found.append("高値後の急落からの急伸")
                    break

    # 二次曲線: 高値を更新しているのに、上げ幅が縮み出来高も減っている
    if t >= 80 and c[t] >= np.nanmax(c[-60:]) * 0.98:
        peak_vol = float(np.nanmax(vol20[-60:-10]))
        roc_now = c[t] / c[t - 20] - 1.0
        roc_prev = c[t - 20] / c[t - 40] - 1.0
        if np.isfinite(vol20[t]) and peak_vol > 0 and vol20[t] <= peak_vol * DIV_VOL and roc_prev > 0 and roc_now < roc_prev * 0.6:
            found.append("上げ幅が縮み出来高も減少")

    # 高値圏で材料が出て高く始まったのに陰線（材料出尽くし）
    if (t >= 1 and np.isfinite(vol20[t - 1]) and o[t] >= c[t - 1] * (1 + GAP_NEWS) and c[t] < o[t]
            and h[t] >= hi52 * 0.97 and v[t] >= vol20[t - 1] * NEWS_VOL):
        found.append("高値圏で高く始まって陰線（材料出尽くし）")

    # 天井の足（S11）と、10日のあいだの重なり（S13）
    found.extend(_candle_tops(o, h, lo, c, v, vol20, m25, atr, t))
    seen: List[str] = []
    for i in range(max(60, t - OVERLAP_DAYS + 1), t + 1):
        for name in _candle_tops(o, h, lo, c, v, vol20, m25, atr, i):
            if name not in seen:
                seen.append(name)
    if len(seen) >= 2:
        found.append(f"売りのサインが重なっている（{OVERLAP_DAYS}日で{len(seen)}種類）")
    # 窓を開けて下落（下離れ）と、下放れ並び黒（S5）
    h60 = float(np.nanmax(h[-60:]))
    for i in range(t - 2, t + 1):
        if h[i] < lo[i - 1] and lo[i - 1] >= h60 * 0.93 and c[t] < o[t]:
            found.append("窓を開けて下落（下離れ）")
            break
    if t >= 3 and np.nanmax(h[t - 3:t + 1]) >= h60 * 0.93 and cd.gap_down_black_pair(o, h, lo, c, t):
        found.append("下放れ並び黒（次の窓開けの下げで確定）")
    elif t >= 4 and any(cd.gap_down_black_pair(o, h, lo, c, i) for i in (t - 1, t - 2)) and h[t] < lo[t - 1]:
        found.append("下放れ並び黒の後にさらに窓を開けて下げた（確定）")

    # 急騰中に窓を開けて寄り付いた
    if t >= 10 and c[t - 1] / c[t - 11] - 1.0 >= RUNUP_10D and o[t] >= h[t - 1] * 1.02:
        found.append("急騰中の窓開け寄り")

    # 放物線: 20日で+40%以上、しかも後半ほど速く上がり、25日線から大きく離れた
    if t >= 20 and _ok(m25[t]):
        r10, r10p = c[t] / c[t - 10] - 1.0, c[t - 10] / c[t - 20] - 1.0
        if c[t] / c[t - 20] - 1.0 >= PARABOLA_20D and r10 > r10p > 0 and c[t] >= m25[t] * 1.25:
            found.append("放物線の急騰（急落もしやすい）")

    # 出来高のピーク: 半年で一番の大商いを高値圏で付け、その後は上に行けていない
    iv = int(np.nanargmax(v[-120:])) + (n - 120) if n >= 120 else -1
    if iv >= 0 and t - 15 <= iv < t and h[iv] >= hi52 * 0.97 and np.nanmax(h[iv + 1:t + 1]) <= h[iv] * 1.01 and c[t] < h[iv]:
        found.append("高値圏で出来高のピーク（天井・2番天井になりやすい）")

    # 急落した日の安値を割り込んだ（ここ30日の、1日で−5%以下の日）
    for i in range(t - 1, max(t - 20, 1), -1):
        if c[i] / c[i - 1] - 1.0 <= CRASH_DAY:
            if c[t] < lo[i] * 0.99 and c[t - 1] >= lo[i]:
                found.append("急落した日の安値を割り込んだ")
            break

    # 上昇の中でいちばん大きな下げ（本人の相場の一生の図: 天井の目印。S9）
    if _largest_pullback(h, lo, c, hi52):
        found.append("上昇の中でいちばん大きな下げ（天井の目印）")

    # 高値圏でボリンジャーバンドの収束から下に放れた（S10）
    bbl = d["bb_low"].to_numpy(float)
    width = d["bb_width"].to_numpy(float)
    if n >= 130 and _ok(bbl[t], bbl[t - 1], width[t], vol20[t - 1]) and np.nanmax(h[-20:]) >= hi52 * TOP_ZONE:
        w_ref = width[-130:-10]
        if np.isfinite(np.nanmin(w_ref)) and np.nanmin(width[-10:-1]) <= np.nanmin(w_ref) * 1.1:
            if c[t] < bbl[t] and c[t - 1] >= bbl[t - 1] and v[t] >= vol20[t - 1] * 1.5:
                found.append("高値圏でボリンジャーの収束から下放れ")

    # 高値を更新したのに OBV が届かない（S12）
    ob = d["obv"].to_numpy(float)
    if t >= 60 and c[t] >= np.nanmax(c[t - 59:t]) and c[t] >= hi52 * 0.97:
        ob_seg = ob[t - 59:t]
        rng = float(np.nanmax(ob_seg) - np.nanmin(ob_seg))
        if rng > 0 and ob[t] < float(np.nanmax(ob_seg)) - rng * OBV_DIV:
            found.append("高値を更新してもOBVが届かない")

    # トレンドラインと形
    if tl and "tl_broken" in tl:
        found.append("上昇トレンドラインを割った")
    f = f or {}
    if "hs_top" in f:
        found.append("三尊（ヘッドアンドショルダーズ）のネックライン割れ")
    if "triple_top" in f:
        found.append("トリプルトップのネックライン割れ")
    if "double_top" in f:
        found.append("2番天井からネックライン割れ")
    if "rising_wedge_down" in f:
        found.append("上昇ウェッジを下に抜けた")
    if "triangle_down" in f:
        found.append("三角保ち合いを下に抜けた")
    if "broadening" in f:
        found.append("ブロードニング（高値圏で振れ幅が広がる）")
    if "diamond_down" in f:
        found.append("ダイヤモンド（高値圏）を下に抜けた")
    return found


def _candle_tops(o, h, lo, c, v, vol20, m25, atr, t: int) -> List[str]:
    """t 本目の足が、その時点の高値圏で出た天井の足か（S11）。"""
    out: List[str] = []
    if t < 60:
        return out
    unit = atr[t] if np.isfinite(atr[t]) else float("nan")
    h60 = float(np.nanmax(h[t - 59:t + 1]))
    hi52 = float(np.nanmax(h[max(0, t - 244):t + 1]))
    if h[t] >= h60 * 0.98 and _ok(m25[t]) and c[t] >= m25[t] * 1.05 and cd.hanging_man(o, h, lo, c, t):
        out.append("首つり線")
    if h[t - 1] >= h60 * 0.98 and cd.bearish_engulfing(o, h, lo, c, t, unit) and abs(c[t] - o[t]) >= c[t] * 0.015:
        out.append("陰の包み足")
    if h[t - 1] >= hi52 * 0.97 and cd.bearish_harami(o, h, lo, c, t, unit):
        out.append("最高値圏のはらみ足")
    if max(h[t - 1], h[t - 2]) >= hi52 * 0.97 and cd.evening_star(o, h, lo, c, t, unit):
        out.append("宵の明星")
    if h[t - 1] >= hi52 * 0.97 and cd.dark_cloud(o, h, lo, c, t, unit):
        out.append("かぶせ線")
    if h[t - 1] >= hi52 * 0.97 and cd.bearish_meeting(o, h, lo, c, t, unit):
        out.append("出会い線（陰）")
    if h[t - 2] >= h60 * 0.97 and cd.three_black_crows(o, h, lo, c, t, unit):
        out.append("高値圏からの黒三兵")
    if (np.isfinite(vol20[t - 1]) and h[t] >= hi52 * 0.995 and (h[t] - lo[t]) >= unit
            and cd.upper_shadow(o, h, c, t) >= (h[t] - lo[t]) * 0.5 and v[t] >= vol20[t - 1] * 2.0):
        out.append("最高値で出来高を伴う上ひげ")
    prior_high = float(np.nanmax(h[t - 60:t]))
    if prior_high >= float(np.nanmax(h[max(0, t - 245):t])) * 0.999 and cd.one_mon_new_high(o, h, lo, c, t, prior_high):
        out.append("一文新値（わずかな高値更新で失速）")
    if _ok(m25[t]) and c[t] <= h60 * 0.9 and c[t] < m25[t] and cd.on_neck(o, h, lo, c, t, unit):
        out.append("天井から下げた後のあて首線")
    return out


def _largest_pullback(h: np.ndarray, lo: np.ndarray, c: np.ndarray, hi52: float) -> bool:
    """上昇の途中の押し（高値の更新から次の高値の更新まで）の中で、いまの下げがいちばん大きいか（S9）。

    120日の安値から40%以上上げ、その高値が52週高値の97%以上。それまでの押しが2回以上（3%以上）あり、
    いまの下げがその最大の1.2倍以上で8%以上。今日はじめてその大きさになった。"""
    n = len(c)
    if n < 130:
        return False
    s = n - 120
    i0 = s + int(np.nanargmin(lo[s:]))
    if i0 >= n - 10:
        return False
    peak, peak_i, depth = h[i0], i0, 0.0
    episodes: List[float] = []
    for i in range(i0 + 1, n):
        if h[i] > peak:
            if depth >= PULLBACK_MIN_PRIOR:
                episodes.append(depth)
            peak, peak_i, depth = h[i], i, 0.0
        else:
            depth = max(depth, 1.0 - lo[i] / peak)
    if peak_i >= n - 1 or peak < lo[i0] * (1.0 + PULLBACK_RISE) or peak < hi52 * 0.97 or len(episodes) < 2:
        return False
    biggest = max(episodes)
    need = max(biggest * PULLBACK_RATIO, PULLBACK_MIN_NOW)
    before = max([1.0 - lo[i] / peak for i in range(peak_i + 1, n - 1)], default=0.0)
    return depth >= need and before < need


def formations(d: pd.DataFrame) -> Dict[str, dict]:
    o, h, l, c, v = _arr(d)
    vol20 = d["vol20"].to_numpy(float)
    hi52 = float(np.nanmax(h[-245:]))
    lo52 = float(np.nanmin(l[-245:]))
    return fm.detect(h, l, c, v, vol20, k=SWING_K, window=160, top_ref=hi52, bottom_ref=lo52)
