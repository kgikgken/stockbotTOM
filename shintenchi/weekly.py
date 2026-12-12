"""週足: 相場の一生の局面と、長い足のサイン。

本人の口癖は「長い足を見ろ」（日足より週足、週足より月足）。
- 何年も抜けなかった高値・レンジを抜けるとき、大相場が始まる
- 抜けた高値は次に支えになる（抵抗線が支持線に変わる）
- ラウンドボトム（ソーサーボトム）にプラットフォームが付いた形が一番好き
- 下値が切り上がり、抜けなかった高値を抜けてくる（上昇三角形）
- 包み足・はらみ足・宵の明星・かぶせ・毛抜き・黒三兵は、週足で出るとより強い
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from . import candles as cd
from . import formations as fm
from .common import _f, _ok, line_at, ohlcv, sma, swing_points, true_range

MIN_WEEKS = 60               # 局面を判定するのに最低限ほしい週足の本数（約1年強）
RANGE_WEEKS = 156            # 「どの高さにいるか」を測る期間（3年）
FRESH_WEEKS = 4              # この週数以内に抜けたものを「抜けたばかり」とみなす
RETEST_WEEKS = 13            # 抜けた高値まで押してきたかを見る期間（約3か月）
MIN_YEARS_SINCE = 1.0        # 長期高値ブレイク: 何年ぶりの高値ならよしとするか
LEVEL_MIN_WEEKS = 43         # 同: 抜けた高値が何週（約10か月）抜けずにいたか
MAX_EXTENSION = 1.12         # 抜けた水準から何倍まで離れても「まだ買える範囲」か
BASE_WEEKS = (156, 104, 78, 52, 39, 26)   # 底練りの長さの候補（長い順。B3）
BASE_MAX_RANGE_LONG = 0.30   # 1年以上の底練り: 高値/安値−1 の上限
BASE_MAX_RANGE_SHORT = 0.25  # 1年未満の底練り
BASE_MAX_POS = 0.50          # 底練りの中心が5年の値幅の下半分にあること
VOL_CONFIRM = 1.3            # 抜けた週の出来高 / それまでの平均（週足）
TOP_NEAR = 0.75              # 3年高値の75%以上にいれば高値圏とみなす（週足）
TOP_VOL_RATIO = 1.4          # 高値圏の「値動きが荒い」: 直近の値幅 / いつもの値幅
TOP_RUNUP = 0.80             # 3年の安値から80%以上上げていたら「上げきった後」
SAUCER_DEPTH = (0.15, 0.60)  # ラウンドボトムの深さ（左の縁からの下げ幅）
PLATFORM_WEEKS = (3, 10)     # プラットフォームの長さ
SAUCER_FLAT_ZONE = 0.35       # お椀の底: 底から深さの35%以内を「底のあたり」とみなし、
SAUCER_FLAT_SHARE = 0.45      # そこにいた週が45%以上（V字の急な底は外す）
PLATFORM_RANGE = 0.12        # プラットフォームの値幅の上限
MA_MID = 25                  # 週足の中期線（本人のチャートの表示: 5・25・50本。C3）
MA_LONG = 50                 # 週足の長期線
TLW_TOUCH = 0.02             # 週足のトレンドライン: 線の+2%以内まで押した（B6）
TLW_MAX_SLOPE = 0.02         # 同: 1週に2%を超える急角度の線は使わない
ROUND_TOP_WEEKS = (104, 78, 52, 39, 26)   # ラウンドトップの長さの候補（S10）
MONTH_WINDOW = 36            # 月足の高値圏・安値圏を測る期間（3年）
MIN_MONTHS = 24              # 月足の判定に最低限ほしい本数


def _clean(w_raw: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    w = ohlcv(w_raw) if w_raw is not None else None
    # 週の初めに出る、まだ取引のない仮の足（出来高0・値幅0）は落とす
    if w is not None and len(w) and w["Volume"].iloc[-1] == 0 and w["High"].iloc[-1] == w["Low"].iloc[-1]:
        w = w.iloc[:-1]
    return w


def long_high_breakout(w: pd.DataFrame) -> Optional[dict]:
    """長いあいだ抜けなかった高値を、ここ FRESH_WEEKS 週で抜けたか。

    - 何年ぶりか: 今の終値以上の高値を最後に付けたのが何週前か
    - 抜けた水準: その時から FRESH_WEEKS 週前までの一番高い高値
    - 水準が抜けなかった期間: その高値を付けてから抜けるまで（LEVEL_MIN_WEEKS 週以上）
      上げ続けて毎週のように高値を更新しているだけの銘柄は、ここで外れる
    """
    n = len(w)
    if n < 56 + FRESH_WEEKS:
        return None
    c = w["Close"].to_numpy(float)
    h = w["High"].to_numpy(float)
    l = w["Low"].to_numpy(float)
    v = w["Volume"].to_numpy(float)
    last = c[-1]
    cut = n - FRESH_WEEKS               # これより前を「抜ける前」とみなす
    hist = h[:cut]
    above = np.where(hist >= last)[0]
    if len(above):
        first = int(above[-1]) + 1
        weeks_since = (n - 1) - int(above[-1])
        beyond = False
    else:
        first = 0
        weeks_since = n - 1
        beyond = True
    span = h[first:cut]
    if len(span) == 0 or weeks_since < 52 * MIN_YEARS_SINCE:
        return None
    i_level = first + int(np.argmax(span))
    level = float(h[i_level])
    level_weeks = cut - i_level
    if level_weeks < LEVEL_MIN_WEEKS:
        return None
    if not (last > level and c[cut - 1] <= level):
        return None
    if last > level * MAX_EXTENSION:
        return None
    # 抜ける前の半年の高値から25%超も上: 一気に上げすぎで、もう追いかけない
    if last > float(h[max(0, cut - 26):cut].max()) * 1.25:
        return None
    base_low = float(l[max(0, cut - 26):cut].min())
    prev_v = v[max(0, cut - 26):cut].mean()
    vol_ratio = float(v[cut:].mean() / prev_v) if prev_v > 0 else float("nan")
    # 長い目で下値が切り上がっている（直近26週の安値が、その前の26週の安値より上）
    older = l[max(0, cut - 52):max(0, cut - 26)]
    higher_lows = bool(len(older) >= 13 and base_low > float(older.min()))
    return {
        "level": level,
        "higher_lows": higher_lows,
        "years": weeks_since / 52.0,
        "level_months": level_weeks * 7 / 30.4,
        "beyond_history": beyond,
        "base_low": base_low,
        "vol_ratio": vol_ratio,
        "vol_ok": bool(np.isfinite(vol_ratio) and vol_ratio >= VOL_CONFIRM),
    }


def breakout_retest(w: pd.DataFrame) -> Optional[dict]:
    """ここ RETEST_WEEKS 週のうちに長期の高値を抜け、いったん上げてから、
    抜けた水準まで押してきて支えられている（抵抗線が支持線に変わった）。"""
    n = len(w)
    c = w["Close"].to_numpy(float)
    h = w["High"].to_numpy(float)
    for lag in range(RETEST_WEEKS, FRESH_WEEKS - 1, -1):   # いちばん早く抜けた時点を探す
        e = n - lag
        if e < 60:
            continue
        lh = long_high_breakout(w.iloc[:e])
        if not lh:
            continue
        level = lh["level"]
        since_high = float(h[e - FRESH_WEEKS:].max())
        if since_high < level * 1.05:          # 抜けた後に、まだ上に伸びていない
            return None
        if not (level * 0.98 <= c[-1] <= level * 1.06):
            return None
        if float(c[e:].min()) < level * 0.95:  # 途中で大きく割り込んだら支えではない
            return None
        return {**lh, "since_high": since_high, "weeks_ago": lag}
    return None


def base_breakout(w: pd.DataFrame) -> Optional[dict]:
    """5年の値幅の下半分で長く底練りし、その上限をここ FRESH_WEEKS 週で抜けたか。"""
    n = len(w)
    c = w["Close"].to_numpy(float)
    h = w["High"].to_numpy(float)
    l = w["Low"].to_numpy(float)
    v = w["Volume"].to_numpy(float)
    cut = n - FRESH_WEEKS
    win = min(n, 260)
    lo5, hi5 = float(l[-win:].min()), float(h[-win:].max())
    if not hi5 > lo5:
        return None
    for weeks in BASE_WEEKS:
        start = cut - weeks
        if start < 0:
            continue
        b_hi = float(h[start:cut].max())
        b_lo = float(l[start:cut].min())
        if b_lo <= 0:
            continue
        rng = b_hi / b_lo - 1.0
        limit = BASE_MAX_RANGE_LONG if weeks >= 52 else BASE_MAX_RANGE_SHORT
        if rng > limit:
            continue
        mid_pos = ((b_hi + b_lo) / 2.0 - lo5) / (hi5 - lo5)
        if mid_pos > BASE_MAX_POS:
            continue
        if not (c[-1] > b_hi and c[cut - 1] <= b_hi):
            continue
        if c[-1] > b_hi * MAX_EXTENSION:
            continue
        prev = v[start:cut]
        vol_ratio = float(v[cut:].mean() / prev.mean()) if prev.mean() > 0 else float("nan")
        return {
            "level": b_hi,
            "base_low": b_lo,
            "weeks": weeks,
            "range": rng,
            "vol_ratio": vol_ratio,
            "vol_ok": bool(np.isfinite(vol_ratio) and vol_ratio >= VOL_CONFIRM),
        }
    return None


def saucer_breakout(w: pd.DataFrame) -> Optional[dict]:
    """ラウンドボトム（ソーサーボトム）の縁を、ここ FRESH_WEEKS 週で上に抜けたか。
    縁の近くで小さく保ち合う「プラットフォーム」が付いていれば、本人が一番好きな形。"""
    n = len(w)
    c = w["Close"].to_numpy(float)
    h = w["High"].to_numpy(float)
    l = w["Low"].to_numpy(float)
    v = w["Volume"].to_numpy(float)
    cut = n - FRESH_WEEKS
    for weeks in BASE_WEEKS:
        start = cut - weeks
        if start < 0:
            continue
        seg_h, seg_l, seg_c = h[start:cut], l[start:cut], c[start:cut]
        q = max(2, weeks // 4)
        rim_left = float(seg_h[:q].max())
        i_bottom = int(np.argmin(seg_l))
        bottom = float(seg_l[i_bottom])
        if rim_left <= 0 or not (weeks * 0.25 <= i_bottom <= weeks * 0.75):
            continue
        depth = 1.0 - bottom / rim_left
        if not (SAUCER_DEPTH[0] <= depth <= SAUCER_DEPTH[1]):
            continue
        # 丸い底: 真ん中の終値の平均が、左右の端より低い
        third = max(2, weeks // 3)
        if not (seg_c[third:-third].mean() < seg_c[:third].mean() and seg_c[third:-third].mean() < seg_c[-third:].mean()):
            continue
        # V字ではなくお椀の形: 底から深さの35%以内にいた週が45%以上（V字なら35%くらいにとどまる）
        if np.mean(seg_c <= bottom + (rim_left - bottom) * SAUCER_FLAT_ZONE) < SAUCER_FLAT_SHARE:
            continue
        # 右側は縁の9割まで戻している
        if float(seg_h[-q:].max()) < rim_left * 0.9:
            continue
        level = max(rim_left, float(seg_h[i_bottom:].max()))
        platform = None
        for pw in range(PLATFORM_WEEKS[1], PLATFORM_WEEKS[0] - 1, -1):
            ph, pl = float(h[cut - pw:cut].max()), float(l[cut - pw:cut].min())
            if pl > 0 and ph / pl - 1.0 <= PLATFORM_RANGE and pl >= rim_left * 0.85:
                platform = {"weeks": pw, "high": ph, "low": pl}
                break
        if not (c[-1] > level and c[cut - 1] <= level):
            continue
        if c[-1] > level * MAX_EXTENSION:
            continue
        prev = v[start:cut]
        vol_ratio = float(v[cut:].mean() / prev.mean()) if prev.mean() > 0 else float("nan")
        return {
            "level": level,
            "base_low": bottom,
            "weeks": weeks,
            "depth": depth,
            "platform": platform,
            "vol_ratio": vol_ratio,
            "vol_ok": bool(np.isfinite(vol_ratio) and vol_ratio >= VOL_CONFIRM),
        }
    return None


def _candles(f: pd.DataFrame, window: int, prefix: str) -> dict:
    """長い足のローソクの形。天井側は window 本の高値圏、底側は window 本の値幅の下半分のときだけ数える。"""
    o = f["Open"].to_numpy(float)
    h = f["High"].to_numpy(float)
    l = f["Low"].to_numpy(float)
    c = f["Close"].to_numpy(float)
    t = len(c) - 1
    tops, bottoms = [], []
    if t < 3:
        return {"tops": tops, "bottoms": bottoms}
    unit = float(true_range(f["High"], f["Low"], f["Close"]).iloc[-13:].mean())
    hi = float(h[-window:].max())
    lo = float(l[-window:].min())
    at_top = max(h[t], h[t - 1]) >= hi * 0.97
    if at_top:
        if cd.tweezer_top(o, h, l, c, t, 0.005):
            tops.append(f"{prefix}の毛抜き天井")
        if cd.bearish_engulfing(o, h, l, c, t, unit):
            tops.append(f"{prefix}の陰の包み足")
        if cd.bearish_harami(o, h, l, c, t, unit):
            tops.append(f"{prefix}の高値圏のはらみ足")
        if cd.dark_cloud(o, h, l, c, t, unit):
            tops.append(f"{prefix}のかぶせ線")
    if h[t - 1] >= hi * 0.97 or h[t - 2] >= hi * 0.97:
        if cd.evening_star(o, h, l, c, t, unit):
            tops.append(f"{prefix}の宵の明星")
    if h[t - 2] >= hi * 0.95 and cd.three_black_crows(o, h, l, c, t, unit):
        tops.append(f"{prefix}の黒三兵")
    low_zone = hi > lo and (c[t - 2] - lo) / (hi - lo) <= 0.5
    if low_zone:
        if cd.red_three_soldiers(o, h, l, c, t, unit):
            bottoms.append(f"{prefix}の赤三兵（安値圏）")
        if cd.bullish_engulfing(o, h, l, c, t, unit):
            bottoms.append(f"{prefix}の陽の包み足（安値圏）")
        if cd.morning_star(o, h, l, c, t, unit):
            bottoms.append(f"{prefix}の明けの明星")
    return {"tops": tops, "bottoms": bottoms}


def weekly_candles(w: pd.DataFrame) -> dict:
    """週足のローソクの形（S11・B12）。天井側は52週高値圏、底側は52週の値幅の下半分。"""
    return _candles(w, 52, "週足")


def to_monthly_closed(m_raw: Optional[pd.DataFrame], last_day=None) -> Optional[pd.DataFrame]:
    """月足（yfinance の 1mo）から、締まった月だけを残す。今月の途中の足は使わない（C2）。"""
    m = ohlcv(m_raw) if m_raw is not None else None
    if m is None or len(m) == 0:
        return None
    ref = pd.Timestamp(last_day) if last_day is not None else pd.Timestamp.now(tz="Asia/Tokyo").tz_localize(None)
    last = m.index[-1]
    if (last.year, last.month) == (ref.year, ref.month):
        m = m.iloc[:-1]
    return m if len(m) else None


def monthly_candles(m: Optional[pd.DataFrame]) -> dict:
    """月足のローソクの形（S11・B12）。本人いわく月足で出るほど大きな相場になる。"""
    if m is None or len(m) < MIN_MONTHS:
        return {"tops": [], "bottoms": []}
    return _candles(m, MONTH_WINDOW, "月足")


def trendline_w(w: pd.DataFrame) -> dict:
    """週足の上昇トレンドライン（本人: 超長期の足でも引く。B6・S9）。

    切り上がる直近2つの谷を結ぶ。線の+2%以内まで押して前週より高く引けたら反発、
    終値で線の2%下に割り込んだら警告。"""
    out: dict = {}
    seg = w.iloc[-156:]
    h = seg["High"].to_numpy(float)
    l = seg["Low"].to_numpy(float)
    c = seg["Close"].to_numpy(float)
    n = len(seg)
    t = n - 1
    if n < 30:
        return out
    highs, lows = swing_points(h, l, 3)
    if len(lows) < 2:
        return out
    p, q = lows[-2], lows[-1]
    if not (q[1] > p[1] and q[0] > p[0]):
        return out
    line_now = line_at(p, q, t)
    slope = (q[1] - p[1]) / (q[0] - p[0]) / q[1]
    unbroken = all(c[i] >= line_at(p, q, i) * 0.98 for i in range(q[0] + 1, t))
    if line_now <= 0 or slope > TLW_MAX_SLOPE or not unbroken:
        return out
    if l[t] <= line_now * (1.0 + TLW_TOUCH) and c[t] >= line_now and c[t] > c[t - 1]:
        out["tl_w"] = {"line": float(line_now), "swing_low": float(q[1])}
    elif c[t] < line_now * 0.98 and c[t - 1] >= line_at(p, q, t - 1) * 0.98:
        out["tl_w_broken"] = {"line": float(line_now)}
    return out


def round_top(w: pd.DataFrame) -> Optional[dict]:
    """ラウンドトップ（お椀を伏せた形の天井）から、左の付け根の水準を下に抜けた（ここ FRESH_WEEKS 週。S10）。"""
    n = len(w)
    c = w["Close"].to_numpy(float)
    h = w["High"].to_numpy(float)
    l = w["Low"].to_numpy(float)
    cut = n - FRESH_WEEKS
    hi3 = float(h[-RANGE_WEEKS:].max())
    for weeks in ROUND_TOP_WEEKS:
        start = cut - weeks
        if start < 0:
            continue
        seg_h, seg_l, seg_c = h[start:cut], l[start:cut], c[start:cut]
        q = max(2, weeks // 4)
        rim = float(seg_l[:q].min())                  # 左の付け根
        i_top = int(np.argmax(seg_h))
        top = float(seg_h[i_top])
        if rim <= 0 or not (weeks * 0.25 <= i_top <= weeks * 0.75) or top < hi3 * 0.97:
            continue
        if not (0.15 <= top / rim - 1.0 <= 1.5):
            continue
        third = max(2, weeks // 3)
        mid = seg_c[third:-third].mean()
        if not (mid > seg_c[:third].mean() and mid > seg_c[-third:].mean()):
            continue
        # 丸い天井: 天井から深さの35%以内にいた週が45%以上（とがった天井は外す）
        if np.mean(seg_c >= top - (top - rim) * SAUCER_FLAT_ZONE) < SAUCER_FLAT_SHARE:
            continue
        if float(seg_l[-q:].min()) > rim * 1.10:      # 右側も付け根の近くまで下げてきた
            continue
        if not (c[-1] < rim and c[cut - 1] >= rim):
            continue
        return {"level": rim, "top": top, "weeks": weeks}
    return None


def analyze_weekly(w_raw: Optional[pd.DataFrame], m_raw: Optional[pd.DataFrame] = None,
                   today: Optional[pd.Timestamp] = None) -> dict:
    """週足から局面（相場の一生のどこか）と長い足のサインを出す。

    m_raw は月足（あれば）。today は「今月」を決める日（日本時間）。月足は today の月より前の、
    締まった月だけを使う。today がなければ週足の最後の週の月を今月とみなす（前の月の足を1日待つことがある）。"""
    w = _clean(w_raw)
    if w is None or len(w) < MIN_WEEKS:
        return {"ok": False, "stage": "不明", "tops": [], "bottoms": []}
    c, h, l = w["Close"], w["High"], w["Low"]
    n = len(w)
    win = min(n, RANGE_WEEKS)
    hi3, lo3 = float(h.iloc[-win:].max()), float(l.iloc[-win:].min())
    hi_all, lo_all = float(h.max()), float(l.min())     # 取れた範囲（最長10年）
    last = float(c.iloc[-1])
    pos = (last - lo3) / (hi3 - lo3) if hi3 > lo3 else float("nan")
    pos_long = (last - lo_all) / (hi_all - lo_all) if hi_all > lo_all else float("nan")
    ma_mid = sma(c, MA_MID)
    ma_long = sma(c, MA_LONG)
    m_mid, m_long = _f(ma_mid.iloc[-1]), _f(ma_long.iloc[-1])
    slope = _f(ma_mid.iloc[-1] / ma_mid.iloc[-5] - 1.0) if n >= MA_MID + 5 else float("nan")
    slope_13w = _f(ma_mid.iloc[-14] / ma_mid.iloc[-18] - 1.0) if n >= MA_MID + 18 else float("nan")
    trp = (true_range(h, l, c) / c.shift(1)).dropna()
    vr = _f(trp.iloc[-8:].median() / trp.iloc[-win:].median()) if len(trp) >= 20 else float("nan")
    runup = last / lo3 - 1.0 if lo3 > 0 else float("nan")
    near_top = last >= hi3 * TOP_NEAR
    base26 = float(h.iloc[-26:].max() / l.iloc[-26:].min() - 1.0) if l.iloc[-26:].min() > 0 else float("nan")

    lh = long_high_breakout(w)
    rt = None if lh else breakout_retest(w)
    bb = base_breakout(w)
    sc = saucer_breakout(w)
    v = w["Volume"].to_numpy(float)
    vol13 = sma(w["Volume"], 13).to_numpy(float)
    tri = fm.detect(h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), v, vol13,
                    k=3, window=104, top_ref=float(h.iloc[-52:].max()), bottom_ref=float(l.iloc[-52:].min()))
    asc = tri.get("asc_triangle_up")
    asc_sup = tri.get("asc_triangle_support")
    tlw = trendline_w(w)
    rtop = round_top(w)
    wc = weekly_candles(w)
    if "hs_top" in tri:
        wc["tops"].append("週足の三尊のネックライン割れ")
    if "double_top" in tri or "triple_top" in tri:
        wc["tops"].append("週足の2番天井からネックライン割れ")
    if "diamond_down" in tri:
        wc["tops"].append("週足のダイヤモンドを下に抜けた")
    if rtop:
        wc["tops"].append("週足のラウンドトップを下に抜けた")
    if "tl_w_broken" in tlw:
        wc["tops"].append("週足の上昇トレンドラインを割った")
    ref = today if today is not None else w.index[-1]
    mc = monthly_candles(to_monthly_closed(m_raw, ref)) if m_raw is not None else {"tops": [], "bottoms": []}

    if lh or bb or sc or rt or asc or asc_sup:
        stage = "上昇初期"   # L1: 何年も抜けなかった高値・長い底練りを抜けたばかり、またはその押し目
    elif _ok(m_mid, slope) and last < m_mid and slope < -0.01 and (not np.isfinite(m_long) or last < m_long):
        stage = "下降"       # L2
    elif _ok(vr, runup) and near_top and vr >= TOP_VOL_RATIO and runup >= TOP_RUNUP:
        stage = "天井圏"     # L3: 大きく上げた後、高値圏で値動きが荒い
    elif _ok(pos_long, slope, base26) and pos_long <= 0.35 and abs(slope) <= 0.015 and base26 <= 0.35:
        stage = "底練り"     # L4: 長い目で見た安値圏で値動きが小さく、25週線が横ばい
    elif _ok(m_mid, slope) and last > m_mid and slope > 0 and np.isfinite(slope_13w) and slope_13w <= 0:
        stage = "上昇初期"   # L5: 25週線が下向き・横ばいから上向きに変わったばかり
    elif _ok(m_mid, slope) and last > m_mid and slope > 0 and (not np.isfinite(m_long) or m_mid > m_long):
        stage = "上昇中"     # L6
    else:
        stage = "もみ合い"   # L7

    return {
        "ok": True,
        "stage": stage,
        "pos": pos,
        "vol_ratio": vr,
        "runup": runup,
        "long_high": lh,
        "retest": rt,
        "base": bb,
        "saucer": sc,
        "asc_triangle": asc,
        "asc_support": asc_sup,
        "trendline": tlw.get("tl_w"),
        "tops": wc["tops"] + mc["tops"],
        "bottoms": wc["bottoms"] + mc["bottoms"],
        "monthly_bottoms": list(mc["bottoms"]),
        "tweezer_top": "週足の毛抜き天井" in wc["tops"],
    }
