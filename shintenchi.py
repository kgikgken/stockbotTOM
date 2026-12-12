"""相場の一生チェック（新天地流）

X の「新天地(ラプラスの悪魔）」(@KLEn1Af4pHkb02B) がブログ・MONEY VOICE・X で
繰り返し書いているチャートの見方を、日足と週足（yfinance）で判定できる形にしたもの。
有料メルマガの中身は使っていない。公開されている投稿と、各手法の一般的な定義
（グランビルの法則・OBV・ボリンジャーバンド・酒田五法など）だけで作っている。
本人は数値の基準を公開していないので、しきい値はこちらで決めた（下の定数）。

柱
1. 相場の一生（買い集め→上昇→売り抜け→下落）のどこにいるかを週足で見る。
   勝負は左側（底練り→上昇）。右側（天井圏・下落）では買わない。
   安値圏は値動きが小さく、高値圏は値動きが大きい。
2. 長い足を見る。何年も抜けなかった高値を抜ける、長い底練りを上に放れるのは
   大相場の入口（ギャンの言葉・ソーサーボトム）。
3. 上がる日に出来高が増え、下がる日に減るのは買い集めの形。
4. グランビルの法則（買い①②③）、トレンドライン、ボリンジャーバンド＋OBV。
5. 売り抜けの形は避ける: 高値圏で値動きが荒い、戻りが高値を抜けない、
   高値後に急落して急伸、出来高が細りながらの上昇、毛抜き天井などの天井の足、
   急騰中の窓開け寄り。
6. 右側でピンポイントに買うなら: セリングクライマックス、アイランドリバーサル（底）。

main.py からは fetch_weekly() と screen() と build_message() だけを使う。
ネットワークを使うのは fetch_weekly() だけ（yfinance は関数内で import する）。
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ==========================================
# しきい値（こちらで決めたもの）
# ==========================================

# 週足
MIN_WEEKS = 60               # 局面を判定するのに最低限ほしい週足の本数（約1年強）
RANGE_WEEKS = 156            # 「どの高さにいるか」を測る期間（3年）
FRESH_WEEKS = 4              # この週数以内に抜けたものを「抜けたばかり」とみなす
MIN_YEARS_SINCE = 1.0        # 長期高値ブレイク: 何年ぶりの高値ならよしとするか
LEVEL_MIN_WEEKS = 43         # 同: 抜けた高値が何週（約10か月）抜けずにいたか
MAX_EXTENSION = 1.12         # 抜けた水準から何倍まで離れても「まだ買える範囲」か
BASE_WEEKS = (104, 78, 52, 39, 26)   # 底練りの長さの候補（長い順）
BASE_MAX_RANGE_LONG = 0.30   # 1年以上の底練り: 高値/安値−1 の上限
BASE_MAX_RANGE_SHORT = 0.25  # 1年未満の底練り
BASE_MAX_POS = 0.50          # 底練りの中心が5年の値幅の下半分にあること
VOL_CONFIRM = 1.3            # 抜けた週の出来高 / それまでの平均（週足）
TOP_NEAR = 0.75              # 3年高値の75%以上にいれば高値圏とみなす（週足）
TOP_VOL_RATIO = 1.4          # 高値圏の「値動きが荒い」: 直近の値幅 / いつもの値幅
TOP_RUNUP = 0.80             # 3年の安値から80%以上上げていたら「上げきった後」

# 日足
GRANVILLE_SLOPE_DAYS = 5     # 25日線の向きを見る日数
G3_TOUCH = 0.015             # グランビル③: 安値が25日線の+1.5%以内まで来た
G3_MAX_ABOVE = 0.04          # グランビル③: 終値が25日線の+4%以内
SWING_K = 5                  # トレンドラインの山・谷（前後5本で一番高い/安い）
TL_TOUCH = 0.015             # トレンドラインに+1.5%以内まで近づいた
BB_DAYS = 25                 # ボリンジャーバンドの期間（真ん中が25日線）
ACC_DAYS = 60                # 買い集めの出来高を見る日数
ACC_RATIO = 1.4              # 上げた日の出来高合計 / 下げた日の出来高合計
SC_VOL = 3.0                 # セリングクライマックス: 出来高がふだんの何倍か
SC_DROP_FROM_MA25 = 0.85     # 25日線の85%以下まで売られた後
TOP_ZONE = 0.90              # 52週高値の90%以上を高値圏とみなす（日足）
ATR_EXPAND = 1.5             # 高値圏の値動きが1年の中央値の何倍で「荒い」か
TOP_RUNUP_DAILY = 0.60       # 同: 1年の安値から60%以上上げた後だけ（底練りからの放れは除く）
FAIL_DROP = 0.88             # 戻りが高値を抜けない: 高値から12%以上下げた後
SPIKE_RET = 0.07             # 高値後の急落→急伸: 1日で+7%以上
SPIKE_VOL = 2.0              # 同: 出来高がふだんの2倍以上
DIV_VOL = 0.70               # 出来高ダイバージェンス: 出来高が山の7割以下
RUNUP_10D = 0.20             # 急騰中の窓開け寄り: 10日で+20%以上

MIN_DAYS = 80                # 日足の判定に最低限ほしい本数
DEAD_RANGE = 0.05            # 60日の値幅が5%未満で、
DEAD_ATR = 0.007             # 1日の値幅の平均も0.7%未満なら、値が張り付いた銘柄として外す
MIN_RR = 0.6                 # 目標が買い目安に近すぎる（損益比0.6未満）候補は出さない
MAX_CANDIDATES = 5
MAX_BOTTOMS = 2
MIN_SCORE = 40               # これ未満の買い候補は出さない（日足のサイン1つだけ、など）

RIGHT_STAGES = ("天井圏", "下降")

STAGE_POINTS = {"上昇初期": 25, "上昇中": 15, "底練り": 10, "もみ合い": 5, "不明": 5}

# 同じ銘柄に複数のサインが出たとき、買い目安などはこの順で先のサインのものを使う
LEVEL_PRIORITY = ("long_high", "base", "g1", "tl_break", "tl", "g2", "g3", "obv_bb")


# ==========================================
# 小物
# ==========================================

def _f(x) -> float:
    try:
        v = float(x)
    except Exception:
        return float("nan")
    return v


def _ok(*vals) -> bool:
    return all(np.isfinite(_f(v)) for v in vals)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    x = df[name]
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, 0]
    return pd.to_numeric(x, errors="coerce").astype(float)


def ohlcv(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Open/High/Low/Close/Volume だけの平らな表にする（列が二段でも可）。"""
    if df is None or len(df) == 0:
        return None
    try:
        out = pd.DataFrame(
            {k: _col(df, k) for k in ("Open", "High", "Low", "Close", "Volume")},
            index=df.index,
        )
    except Exception:
        return None
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0.0)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out if len(out) else None


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def true_range(h: pd.Series, l: pd.Series, c: pd.Series) -> pd.Series:
    pc = c.shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def obv(c: pd.Series, v: pd.Series) -> pd.Series:
    return (np.sign(c.diff()).fillna(0.0) * v).cumsum()


def swing_points(h: np.ndarray, l: np.ndarray, k: int) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """前後 k 本の中で一番高い/安い足を山・谷とする。確定には後ろに k 本が要る。"""
    highs: List[Tuple[int, float]] = []
    lows: List[Tuple[int, float]] = []
    n = len(h)
    for i in range(k, n - k):
        if h[i] >= h[i - k:i].max() and h[i] > h[i + 1:i + 1 + k].max():
            highs.append((i, float(h[i])))
        if l[i] <= l[i - k:i].min() and l[i] < l[i + 1:i + 1 + k].min():
            lows.append((i, float(l[i])))
    return highs, lows


def _rr(entry: float, tp: float, sl: float) -> float:
    risk = entry - sl
    reward = tp - entry
    if not _ok(entry, tp, sl) or risk <= 0 or reward <= 0:
        return 0.0
    return float(reward / risk)


# ==========================================
# 週足: 相場の一生の局面と、長い足のブレイク
# ==========================================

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
    level_weeks = cut - i_level          # その高値を付けてから、抜ける前までの週数
    if level_weeks < LEVEL_MIN_WEEKS:
        return None
    # 抜けたのがここ FRESH_WEEKS 週の中（それより前の終値はまだ水準以下）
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
    return {
        "level": level,
        "years": weeks_since / 52.0,
        "level_months": level_weeks * 7 / 30.4,
        "beyond_history": beyond,
        "base_low": base_low,
        "vol_ratio": vol_ratio,
        "vol_ok": bool(np.isfinite(vol_ratio) and vol_ratio >= VOL_CONFIRM),
    }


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


def weekly_tweezer_top(w: pd.DataFrame) -> bool:
    """週足の毛抜き天井: 52週高値圏で、陽線の翌週に同じ高値（±0.5%）の陰線が出て、
    前の週の実体の半分より下で引けた。"""
    if len(w) < 54:
        return False
    h = w["High"].to_numpy(float)
    o = w["Open"].to_numpy(float)
    c = w["Close"].to_numpy(float)
    h1, h2 = h[-2], h[-1]
    if not (h1 > 0 and abs(h2 - h1) / h1 <= 0.005):
        return False
    if not (c[-2] > o[-2] and c[-1] < o[-1] and c[-1] < (o[-2] + c[-2]) / 2.0):
        return False
    return max(h1, h2) >= h[-52:].max() * 0.995


def analyze_weekly(w_raw: Optional[pd.DataFrame]) -> dict:
    """週足から局面（相場の一生のどこか）と長い足のサインを出す。"""
    w = ohlcv(w_raw) if w_raw is not None else None
    # 週の初めに出る、まだ取引のない仮の足（出来高0・値幅0）は落とす
    if w is not None and len(w) and w["Volume"].iloc[-1] == 0 and w["High"].iloc[-1] == w["Low"].iloc[-1]:
        w = w.iloc[:-1]
    if w is None or len(w) < MIN_WEEKS:
        return {"ok": False, "stage": "不明"}
    c, h, l = w["Close"], w["High"], w["Low"]
    n = len(w)
    win = min(n, RANGE_WEEKS)
    hi3, lo3 = float(h.iloc[-win:].max()), float(l.iloc[-win:].min())
    hi_all, lo_all = float(h.max()), float(l.min())     # 取れた範囲（最長10年）
    last = float(c.iloc[-1])
    pos = (last - lo3) / (hi3 - lo3) if hi3 > lo3 else float("nan")
    pos_long = (last - lo_all) / (hi_all - lo_all) if hi_all > lo_all else float("nan")
    ma26 = sma(c, 26)
    ma52 = sma(c, 52)
    m26, m52 = _f(ma26.iloc[-1]), _f(ma52.iloc[-1])
    slope26 = _f(ma26.iloc[-1] / ma26.iloc[-5] - 1.0) if n >= 31 else float("nan")
    slope26_13w = _f(ma26.iloc[-14] / ma26.iloc[-18] - 1.0) if n >= 44 else float("nan")
    trp = (true_range(h, l, c) / c.shift(1)).dropna()
    vr = _f(trp.iloc[-8:].median() / trp.iloc[-win:].median()) if len(trp) >= 20 else float("nan")
    runup = last / lo3 - 1.0 if lo3 > 0 else float("nan")      # 3年の安値からの上げ
    near_top = last >= hi3 * TOP_NEAR
    base26 = float(h.iloc[-26:].max() / l.iloc[-26:].min() - 1.0) if l.iloc[-26:].min() > 0 else float("nan")

    lh = long_high_breakout(w)
    bb = base_breakout(w)

    # 局面の判定（上から順に当てはめる）
    if lh or bb:
        stage = "上昇初期"   # 何年も抜けなかった高値・長い底練りを抜けたばかり
    elif _ok(m26, slope26) and last < m26 and slope26 < -0.01 and (not np.isfinite(m52) or last < m52):
        stage = "下降"
    elif _ok(vr, runup) and near_top and vr >= TOP_VOL_RATIO and runup >= TOP_RUNUP:
        stage = "天井圏"     # 大きく上げた後、高値圏で値動きが荒い
    elif _ok(pos_long, slope26, base26) and pos_long <= 0.35 and abs(slope26) <= 0.015 and base26 <= 0.35:
        stage = "底練り"     # 長い目で見た安値圏で値動きが小さく、26週線が横ばい
    elif _ok(m26, slope26) and last > m26 and slope26 > 0 and np.isfinite(slope26_13w) and slope26_13w <= 0:
        stage = "上昇初期"   # 26週線が下向き・横ばいから上向きに変わったばかり
    elif _ok(m26, slope26) and last > m26 and slope26 > 0 and (not np.isfinite(m52) or m26 > m52):
        stage = "上昇中"
    else:
        stage = "もみ合い"

    return {
        "ok": True,
        "stage": stage,
        "pos": pos,
        "vol_ratio": vr,
        "runup": runup,
        "long_high": lh,
        "base": bb,
        "tweezer_top": weekly_tweezer_top(w),
    }


# ==========================================
# 日足: 買いのサイン・売り抜けの形・底打ちの形
# ==========================================

def _daily_frame(d_raw: pd.DataFrame) -> Optional[pd.DataFrame]:
    d = ohlcv(d_raw)
    if d is None or len(d) < MIN_DAYS:
        return None
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    d["ma25"] = sma(c, 25)
    d["ma75"] = sma(c, 75)
    std = c.rolling(BB_DAYS, min_periods=BB_DAYS).std(ddof=0)
    d["bb_low"] = sma(c, BB_DAYS) - 2.0 * std
    d["obv"] = obv(c, v)
    d["obv_ma20"] = sma(d["obv"], 20)
    d["vol20"] = sma(v, 20)
    tr = true_range(h, l, c)
    d["atr20_pct"] = sma(tr, 20) / c
    return d


def granville(d: pd.DataFrame) -> Dict[str, dict]:
    """グランビルの買い①（75日線）と②③（25日線）。"""
    out: Dict[str, dict] = {}
    c = d["Close"].to_numpy(float)
    lo = d["Low"].to_numpy(float)
    m25 = d["ma25"].to_numpy(float)
    m75 = d["ma75"].to_numpy(float)
    n = len(d)
    k = GRANVILLE_SLOPE_DAYS

    # ① 下げていた75日線が横ばい・上向きに変わり、株価が上に抜けた（ここ5日以内）
    if n >= 75 + 41 and _ok(m75[-1], m75[-6], m75[-21], m75[-41]):
        was_falling = m75[-21] < m75[-41]
        now_flat_up = m75[-1] >= m75[-6] * 0.999
        crossed = c[-1] > m75[-1] and np.nanmin(c[-6:-1] - m75[-6:-1]) <= 0
        if was_falling and now_flat_up and crossed:
            out["g1"] = {"line": float(m75[-1])}

    if not _ok(m25[-1], m25[-1 - k], m75[-1]):
        return out
    rising25 = m25[-1] > m25[-1 - k]
    if not (rising25 and c[-1] > m75[-1]):
        return out
    # ② 上向きの25日線を一時割れて、また上に戻した
    if np.nanmin(c[-6:-1] - m25[-6:-1]) < 0 and c[-1] > m25[-1]:
        out["g2"] = {"line": float(m25[-1])}
    # ③ 上向きの25日線まで下げたが割らずに反発（今日は前日より高く引けた）
    elif (
        np.nanmin(lo[-3:] - m25[-3:] * (1.0 + G3_TOUCH)) <= 0
        and np.nanmin(c[-5:] - m25[-5:]) >= 0
        and c[-1] > c[-2]
        and c[-1] <= m25[-1] * (1.0 + G3_MAX_ABOVE)
    ):
        out["g3"] = {"line": float(m25[-1])}
    return out


def trendlines(d: pd.DataFrame) -> Dict[str, dict]:
    """上昇トレンドラインでの反発と、下降トレンドラインの上抜け（直近120日）。"""
    out: Dict[str, dict] = {}
    seg = d.iloc[-120:]
    h = seg["High"].to_numpy(float)
    lo = seg["Low"].to_numpy(float)
    c = seg["Close"].to_numpy(float)
    o = seg["Open"].to_numpy(float)
    v = seg["Volume"].to_numpy(float)
    vol20 = seg["vol20"].to_numpy(float)
    n = len(seg)
    highs, lows = swing_points(h, lo, SWING_K)
    t = n - 1

    # 上昇トレンドライン: 切り上がる直近2つの谷を結ぶ
    if len(lows) >= 2:
        (i1, p1), (i2, p2) = lows[-2], lows[-1]
        if p2 > p1 and i2 > i1:
            slope = (p2 - p1) / (i2 - i1)
            line_now = p2 + slope * (t - i2)
            between = c[i2 + 1:t]
            lines_between = p2 + slope * (np.arange(i2 + 1, t) - i2)
            unbroken = len(between) == 0 or np.all(between >= lines_between * 0.98)
            not_steep = slope / p2 <= 0.005
            touched = lo[t] <= line_now * (1.0 + TL_TOUCH) and c[t] >= line_now
            bullish = c[t] >= o[t] or c[t] > c[t - 1]
            if unbroken and not_steep and touched and bullish and line_now > 0:
                out["tl"] = {"line": float(line_now), "swing_low": float(p2)}

    # 下降トレンドライン: 切り下がる直近2つの山を結び、今日の終値で上抜け
    if len(highs) >= 2:
        (j1, q1), (j2, q2) = highs[-2], highs[-1]
        if q2 < q1 and j2 > j1:
            slope = (q2 - q1) / (j2 - j1)
            line_now = q2 + slope * (t - j2)
            line_prev = q2 + slope * (t - 1 - j2)
            between = c[j2 + 1:t]
            lines_between = q2 + slope * (np.arange(j2 + 1, t) - j2)
            respected = len(between) == 0 or np.all(between <= lines_between * 1.005)
            broke = c[t] > line_now * 1.005 and c[t - 1] <= line_prev
            vol_ok = np.isfinite(vol20[t - 1]) and v[t] >= vol20[t - 1] * 1.2
            if respected and broke and vol_ok and line_now > 0:
                recent_low = float(lo[j2:t + 1].min())
                out["tl_break"] = {"line": float(line_now), "swing_high": float(q1), "swing_low": recent_low}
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


def bottom_signals(d: pd.DataFrame) -> Dict[str, dict]:
    """右側のピンポイント: セリングクライマックスと、アイランドリバーサル（底）。"""
    out: Dict[str, dict] = {}
    o = d["Open"].to_numpy(float)
    h = d["High"].to_numpy(float)
    lo = d["Low"].to_numpy(float)
    c = d["Close"].to_numpy(float)
    v = d["Volume"].to_numpy(float)
    m25 = d["ma25"].to_numpy(float)
    n = len(d)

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
            out["selling_climax"] = {"low": float(lo[i]), "day": int(n - 1 - i)}
            break

    # アイランドリバーサル（底）: 窓を開けて下げ、数日後に窓を開けて上げた（ここ2日以内）
    for j in (n - 1, n - 2):
        for i in range(j - 1, max(j - 7, 1), -1):
            if not h[i] < lo[i - 1]:
                continue          # i 日目に下に窓
            island_hi = h[i:j].max()
            if lo[j] > island_hi and _ok(m25[i - 1]) and c[i - 1] <= m25[i - 1] * 0.95:
                out["island_bottom"] = {"low": float(lo[i:j].min())}
            break
        if "island_bottom" in out:
            break
    return out


def danger_signals(d: pd.DataFrame) -> List[str]:
    """売り抜けの形（右側）。当てはまるものを短い言葉で返す。"""
    found: List[str] = []
    o = d["Open"].to_numpy(float)
    h = d["High"].to_numpy(float)
    lo = d["Low"].to_numpy(float)
    c = d["Close"].to_numpy(float)
    v = d["Volume"].to_numpy(float)
    vol20 = d["vol20"].to_numpy(float)
    atrp = d["atr20_pct"].to_numpy(float)
    m25 = d["ma25"].to_numpy(float)
    n = len(d)
    hi52 = float(np.nanmax(h[-245:]))
    t = n - 1

    # 大きく上げた後の高値圏で値動きが荒い
    med = float(np.nanmedian(atrp[-245:]))
    lo52 = float(np.nanmin(lo[-245:]))
    extended = lo52 > 0 and c[t] / lo52 - 1.0 >= TOP_RUNUP_DAILY
    if extended and c[t] >= hi52 * TOP_ZONE and np.isfinite(atrp[t]) and med > 0 and atrp[t] >= med * ATR_EXPAND:
        found.append("高値圏で値動きが荒い")

    # 戻りが高値を抜けない（52週高値圏で付けた60日高値から12%以上下げ、
    # 半値以上戻したが高値に届かない）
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
                if R >= L + 0.5 * (H - L) and R < H and c[t] < H * 0.98:
                    found.append("戻りが高値を抜けない")

    # 高値後に急落し、材料で急伸（ここ3日）。反発に乗らず持ち越さない
    ih25 = int(np.nanargmax(h[-25:])) + (n - 25)
    if ih25 < t:
        dip = float(np.nanmin(lo[ih25:t + 1]))
        if dip <= h[ih25] * 0.85:
            for i in range(t - 2, t + 1):
                if i > ih25 and c[i] / c[i - 1] - 1.0 >= SPIKE_RET and np.isfinite(vol20[i - 1]) and v[i] >= vol20[i - 1] * SPIKE_VOL:
                    found.append("高値後の急落からの急伸")
                    break

    # 出来高ダイバージェンス: 高値を更新しているのに、上げ幅が縮み出来高も減っている
    if t >= 80 and c[t] >= np.nanmax(c[-60:]) * 0.98:
        peak_vol = float(np.nanmax(vol20[-60:-10]))
        roc_now = c[t] / c[t - 20] - 1.0
        roc_prev = c[t - 20] / c[t - 40] - 1.0
        if np.isfinite(vol20[t]) and peak_vol > 0 and vol20[t] <= peak_vol * DIV_VOL and roc_prev > 0 and roc_now < roc_prev * 0.6:
            found.append("上げ幅が縮み出来高も減少")

    # 天井の足（60日高値圏）
    h60 = float(np.nanmax(h[-60:]))
    rng = h[t] - lo[t]
    body = abs(c[t] - o[t])
    # 毛抜き天井は日足だとありふれた形になるので、週足だけで見る（weekly_tweezer_top）
    if (
        rng > 0 and h[t] >= h60 * 0.98 and _ok(m25[t]) and c[t] >= m25[t] * 1.05
        and body <= rng * 0.3 and (min(o[t], c[t]) - lo[t]) >= body * 2.0
        and (h[t] - max(o[t], c[t])) <= rng * 0.1
    ):
        found.append("首つり線")
    # 陰の包み足: 高値圏の陽線を、次の日の大きめの陰線（実体1.5%以上）がまるごと包んだ
    if (
        h[t - 1] >= h60 * 0.98 and c[t - 1] > o[t - 1] and c[t] < o[t]
        and o[t] >= c[t - 1] and c[t] <= o[t - 1]
        and body >= c[t] * 0.015 and body >= (c[t - 1] - o[t - 1]) * 1.2
    ):
        found.append("陰の包み足")
    for i in range(t - 2, t + 1):
        if h[i] < lo[i - 1] and lo[i - 1] >= h60 * 0.93 and c[t] < o[t]:
            found.append("窓を開けて下落（下離れ）")
            break

    # 急騰中に窓を開けて寄り付いた
    if t >= 10 and c[t - 1] / c[t - 11] - 1.0 >= RUNUP_10D and o[t] >= h[t - 1] * 1.02:
        found.append("急騰中の窓開け寄り")
    return found


# ==========================================
# 1銘柄の判定
# ==========================================

SIGNAL_LABELS = {
    "g1": "グランビル①（75日線が下げ止まり、上に抜けた）",
    "g2": "グランビル②（上向きの25日線を割って戻した）",
    "g3": "グランビル③（上向きの25日線で反発）",
    "tl": "上昇トレンドラインで反発",
    "tl_break": "下降トレンドラインを出来高を伴って上抜け",
    "obv_bb": "ボリンジャー−2σ付近でもOBVは上向き",
}


def _levels(kind: str, sig: dict, d: pd.DataFrame) -> Tuple[float, float, float, float]:
    """買い目安（下・上）、損切り、目標。"""
    c = float(d["Close"].iloc[-1])
    hi60 = float(d["High"].iloc[-60:].max())
    lo10 = float(d["Low"].iloc[-10:].min())
    atr = float(d["atr20_pct"].iloc[-1]) * c if np.isfinite(d["atr20_pct"].iloc[-1]) else c * 0.03
    m25 = float(d["ma25"].iloc[-1])

    if kind in ("long_high", "base"):
        level = sig["level"]
        buy_lo, buy_hi = level, max(level, min(c, level * 1.05))
        sl = level * 0.94
        height = level - sig["base_low"]
        tp = level + height
        tp = min(tp, level * 1.35)
        tp = max(tp, c * 1.08)
        return buy_lo, buy_hi, sl, tp
    if kind == "g1":
        line = sig["line"]
        tp = hi60 if hi60 > c * 1.03 else c + 3.0 * atr
        return line, max(line, c), line * 0.96, tp
    if kind == "tl_break":
        tp = sig["swing_high"] if sig["swing_high"] > c * 1.03 else c + 3.0 * atr
        return sig["line"], max(sig["line"], c), sig["swing_low"] * 0.99, tp
    if kind == "tl":
        line = sig["line"]
        tp = hi60 if hi60 > c * 1.03 else c + 2.0 * atr
        return line, line * 1.02, line * 0.97, tp
    if kind in ("g2", "g3"):
        line = sig["line"]
        sl = min(lo10, line * 0.97)
        tp = hi60 if hi60 > c * 1.03 else c + 2.0 * atr
        return line, line * 1.02, sl, tp
    if kind == "obv_bb":
        sl = lo10 * 0.98
        tp = m25 if m25 > c * 1.02 else c + 2.0 * atr
        return min(c, sig["bb_low"]), c, sl, tp
    return c, c, c * 0.95, c * 1.05


def evaluate(ticker: str, name: str, sector: str, d_raw: pd.DataFrame,
             w_raw: Optional[pd.DataFrame]) -> Optional[dict]:
    """1銘柄を判定する。買い候補・底打ち候補・危険サインの情報を返す。"""
    d = _daily_frame(d_raw)
    if d is None:
        return None
    # ほとんど値が動かない銘柄（TOB で値段が張り付いている等）は見ない
    rng60 = float(d["High"].iloc[-60:].max() / d["Low"].iloc[-60:].min() - 1.0)
    if rng60 < DEAD_RANGE and _f(d["atr20_pct"].iloc[-1]) < DEAD_ATR:
        return None
    wk = analyze_weekly(w_raw)
    stage = wk["stage"]

    dangers = danger_signals(d)
    if wk.get("tweezer_top"):
        dangers.append("週足の毛抜き天井")

    signals: Dict[str, dict] = {}
    if wk.get("long_high"):
        signals["long_high"] = wk["long_high"]
    if wk.get("base"):
        signals["base"] = wk["base"]
    signals.update(granville(d))
    signals.update(trendlines(d))
    ob = obv_bollinger(d)
    if ob:
        signals["obv_bb"] = ob
    acc = accumulation(d)
    bottoms = bottom_signals(d)

    c = float(d["Close"].iloc[-1])
    rec = {
        "ticker": ticker,
        "name": name,
        "sector": sector,
        "price": c,
        "stage": stage,
        "dangers": dangers,
        "candidate": None,
        "bottom": None,
    }

    # 買い候補（左側）: 右側の局面と売り抜けの形は除く。
    # ただし長い足の高値・底練りを抜けたばかりなら、値動きが大きくなるのは当然なので
    # 「高値圏で値動きが荒い」だけでは外さない
    fresh_break = "long_high" in signals or "base" in signals
    gate = [x for x in dangers if not (fresh_break and x == "高値圏で値動きが荒い")]
    if signals and stage not in RIGHT_STAGES and not gate:
        score = STAGE_POINTS.get(stage, 5)
        labels: List[str] = []
        notes: List[str] = []
        lh = signals.get("long_high")
        if lh:
            months = lh["level_months"]
            score += 30 + min(20, int(round(months / 12 * 8)))
            held = f"{months / 12:.1f}年" if months >= 18 else f"{months:.0f}か月"
            if lh["beyond_history"]:
                labels.append(f"{held}抜けなかった高値を突破（取れた約{lh['years']:.0f}年で最高値）")
            elif lh["years"] >= 1.5:
                labels.append(f"{held}抜けなかった高値を突破（約{lh['years']:.0f}年ぶりの高値）")
            else:
                labels.append(f"{held}抜けなかった高値を突破")
            if lh["vol_ok"]:
                score += 10
                notes.append(f"週の出来高{lh['vol_ratio']:.1f}倍")
        bs = signals.get("base")
        if bs:
            score += 30 + min(20, int(round(bs["weeks"] / 52 * 10)))
            labels.append(f"{bs['weeks']}週の底練りを上放れ")
            if bs["vol_ok"] and not (lh and lh["vol_ok"]):
                score += 10
                notes.append(f"週の出来高{bs['vol_ratio']:.1f}倍")
        for key, pts in (("g1", 25), ("tl_break", 20), ("tl", 20), ("g2", 20), ("g3", 20), ("obv_bb", 15)):
            if key in signals:
                score += pts
                labels.append(SIGNAL_LABELS[key])
        if acc["ok"]:
            score += 10
            notes.append(f"上げた日の出来高が下げた日の{acc['ratio']:.1f}倍（買い集めの形）")
        if acc["obv_lead"]:
            score += 5
            notes.append("OBVが株価より先に高値更新")

        kind = next(k for k in LEVEL_PRIORITY if k in signals)
        buy_lo, buy_hi, sl, tp = _levels(kind, signals[kind], d)
        entry = (buy_lo + buy_hi) / 2.0
        rr = _rr(entry, tp, sl)
        if rr >= 1.5:
            score += 5
        elif rr < 0.8:
            score -= 10
        if rr < MIN_RR:
            score = -1      # 目標が近すぎる: 出さない
        rec["candidate"] = {
            "score": int(score),
            "labels": labels,
            "notes": notes,
            "buy_low": buy_lo,
            "buy_high": buy_hi,
            "sl": sl,
            "tp": tp,
            "rr": rr,
        }

    # 底打ち候補（右側のピンポイント）
    if bottoms and not dangers:
        kind = "selling_climax" if "selling_climax" in bottoms else "island_bottom"
        low = bottoms[kind]["low"]
        m25 = float(d["ma25"].iloc[-1])
        tp = m25 if np.isfinite(m25) and m25 > c * 1.03 else c * 1.06
        sl = low * 0.98
        rec["bottom"] = {
            "kind": "セリングクライマックス" if kind == "selling_climax" else "アイランドリバーサル（底）",
            "sl": sl,
            "tp": tp,
            "rr": _rr(c, tp, sl),
        }
    return rec


# ==========================================
# 全体
# ==========================================

def screen(daily: Dict[str, Tuple[str, str, pd.DataFrame]],
           weekly: Dict[str, pd.DataFrame],
           log: Callable[[str], None] = print) -> dict:
    """daily: {ticker: (name, sector, 日足)}、weekly: {ticker: 週足}。"""
    cands: List[dict] = []
    bottoms: List[dict] = []
    info: Dict[str, dict] = {}
    errors = 0
    for ticker, (name, sector, d_raw) in daily.items():
        try:
            rec = evaluate(ticker, name, sector, d_raw, weekly.get(ticker))
        except Exception as e:  # 1銘柄の失敗で全体を止めない
            errors += 1
            if errors <= 3:
                log(f"shintenchi: {ticker} の判定でエラー: {e!r}")
            continue
        if rec is None:
            continue
        info[ticker] = {"stage": rec["stage"], "dangers": rec["dangers"]}
        if rec["candidate"] and rec["candidate"]["score"] >= MIN_SCORE:
            cands.append({**{k: rec[k] for k in ("ticker", "name", "sector", "price", "stage")}, **rec["candidate"]})
        if rec["bottom"]:
            bottoms.append({**{k: rec[k] for k in ("ticker", "name", "sector", "price", "stage")}, **rec["bottom"]})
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
        "weekly_ok": len(weekly) > 0,
        "n_daily": len(daily),
        "n_weekly": sum(1 for t in daily if t in weekly),
        "errors": errors,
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
    lines.append("左側（底練り→上昇）だけで買う。長い足の高値抜けと押し目。")
    if not result["weekly_ok"]:
        lines.append("※週足が取れず、今日は日足だけで判定。")
    lines.append("")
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
    return "\n".join(lines).rstrip()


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


def fetch_weekly(tickers: List[str], period: str = "10y", chunk: int = 100,
                 pause: float = 1.0, log: Callable[[str], None] = print,
                 downloader: Optional[Callable[..., pd.DataFrame]] = None) -> Dict[str, pd.DataFrame]:
    """週足（既定10年）をまとめて取る。取れなかった分は小さい塊で1回だけ取り直す。"""
    if downloader is None:
        import yfinance as yf

        def downloader(part):
            return yf.download(
                part, period=period, interval="1wk", group_by="ticker",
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
                log(f"shintenchi: 週足の取得に失敗（{len(part)}銘柄）: {e!r}")
                continue
            for t in part:
                df = _extract(raw, t, len(part))
                if df is None:
                    continue
                seen.add(t)
                if len(df) >= MIN_WEEKS:
                    out[t] = df
            if pause:
                time.sleep(pause)
    log(f"shintenchi: 週足 {len(out)}/{len(tickers)} 銘柄（{MIN_WEEKS}週未満 {len(seen) - len(out)}、取れず {len(tickers) - len(seen)}）")
    return out
