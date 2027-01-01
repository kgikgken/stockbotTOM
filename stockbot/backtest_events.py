"""会社の発表（自社株買い・増配）の後を買う選び方を、過去で確かめる。ルールは docs/verify_plan_2027-01-01.md
（結果を見る前に決めたもの）。

GitHub Actions の中で動かす（.github/workflows/verify_two.yml）:
    python -m stockbot.backtest_events list EVENTS.csv.gz            … 適時開示の一覧（題名だけ）を集める
    python -m stockbot.backtest_events titles EVENTS.csv.gz          … 題名の分け方を見る（成績は計算しない）
    python -m stockbot.backtest_events run NEW.npz LONG.npz EVENTS.csv.gz OUTDIR

一覧は TDnet の非公式 WEB-API（webapi.yanoshin.jp。無料・登録なし）。四半期ごとに言葉で絞って取り、間を空ける。
開示の本文（PDF）は古いものが残っていないので、買う枠の大きさは分からない。一覧そのものはリポジトリに置かない。
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import TOPIX_ETF
from .backtest_big import load_prices
from .backtest_factors import COST, JUMP
from .backtest_ideas import dividend_table, paid
from .backtest_ideas2 import load_long, nw_t, topix_series
from .screen import MIN_AVG_TURNOVER

API = "https://webapi.yanoshin.jp/webapi/tdnet/list/"
WORDS = ("自己株式", "増配", "復配", "上方修正")
LIST_SPAN = ("2018-01-01", "2025-12-31")
SPAN = ("2018-01-01", "2025-12-30")     # 買う日〜売る日
HALF = "2022"
HOLD = 30                                # 買った日を1日目として30営業日目の引けで売る
RET_N = 60                               # 発表の前の値動き（営業日）
TOP = 2 / 3                              # 対象の全銘柄の中で、点数が上位3分の1
NW = 2                                   # 30営業日は月をまたいで重なるので、月の平均の t 値はラグ2
LATE_CLOSE = np.datetime64("2024-11-05") # この日から引けが 15:30
T_PASS, T_HOPE, MIN_EDGE = 3.0, 2.0, 0.5


# ==========================================
# 一覧を集める（Actions の中で）
# ==========================================

def _get(key: str, word: str, log=print) -> list[dict]:
    url = API + key + ".json2?" + urllib.parse.urlencode({"keyword": word, "limit": 10000})
    req = urllib.request.Request(url, headers={"User-Agent": "stockbotTOM research (personal, low rate)"})
    for k in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            items = [x.get("Tdnet", x) for x in d.get("items", [])]
            if len(items) >= 10000:
                raise RuntimeError(f"{key} {word}: 1回の上限に届いた")
            return items
        except Exception as e:
            log(f"backtest_events: {key} {word} 取り直し {k + 1}: {e!r}"[:200])
            time.sleep(20 * (k + 1))
    raise RuntimeError(f"{key} {word}: 取れなかった")


def quarters(span: tuple[str, str]) -> list[tuple[str, str]]:
    s = pd.date_range(span[0], span[1], freq="QS")
    return [(a.strftime("%Y%m%d"), (a + pd.offsets.QuarterEnd(0)).strftime("%Y%m%d")) for a in s]


def download_list(path: str, log=print) -> None:
    rows = []
    for a, b in quarters(LIST_SPAN):
        got = {}
        for w in WORDS:
            items = _get(f"{a}-{b}", w, log)
            got[w] = len(items)
            rows += [(x["id"], x["pubdate"], x["company_code"], x["title"]) for x in items]
            time.sleep(3)
        log(f"backtest_events: {a}〜{b} {got}")
    df = pd.DataFrame(rows, columns=["id", "pubdate", "code", "title"]).drop_duplicates("id").sort_values(["pubdate", "id"])
    df.to_csv(path, index=False)
    log(f"backtest_events: 一覧 {len(df)} 件")


# ==========================================
# 題名の分け方
# ==========================================

BB_YES = re.compile(r"自己株式.*(取得|買付|買い付け|買受)|(取得|買付).*自己株式")
BB_NO = re.compile(r"状況|結果|終了|完了|処分|公開買付|公開買い付け|応募|報酬|譲渡制限|無償|単元未満|所在不明|端数|優先株|種類株|種株式|子会社|"
                   r"親会社|売却|売出|募集|発行|割当|質問|提案|解約|失効|付与|満了|訴訟|信託|持株会|振替|立替|返還|関連会社|"
                   r"価格|議決権|事後調整|(取得|買付|枠|事項|期間)[^・、及並]{0,10}(変更|修正|拡大|追加|延長)")
# 「市場買付に関するお知らせ」は買った分の報告、「立会外買付取引による買付けに関するお知らせ」だけのものは、前に決めた枠の中での
# 実行の知らせなので、決定の発表ではない
BB_DONE = re.compile(r"市場買付|^自己株式の?立会外|^ToSTNeT|^ＴｏＳＴＮｅＴ")
UP_YES = re.compile(r"増配|復配")
UP_NO = re.compile(r"減配|無配|提案|子会社|質問|見送り|未定")


def classify(title: str) -> set[str]:
    """題名から、自社株買いの決定（buyback）・増配（div_up）を拾う。両方のこともある。どちらでもなければ空。"""
    t = re.sub(r"\s", "", str(title))
    if re.search(r"訂正|経過|中止|取消|撤回|延期", t):
        return set()
    out = set()
    if BB_YES.search(t) and not BB_NO.search(t) and not (BB_DONE.search(t) and not re.search(r"決定|決議", t)):
        out.add("buyback")
    if UP_YES.search(t) and not UP_NO.search(t):
        out.add("div_up")
    return out


def tostnet(title: str) -> bool:
    return bool(re.search(r"ToSTNeT|ＴｏＳＴＮｅＴ|TOSTNET|立会外|N-NET|J-NET|終値取引", str(title), re.I))


def to_ticker(code: str) -> str | None:
    c = str(code).strip()
    if len(c) == 5:
        return c[:4] + ".T" if c.endswith("0") else None
    return c + ".T" if len(c) == 4 else None


def events(df: pd.DataFrame) -> pd.DataFrame:
    """一覧 → 出来事（種類・銘柄・発表の日時）。同じ銘柄・同じ日・同じ種類は、いちばん早い時刻にまとめる。"""
    x = df.assign(kind=df["title"].map(lambda t: sorted(classify(t))), ticker=df["code"].map(to_ticker),
                  tost=df["title"].map(tostnet)).explode("kind")
    x = x.dropna(subset=["kind", "ticker"])
    x["ts"] = pd.to_datetime(x["pubdate"])
    x["day"] = x["ts"].dt.normalize()
    g = x.groupby(["kind", "ticker", "day"])
    return g.agg(ts=("ts", "min"), tost=("tost", "max"), n=("ts", "size")).reset_index().sort_values(["ts", "ticker"])


def show_titles(df: pd.DataFrame, log=print) -> None:
    t = df["title"].str.replace(r"\s", "", regex=True).str.replace(r"[0-9０-９]+", "#", regex=True)
    k = df["title"].map(classify)
    for word in WORDS:
        m = df["title"].str.contains(word)
        log(f"\n## 「{word}」 {int(m.sum())} 件")
        for kind in ("buyback", "div_up", None):
            s = m & k.map(lambda z: not z if kind is None else kind in z)
            vc = t[s].value_counts()
            log(f"--- {kind or '使わない'}: {int(s.sum())} 件・題名 {len(vc)} 種類")
            for name, n in vc.head(28).items():
                log(f"   {n:5d}  {name[:110]}")
            rare = vc[vc == 1]
            for name in rare.sample(min(22, len(rare)), random_state=1).index:
                log(f"       ・  {name[:110]}")
    e = events(df)
    log("\n年ごとの件数（銘柄×日）")
    log(e.assign(y=e["day"].dt.year).groupby(["kind", "y"]).size().unstack(0).to_string())


# ==========================================
# 当てはめる
# ==========================================

def panel(h: dict, e: dict, cal: np.ndarray) -> dict:
    """TOPIX に足がある日 × 銘柄の表。値はどれも「その日の引けまで」で分かるもの。"""
    keep = np.isin(h["dates"], cal)
    dates = h["dates"][keep]
    cols = [j for j, t in enumerate(h["tickers"]) if t != TOPIX_ETF]
    tickers = [h["tickers"][j] for j in cols]
    O, C, V = (h[k][keep][:, cols].astype(float) for k in ("O", "C", "V"))
    bar = np.isfinite(O) & np.isfinite(C)
    O, C, V = np.where(bar, O, np.nan), np.where(bar, C, np.nan), np.where(bar, np.nan_to_num(V), np.nan)
    c, v = pd.DataFrame(C), pd.DataFrame(V)
    cf = c.ffill()
    turn20 = (c * v).rolling(20, min_periods=10).mean()
    jump = (cf.pct_change(fill_method=None).abs() > JUMP).astype(float).rolling(250, min_periods=1).max()
    bars = pd.DataFrame(bar.astype(float))
    enough = bars.rolling(82, min_periods=1).sum() >= 60
    liquid = (turn20.to_numpy() >= MIN_AVG_TURNOVER) & (jump.to_numpy() == 0) & enough.to_numpy() & bar
    ret60 = (cf / cf.shift(RET_N) - 1).to_numpy()
    # 配当: 権利落ち日を、その日以降の最初の営業日に載せる
    D = np.zeros_like(C)
    col = {t: j for j, t in enumerate(tickers)}
    for t, (dd, da) in dividend_table(e).items():
        if t in col:
            k = np.searchsorted(dates, dd)
            ok = k < len(dates)
            np.add.at(D[:, col[t]], k[ok], da[ok])
    cum = np.vstack([np.zeros((1, D.shape[1])), np.cumsum(D, axis=0)])        # cum[i] = i 日目より前の合計
    lo = np.searchsorted(dates, dates - np.timedelta64(365, "D"), side="right")
    divy = (cum[1:] - cum[lo]) / C * 100
    divy[bars.cumsum().to_numpy() < 250] = np.nan
    no_div = [col[t] for t in tickers if t not in set(e["div_ok"])]
    divy[:, no_div] = np.nan
    return {"dates": dates, "tickers": tickers, "col": col, "O": O, "C": C, "CF": cf.to_numpy(), "V": V, "cum": cum,
            "liquid": liquid, "ret60": ret60, "divy": divy, "turn20": turn20.to_numpy()}


def scores(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """対象の全銘柄（その日の L）の中での点数（配当利回りが高いほど・60日下げているほど高い）と、上位3分の1か。"""
    L = p["liquid"] & np.isfinite(p["divy"]) & np.isfinite(p["ret60"])
    a = pd.DataFrame(np.where(L, p["divy"], np.nan)).rank(axis=1, pct=True)
    b = pd.DataFrame(np.where(L, -p["ret60"], np.nan)).rank(axis=1, pct=True)
    s = ((a + b) / 2)
    return s.to_numpy(), (s.rank(axis=1, pct=True) > TOP).to_numpy()


def reaction_index(dates: np.ndarray, ts: pd.Timestamp) -> int:
    """発表を受けて最初に取引できる日（場中の発表ならその日、引けの後・休みの日なら次の営業日）の番号。"""
    d = np.datetime64(ts.date(), "D")
    i = int(np.searchsorted(dates, d))
    close = (15, 30) if d >= LATE_CLOSE else (15, 0)
    if i < len(dates) and dates[i] == d and (ts.hour, ts.minute) < close:
        return i
    return int(np.searchsorted(dates, d, side="right"))


def trade(p: dict, topix: tuple, j: int, b: int, s: int) -> tuple[float, float] | None:
    """b の寄りで買い s の引けで売る（配当込み、%）。買えない（足が無い・出来高0）なら None。"""
    td, to, tc, tdiv = topix
    if b >= len(p["dates"]) or s >= len(p["dates"]) or not np.isfinite(p["O"][b, j]) or not p["V"][b, j] > 0:
        return None
    ib, is_ = int(np.searchsorted(td, p["dates"][b])), int(np.searchsorted(td, p["dates"][s]))
    got = p["cum"][s + 1, j] - p["cum"][b + 1, j]
    ret = ((p["CF"][s, j] + got) / p["O"][b, j] - 1) * 100
    tp = ((tc[is_] + paid(tdiv, TOPIX_ETF, td[ib], td[is_])) / to[ib] - 1) * 100
    return ret, tp


def pool_returns(p: dict, hold: int) -> np.ndarray:
    """買う日 b ごとの、その2営業日前に対象だった全銘柄の平均（寄り → hold 日目の引け、配当込み、%）。"""
    n = len(p["dates"])
    out = np.full(n, np.nan)
    for b in range(2, n - hold + 1):
        s = b + hold - 1
        m = p["liquid"][b - 2] & np.isfinite(p["O"][b]) & (np.nan_to_num(p["V"][b]) > 0)
        if m.any():
            r = (p["CF"][s, m] + p["cum"][s + 1, m] - p["cum"][b + 1, m]) / p["O"][b, m] - 1
            out[b] = np.nanmean(r) * 100
    return out


def build(p: dict, topix: tuple, ev: pd.DataFrame, log=print) -> pd.DataFrame:
    """出来事ごとの1行。excess = 銘柄の成績 − 手数料 − 同じ日数の TOPIX。"""
    sc, top = scores(p)
    dates = p["dates"]
    pool = {n: pool_returns(p, n) for n in (HOLD, 60)}
    lo, hi = np.datetime64(SPAN[0]), np.datetime64(SPAN[1])
    vavg = pd.DataFrame(p["V"]).rolling(20, min_periods=10).mean().shift(1).to_numpy()
    rows, lost = [], {"リストに無い": 0, "対象でない": 0, "期間の外": 0, "買えない": 0}
    for x in ev.itertuples():
        j = p["col"].get(x.ticker)
        if j is None:
            lost["リストに無い"] += 1
            continue
        r = reaction_index(dates, x.ts)
        q, b, s = r - 1, r + 1, r + HOLD
        if q < 0 or s >= len(dates) or dates[b] < lo or dates[s] > hi:
            lost["期間の外"] += 1
            continue
        if not p["liquid"][q, j]:
            lost["対象でない"] += 1
            continue
        got = trade(p, topix, j, b, s)
        if got is None:
            lost["買えない"] += 1
            continue
        rr = (p["CF"][r, j] / p["CF"][q, j] - 1) * 100
        # 参考の「すぐ買う」: 発表のあと最初の寄り。場中の発表なら、その日の寄りは発表より前なので次の営業日になる
        e0 = r if np.datetime64(x.ts.date(), "D") < dates[r] or x.ts.hour < 9 else b
        early = trade(p, topix, j, e0, e0 + HOLD - 1)
        longer = trade(p, topix, j, b, b + 59) if b + 59 < len(dates) and dates[b + 59] <= hi else None
        rows.append({
            "kind": x.kind, "ticker": x.ticker, "day": str(x.day.date()), "hour": x.ts.hour, "tost": bool(x.tost),
            "react": str(dates[r]), "buy": str(dates[b]), "sell": str(dates[s]), "b": b, "s": s,
            "divy": p["divy"][q, j], "ret60": p["ret60"][q, j] * 100, "turn20": p["turn20"][q, j],
            "score": sc[q, j], "top": bool(top[q, j]), "react_ret": rr,
            "surge": bool(rr >= 7 and p["V"][r, j] >= 3 * vavg[r, j]) if np.isfinite(rr) else False,
            "ret": got[0], "topix": got[1], "excess": got[0] - COST - got[1], "ex_pool": got[0] - COST - pool[HOLD][b],
            "ex_early": early[0] - COST - early[1] if early else np.nan,
            "ex_60": longer[0] - COST - longer[1] if longer else np.nan,
        })
    log(f"backtest_events: 使った出来事 {len(rows)} 件、使えなかった分 {lost}")
    return pd.DataFrame(rows)


def no_overlap(x: pd.DataFrame) -> pd.DataFrame:
    """同じ銘柄を持っている間に出た次の発表は数えない。"""
    last, keep = {}, []
    for r in x.sort_values(["b", "ticker"]).itertuples():
        ok = r.b > last.get(r.ticker, -1)
        keep.append((r.Index, ok))
        if ok:
            last[r.ticker] = r.s
    ix = [i for i, ok in keep if ok]
    return x.loc[ix]


def stats(x: pd.DataFrame, col: str = "excess", lag: int = NW) -> dict:
    x = x.dropna(subset=[col])
    if x.empty:
        return {"n": 0}
    m = x.groupby(x["buy"].str[:7])[col].mean().sort_index()
    yr = m.groupby(m.index.str[:4]).sum()
    return {"n": len(x), "ret": x["ret"].mean(), "topix": x["topix"].mean(), "mean": x[col].mean(),
            "median": x[col].median(), "win": (x[col] > 0).mean() * 100, "month_mean": m.mean(), "t": nw_t(m.to_numpy(), lag),
            "win_years": int((yr > 0).sum()), "years": len(yr), "first": m[m.index < HALF].mean(), "second": m[m.index >= HALF].mean(),
            "by_year": yr.round(1).to_dict()}


def calendar_time(p: dict, topix: tuple, x: pd.DataFrame) -> dict:
    """検算: 持っている株を毎日同じ額ずつ持った場合の、TOPIX との差（日ごと → 月の合計 → t 値）。"""
    td, to, tc, tdiv = topix
    n = len(p["dates"])
    tot, cnt = np.zeros(n), np.zeros(n)
    for r in x.itertuples():
        j = p["col"][r.ticker]
        c = p["CF"][r.b:r.s + 1, j]
        div = np.diff(p["cum"][r.b:r.s + 2, j])
        prev = np.r_[p["O"][r.b, j], c[:-1]]
        d = (c + np.r_[0, div[1:]]) / prev - 1
        d[0] -= COST / 200
        d[-1] -= COST / 200
        tot[r.b:r.s + 1] += d
        cnt[r.b:r.s + 1] += 1
    ix = np.searchsorted(td, p["dates"])
    tr = np.full(n, np.nan)
    for i in range(1, n):
        k = ix[i]
        tr[i] = (tc[k] + paid(tdiv, TOPIX_ETF, td[k - 1], td[k])) / tc[k - 1] - 1
    on = (cnt > 0) & np.isfinite(tr)
    ex = pd.Series((tot[on] / cnt[on] - tr[on]) * 100, index=pd.DatetimeIndex(p["dates"][on]))
    m = ex.groupby(ex.index.to_period("M")).sum()
    return {"days": int(on.sum()), "held": cnt[on].mean(), "month": m.mean(), "t": nw_t(m.to_numpy(), 1),
            "per_year": ex.mean() * 245}


def profile(p: dict, topix: tuple, x: pd.DataFrame, before: int = 5, after: int = 31) -> pd.Series:
    """発表の前後の、TOPIX との差の積み上げ（平均、%）。0 が発表を受けて最初に取引できる日。"""
    td, to, tc, _ = topix
    tx = pd.Series(tc, index=td).reindex(p["dates"]).ffill().to_numpy()
    dr = pd.DataFrame(p["CF"]).pct_change(fill_method=None).to_numpy() - (tx / np.r_[np.nan, tx[:-1]] - 1)[:, None]
    acc = []
    for r in x.itertuples():
        i, j = r.b - 1, p["col"][r.ticker]
        if i - before >= 0 and i + after < len(p["dates"]):
            acc.append(dr[i - before:i + after + 1, j])
    return pd.Series(np.nancumsum(np.nanmean(acc, axis=0)) * 100, index=range(-before, after + 1))


def verdict(top: dict, every: dict) -> dict:
    """docs/verify_plan_2027-01-01.md の合格の線（案2。自社株買いと増配を別々に判定）。"""
    base = {
        f"1件の差の平均が +{MIN_EDGE:g}% 以上": top["mean"] >= MIN_EDGE,
        "8年のうち5年以上でプラス": top["win_years"] >= 5,
        "前半（2018〜2021）と後半（2022〜2025）の両方でプラス": top["first"] > 0 and top["second"] > 0,
        "選ばずに全部買うより良い": top["mean"] > every["mean"],
    }
    ok = all(base.values())
    level = "合格" if ok and top["t"] >= T_PASS else "有望" if ok and top["t"] >= T_HOPE else "不合格"
    return {"checks": {**base, f"t 値 {T_PASS:g} 以上（{T_HOPE:g}〜{T_PASS:g} は有望）": round(float(top["t"]), 2)}, "level": level}


KINDS = {"buyback": "自社株買い", "div_up": "増配"}


def main(argv: list[str]) -> int:
    if argv and argv[0] == "list" and len(argv) == 2:
        download_list(argv[1])
        return 0
    if argv and argv[0] == "titles" and len(argv) == 2:
        show_titles(pd.read_csv(argv[1], dtype=str))
        return 0
    if argv and argv[0] == "run" and len(argv) == 5:
        out = Path(argv[4])
        out.mkdir(parents=True, exist_ok=True)
        topix = topix_series(load_long(argv[2]))
        p = panel(*load_prices(argv[1]), topix[0])
        ev = events(pd.read_csv(argv[3], dtype=str))
        rows = build(p, topix, ev)
        rows.to_csv(out / "verify_events.csv.gz", index=False)
        summary, prof = [], {}
        for kind, jp in KINDS.items():
            k = rows[rows["kind"] == kind]
            has = k.dropna(subset=["score"])
            sets = {"全部（選ばない）": k, "上位3分の1": has[has["top"]], "それ以外": has[~has["top"]],
                    "参考: 上位・急騰を除く": has[has["top"] & ~has["surge"]],
                    "参考: 上位・立会外を除く": has[has["top"] & ~has["tost"]]}
            done = {}
            for name, x in sets.items():
                y = no_overlap(x)
                done[name] = stats(y)
                summary.append({"kind": jp, "set": name, **done[name], "ex_pool": y["ex_pool"].mean()})
                if name in ("全部（選ばない）", "上位3分の1"):
                    c = calendar_time(p, topix, y)
                    summary[-1].update({f"cal_{a}": v for a, v in c.items()})
                    prof[f"{jp}・{name}"] = profile(p, topix, y)
            y = no_overlap(sets["上位3分の1"])
            summary.append({"kind": jp, "set": "参考: 上位・翌朝すぐ買う", **stats(y, "ex_early")})
            summary.append({"kind": jp, "set": "参考: 上位・60営業日持つ", **stats(y, "ex_60", 3)})
            v = verdict(done["上位3分の1"], done["全部（選ばない）"])
            print(f"\n判定（案2・{jp}）")
            for a, b in v["checks"].items():
                print("  ", b if not isinstance(b, (bool, np.bool_)) else ("○" if b else "×"), a)
            print("  →", v["level"])
        s = pd.DataFrame(summary)
        s.to_csv(out / "verify_events_summary.csv", index=False)
        pd.DataFrame(prof).round(3).to_csv(out / "verify_events_profile.csv")
        pd.set_option("display.width", 260, "display.max_columns", 40)
        print(s.drop(columns="by_year").round(2).to_string(index=False))
        for r in summary:
            if r["set"] in ("全部（選ばない）", "上位3分の1"):
                print(r["kind"], r["set"], r.get("by_year"))
        print(pd.DataFrame(prof).round(2).to_string())
        ext = rows.sort_values("excess")
        print("差が大きい出来事（データの誤りの確認）")
        print(pd.concat([ext.head(8), ext.tail(8)])[["kind", "ticker", "day", "buy", "sell", "ret", "topix", "react_ret"]].round(1).to_string(index=False))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
