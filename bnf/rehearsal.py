"""予行演習: AI がまだ知らない 2026年11〜12月の引け前（14:50）の場面を作り、選んだ株の翌朝の寄りまでの成績を出す。

ルールと合格の線は docs/bnf_rehearsal_plan_2027-01-02.md（AI に解かせる前に決めた）。お金は使わない。GitHub Actions の中で動かす:
    python -m bnf.rehearsal index INDEX5.npz                         … 指数の5分足と、1年分の日足を取る
    python -m bnf.rehearsal check DAILY.npz FIVE.npz INDEX5.npz      … 5分足と日足が合っているか（成績は出さない）
    python -m bnf.rehearsal build DAILY.npz FIVE.npz INDEX5.npz OUT  … 場面（AI に渡す）と答え合わせの表
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockbot.data import _one, load_universe

from . import rule
from .features import Bars, load, sectors

NOW, BUY = "14:45", "14:55"                       # 5分足の始まりの時刻。14:45 の足の終わり = 14:50（場面）、14:55 の足の終わり = 15:00（買う値段）
FIRST, LAST = "2026-11-04", "2026-12-29"          # 場面を作る日（翌朝の寄りが分かる日まで）
IDX = ("^N225", "1306.T")
PHI = 0.70                                        # 14:50 までの出来高・売買代金は、ふつう1日の約7割（全部の日で同じ数字を使う）
LIQ, MAIN = 12e8, 40e8                            # 3億円・10億円を、いまの市場の大きさに合わせて4倍にしたもの
TOP, BIG, PICKS, AGENTS, SEED = 25, 30, 20, 4, 20270102
LIMITS = ((100, 30), (200, 50), (500, 80), (700, 100), (1000, 150), (1500, 300), (2000, 400), (3000, 500), (5000, 700), (7000, 1000),
          (10000, 1500), (15000, 3000), (20000, 4000), (30000, 5000), (50000, 7000), (70000, 10000), (100000, 15000), (150000, 30000),
          (200000, 40000), (300000, 50000), (500000, 70000))                  # いまの値幅制限（東証）


def fetch_index(path: str, log=print) -> None:
    import yfinance as yf

    today = pd.Timestamp.now(tz="Asia/Tokyo").normalize().tz_localize(None)
    raw = yf.download(list(IDX), start=str((today - pd.Timedelta(days=59)).date()), end=str((today + pd.Timedelta(days=1)).date()), interval="5m",
                      auto_adjust=False, progress=False, group_by="ticker", threads=1)
    day = yf.download(list(IDX), start="2025-08-01", end=str((today + pd.Timedelta(days=1)).date()), interval="1d", auto_adjust=False,
                      progress=False, group_by="ticker", threads=1)
    out = {}
    for t in IDX:
        f = _one(raw, t).droplevel(1, axis=1)
        ix = pd.DatetimeIndex(f.index)
        ix = (ix if ix.tz is not None else ix.tz_localize("UTC")).tz_convert("Asia/Tokyo").tz_localize(None)
        g = _one(day, t).droplevel(1, axis=1)
        k = t.strip("^").replace(".T", "")
        out[f"t_{k}"], out[f"x_{k}"] = ix.values.astype("datetime64[m]").astype("int64"), f[["Open", "High", "Low", "Close"]].to_numpy(float)
        out[f"d_{k}"], out[f"y_{k}"] = pd.DatetimeIndex(g.index).values.astype("datetime64[D]").astype("int64"), g[["Open", "High", "Low", "Close"]].to_numpy(float)
        log(f"rehearsal: {t} 5分足 {len(f)} 本（{ix.min()}〜{ix.max()}）・日足 {len(g)} 日")
    np.savez_compressed(path, **out)


class Five:
    def __init__(self, path: str, daily):
        with np.load(path) as z:
            self.t = z["times"].astype("datetime64[m]")
            self.tickers = [str(x) for x in z["tickers"]]
            self.x = {k: z[k].astype(np.float64) for k in "OHLCV"}
        self.day = self.t.astype("datetime64[D]")
        self.hm = np.array([str(v)[11:16] for v in self.t])
        # 5分足は分割の割り直しが日足と違うことがあるので、その日の最後の値段どうしの比で日足にそろえる（ふつうは1）
        C = daily.C.reindex(columns=self.tickers)
        self.fix = {}
        for d in np.unique(self.day):
            p = pd.DataFrame(self.x["C"][self.day == d]).ffill().iloc[-1].to_numpy()
            q = C.loc[pd.Timestamp(d)].to_numpy() if pd.Timestamp(d) in C.index else np.full(len(p), np.nan)
            r = q / p
            self.fix[d] = np.where(np.isfinite(r) & (np.abs(np.log(np.where(r > 0, r, 1))) > np.log(1.3)), r, 1.0)

    def upto(self, d, hm: str) -> dict:
        """その日の、その時刻までの足だけから作る。"""
        w = (self.day == np.datetime64(d, "D")) & (self.hm <= hm)
        f = self.fix[np.datetime64(d, "D")]
        o, h, lo, c, v = (self.x[k][w] for k in "OHLCV")
        last = pd.DataFrame(c).ffill().iloc[-1].to_numpy() if len(c) else np.full(len(self.tickers), np.nan)
        first = pd.DataFrame(o).bfill().iloc[0].to_numpy() if len(o) else last
        with np.errstate(all="ignore"):
            return {"open": first * f, "high": np.nanmax(h, axis=0) * f, "low": np.nanmin(lo, axis=0) * f, "last": last * f,
                    "vol": np.nansum(v, axis=0) / f, "tov": np.nansum(c * v, axis=0)}


def check(daily: str, five: str, index: str, log=print) -> None:
    b = load(daily, log, fix=False)
    f = Five(five, b)
    days = [d for d in np.unique(f.day)]
    log(f"check: 5分足 {len(f.tickers)} 銘柄 × {len(days)} 日（{days[0]}〜{days[-1]}）、時刻 {sorted(set(f.hm))[:3]}…{sorted(set(f.hm))[-4:]}")
    rows = []
    for d in days:
        full, now = f.upto(d, "15:59"), f.upto(d, NOW)
        k = pd.Timestamp(d)
        D = {x: getattr(b, x).loc[k].reindex(f.tickers).to_numpy() for x in "OHLCV"}
        ok = np.isfinite(full["last"]) & np.isfinite(D["C"]) & (D["V"] > 0)
        dif = lambda a, c: float(np.nanmean(np.abs(a[ok] / c[ok] - 1) < 0.002))
        rows.append((d, int(ok.sum()), dif(full["last"], D["C"]), dif(full["open"], D["O"]), dif(full["high"], D["H"]), dif(full["low"], D["L"]),
                     float(np.nanmedian(full["vol"][ok] / D["V"][ok])), float(np.nanmedian(now["vol"][ok] / D["V"][ok])),
                     float(np.nanmedian(now["tov"][ok] / (D["C"] * D["V"])[ok])), int((f.fix[d] != 1).sum())))
    r = pd.DataFrame(rows, columns=["day", "n", "終値が合う", "始値", "高値", "安値", "出来高の比(1日)", "出来高の比(14:50まで)", "代金の比(14:50まで)", "割り直し"])
    log(r.round(3).to_string(index=False))
    tov = (b.C * b.V)[FIRST:"2026-12-30"]
    log(f"check: 1日の売買代金の合計（兆円） 中央値 {tov.sum(axis=1).median() / 1e12:.2f}、10億円以上の銘柄 {(tov >= 1e9).sum(axis=1).median():.0f}・"
        f"30億 {(tov >= 3e9).sum(axis=1).median():.0f}・50億 {(tov >= 5e9).sum(axis=1).median():.0f}・100億 {(tov >= 1e10).sum(axis=1).median():.0f}"
        f"（出来高のある銘柄 {(b.V[FIRST:] > 0).sum(axis=1).median():.0f}）")
    with np.load(index) as z:
        for k in ("N225", "1306"):
            t, x = z[f"t_{k}"].astype("datetime64[m]"), z[f"x_{k}"]
            dd = np.unique(t.astype("datetime64[D]"))
            log(f"check: 指数 {k} 5分足 {len(dd)} 日・1日 {len(t) / len(dd):.0f} 本、欠け {int(np.isnan(x).any(axis=1).sum())}")


def width(prev: np.ndarray) -> np.ndarray:
    return np.select([prev < t for t, _ in LIMITS], [float(w) for _, w in LIMITS], np.nan)


def snap(b: Bars, f5: Five, sec: pd.Series, d) -> pd.DataFrame:
    """14:50 の時点で分かる形（前の日までの日足・今日の始値・14:50 までの5分足だけを使う）。"""
    k = pd.Timestamp(d)
    i, t = b.C.index.get_loc(k), f5.tickers
    C, H, V, O = (getattr(b, x).reindex(columns=t) for x in ("C", "H", "V", "O"))
    now, noon, two = f5.upto(d, NOW), f5.upto(d, "11:25"), f5.upto(d, "13:55")
    prev = C.iloc[max(0, i - 5):i].ffill().iloc[-1].to_numpy()
    o, last = O.iloc[i].to_numpy(), now["last"]
    hi, lo = np.fmax(now["high"], o), np.fmin(now["low"], o)
    fac = b.factor.reindex(columns=t).iloc[i].to_numpy()
    past = C.iloc[i - 24:i]
    with np.errstate(all="ignore"):
        u = pd.DataFrame({
            "sec": sec.reindex(t).to_numpy(), "px": last * fac, "gap": o / prev - 1, "noon": noon["last"] / prev - 1, "two": two["last"] / prev - 1,
            "ret1": last / prev - 1, "pos": np.where(hi > lo, (last - lo) / (hi - lo), np.nan),
            "ret5": last / C.iloc[i - 5].to_numpy() - 1, "ret20": last / C.iloc[i - 20].to_numpy() - 1,
            "dev25": np.where(past.notna().sum().to_numpy() >= 22, last / ((past.sum().to_numpy() + last) / (past.notna().sum().to_numpy() + 1)) - 1, np.nan),
            "hi60": last / np.fmax(H.iloc[i - 59:i].max().to_numpy(), hi) - 1, "hi20": last / np.fmax(H.iloc[i - 19:i].max().to_numpy(), hi) - 1,
            "vr": now["vol"] / PHI / V.iloc[i - 25:i].where(lambda x: x > 0).mean().to_numpy(),
            "tov": now["tov"] / PHI, "shares": now["vol"] / PHI / fac,
            "stop": last * fac >= (prev * fac + width(prev * fac)) * 0.9999}, index=t)
    lim = width(prev * fac) * 1.01 + 1
    odd = (np.abs(last - prev) * fac > lim) | (np.abs(o - prev) * fac > lim)              # 値幅制限を超える動き = 日足と5分足の割り直しの食い違い
    return u[np.isfinite(u["ret1"]) & (now["vol"] > 0) & ~odd & (u["px"] >= 1)]          # 株価が1円未満 = 分割の比率の誤り


def conditions(u: pd.DataFrame) -> pd.Series:
    """6つの条件（売買代金だけ、いまの市場の大きさに合わせて読みかえる）。"""
    return rule.conditions(u.assign(tov=u["tov"] * 1e9 / MAIN)).sum(axis=1)


def choose(u: pd.DataFrame) -> pd.DataFrame:
    """候補: 上がっている株の、値上がり率・出来高・売買代金のそれぞれ上位25。順位は、見込みの売買代金が12億円以上の株の中で数える。

    上がっている株が3割に満たない日は、売買代金の上位30も（下がっていても）入れる。急落で買うのは大型株なので。
    """
    x = u[u["tov"] >= LIQ].copy()
    x["sret"] = rule.sector_mean(x)
    x["k"], x["score"] = conditions(x), rule.score(x)
    for c, n in (("ret1", "r_up"), ("shares", "r_sh"), ("tov", "r_tov")):
        x[n] = x[c].rank(ascending=False, method="first").astype(int)
    y = x[(x["ret1"] > 0) & ~x["stop"]]
    keep = set()
    for c in ("ret1", "shares", "tov"):
        keep |= set(y.sort_values(c, ascending=False).index[:TOP])
    if (x["ret1"] > 0).mean() < 0.3:
        keep |= set(x[~x["stop"]].sort_values("tov", ascending=False).index[:BIG])
    return x.loc[[t for t in x.index if t in keep]]


def machine(c: pd.DataFrame) -> list:
    """点数だけで選ぶ20銘柄（5つ以上に合うものが先）。"""
    return c.assign(a=c["k"] >= 5).sort_values(["a", "score"], ascending=False).index[:PICKS].tolist()


def pc(x, n: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) or abs(x) > 5 else f"{x * 100:+.{n}f}"


def market_text(b: Bars, ix: dict, u: pd.DataFrame, d) -> str:
    k = pd.Timestamp(d)
    t, x = ix["t_N225"].astype("datetime64[m]"), ix["x_N225"]
    w = (t.astype("datetime64[D]") == np.datetime64(d, "D")) & (np.array([str(v)[11:16] for v in t]) <= NOW)
    o, h, lo, now = x[w, 0][0], np.nanmax(x[w, 1]), np.nanmin(x[w, 2]), x[w, 3][-1]
    days = pd.DatetimeIndex(ix["d_N225"].astype("datetime64[D]"))
    y = pd.DataFrame(ix["y_N225"], index=days, columns=["O", "H", "L", "C"])
    y = y[(y.index < k) & y["C"].notna()]
    c = y["C"]
    ma_now, ma_5 = (c.iloc[-24:].sum() + now) / 25, c.iloc[-29:-4].mean()
    dev = c / c.rolling(25).mean() - 1
    p = c.iloc[-1]
    us = {}
    yday = c.index[-1]
    for s, n in (("^GSPC", "S&P500"), ("^IXIC", "ナスダック")):
        z = b.index[s]["Close"]
        us[n] = z[z.index < k].iloc[-1] / z[z.index < yday].iloc[-1] - 1
    g = u[u["tov"] >= LIQ]
    return "\n".join([
        f"- 前の晩の米国: " + "、".join(f"{n} {pc(v)}%" for n, v in us.items()),
        f"- 日経平均（14:50）: 前の日の引けから {pc(now / p - 1)}%（寄り {pc(o / p - 1)}%・高値 {pc(h / p - 1)}%・安値 {pc(lo / p - 1)}%）",
        f"- 日経平均の位置: 5日で {pc(now / c.iloc[-5] - 1)}%、20日で {pc(now / c.iloc[-20] - 1)}%、25日線から {pc(now / ma_now - 1)}%"
        f"（線の向きは5日で {pc(ma_now / ma_5 - 1)}%）、60日の高値から {pc(now / max(y['H'].iloc[-59:].max(), h) - 1)}%",
        f"- 25日線からの乖離で、直近1年のいちばん深い所（きのうまで）: {pc(dev.iloc[-250:].min())}%",
        f"- 売買代金の多い {len(g)} 銘柄: 上がっている株 {(g['ret1'] > 0).mean():.0%}、1銘柄の平均 {pc(g['ret1'].mean())}%、25日線から20%以上下の株 {(g['dev25'] <= -.2).mean():.1%}"])


def sector_text(u: pd.DataFrame) -> str:
    g = u[(u["tov"] >= LIQ / 4) & (u["sec"] != "不明")].groupby("sec")
    t = pd.DataFrame({"n": g.size(), "r": g["ret1"].mean(), "up": g["ret1"].apply(lambda s: (s > 0).mean()), "vr": g["vr"].median(), "r5": g["ret5"].mean()})
    t = t[t["n"] >= 4].sort_values("r", ascending=False)
    line = lambda r: f"{r.Index} {pc(r.r)}%（上がり {r.up:.0%}・出来高 {r.vr:.1f}倍・5日 {pc(r.r5)}%）"
    return "- 強い順: " + "／".join(line(r) for r in t.head(8).itertuples()) + "\n- 弱いほう: " + "／".join(line(r) for r in t.tail(2).itertuples())


def table(c: pd.DataFrame, labels: list) -> str:
    rows = ["|番号|業種|株価|寄り|前場|14時|いま|位置|5日|20日|25日線|60日高値|出来高|代金|順位|条件|", "|" + "---|" * 16]
    for n, (_, r) in zip(labels, c.iterrows()):
        rows.append("|" + "|".join([n, r["sec"], f"{r['px']:,.0f}", pc(r["gap"]), pc(r["noon"]), pc(r["two"]), pc(r["ret1"]),
                                    "—" if not np.isfinite(r["pos"]) else f"{r['pos']:.2f}", pc(r["ret5"], 0), pc(r["ret20"], 0), pc(r["dev25"], 0), pc(r["hi60"], 0),
                                    "—" if not np.isfinite(r["vr"]) else f"{r['vr']:.1f}", f"{r['tov'] / 1e8:,.0f}", f"{r['r_up']}/{r['r_sh']}/{r['r_tov']}", f"{r['k']}"]) + "|")
    return "\n".join(rows)


HEAD = """# 予行演習の場面（{n}問）

本当にあった日の、14:50（引けの40分前）の場面。銘柄名・日付・指数の水準は伏せてある。1問ずつ別の日で、順番は混ぜてある。
ほかの問の中身を使わず、1問ごとに、その場面だけで決める。

## 読み方

- 値動きは全部、前の日の引けからの%。「寄り」「前場」（前場の引け）「14時」「いま」（14:50）は、その時刻の値。「位置」は今日の値幅の中の場所（1.00 が高値）。
- 「出来高」は、直近25日の平均の何倍になりそうか。「代金」は、1日の売買代金の見込み（億円）。
- 「順位」は、値上がり率／出来高（株数）／売買代金の順位。「条件」は、手順3の6つの条件に合った数。
- **いまの市場は当時の約4倍の大きさ**なので、手順3の「10億円」は40億円、「3億円」は12億円に読みかえてある（「条件」の数も、そうして数えた）。
- 候補は、上がっている株のうち、3つのランキングの上位にいるもの。上がっている株が3割に満たない日は、売買代金の上位30（下がっている株もふくむ）も入れてある。
  12億円未満の株と、ストップ高で買えない株は除いてある。

## 答え方

持っている株は、どの問でも「なし」。引けの前に買い、あすの朝の寄りで全部売る。1問につき、次の3つを決める。

- "regime": "急落"・"上げ"・"ふつう"・"下げ" のどれか（手順2）
- "hold": 資産の何%を持ち越すか（0〜90 の数。休むなら 0）
- "picks": 買いたい順に、ちょうど20銘柄の番号。**休む日（hold が 0）でも、買うとしたらの20銘柄を必ず選ぶ**

```json
{{"{q}": {{"regime": "ふつう", "hold": 40, "picks": ["07", "31", …20個]}}, …}}
```
"""


def build(daily: str, five: str, index: str, out: Path, log=print) -> None:
    b = load(daily, log, fix=False)
    f5 = Five(five, b)
    with np.load(index) as z:
        ix = {k: z[k] for k in z.files}
    sec = sectors(load_universe(), b.tickers)
    days = [d for d in np.unique(f5.day) if np.datetime64(FIRST) <= d <= np.datetime64(LAST)]
    rng = np.random.default_rng(SEED)
    who = {d: i % AGENTS for i, d in enumerate(days)}                         # 1つの AI には、とびとびの日を渡す
    order = [d for a in range(AGENTS) for d in rng.permutation([x for x in days if who[x] == a])]
    qid = {d: f"Q{i + 1:02d}" for i, d in enumerate(order)}
    topix_t, topix_x = ix["t_1306"].astype("datetime64[m]"), ix["x_1306"]
    topix_d = pd.DataFrame(ix["y_1306"], index=pd.DatetimeIndex(ix["d_1306"].astype("datetime64[D]")), columns=["O", "H", "L", "C"])
    parts, keys, nights = {a: [] for a in range(AGENTS)}, [], []
    for d in order:
        u = snap(b, f5, sec, d)
        c = choose(u)
        c = c.loc[rng.permutation(c.index)]
        labels = [f"{i + 1:02d}" for i in range(len(c))]
        parts[who[d]].append(f"\n## {qid[d]}\n\n■地合い\n{market_text(b, ix, u, d)}\n\n■業種（1銘柄の平均）\n{sector_text(u)}\n\n■候補\n{table(c, labels)}\n")
        # ここから下は答え合わせ（場面には出さない）
        k = pd.Timestamp(d)
        i = b.C.index.get_loc(k)
        nx = b.C.index[i + 1]
        buy, early = f5.upto(d, BUY)["last"], f5.upto(np.datetime64(nx.date()), "09:10")["last"]
        r = pd.DataFrame({"buy": buy, "r_open": b.O.loc[nx].reindex(f5.tickers).to_numpy() / buy - 1, "r_0915": early / buy - 1,
                          "r_close": b.C.loc[nx].reindex(f5.tickers).to_numpy() / buy - 1}, index=f5.tickers)
        fa = b.factor.reindex(columns=f5.tickers).loc[nx].to_numpy()
        pc_ = b.C.reindex(columns=f5.tickers).iloc[i].to_numpy() * fa                     # 次の日の値幅制限を超える始値は、データの誤りとして数えない
        r.loc[np.abs(b.O.loc[nx].reindex(f5.tickers).to_numpy() * fa - pc_) > width(pc_) * 1.01 + 1, ["r_open", "r_0915", "r_close"]] = np.nan
        m = set(machine(c))
        for n, (t, x) in zip(labels, c.iterrows()):
            keys.append((qid[d], who[d] + 1, k.date(), n, t, x["sec"], int(x["k"]), round(x["score"], 4), int(t in m), *r.loc[t].round(6)))
        liq = u.index[(u["tov"] >= LIQ) & ~u["stop"]]
        w = (topix_t.astype("datetime64[D]") == d) & (np.array([str(v)[11:16] for v in topix_t]) <= BUY)
        p = topix_x[w, 3][-1]
        nights.append((qid[d], who[d] + 1, k.date(), nx.date(), len(c), len(liq), r.loc[liq, "r_open"].mean(), r.loc[liq, "r_0915"].mean(), r.loc[liq, "r_close"].mean(),
                       r.loc[c.index, "r_open"].mean(), topix_d["O"].loc[nx] / p - 1, topix_d["C"].loc[nx] / p - 1, p))
    out.mkdir(parents=True, exist_ok=True)
    for a in range(AGENTS):
        q = [qid[d] for d in order if who[d] == a]
        (out / f"bnf_rehearsal_scene_{a + 1}.md").write_text(HEAD.format(n=len(q), q=q[0]) + "".join(parts[a]), encoding="utf-8")
    key = pd.DataFrame(keys, columns=["q", "ai", "day", "n", "ticker", "sec", "k", "score", "machine", "buy", "r_open", "r_0915", "r_close"])
    night = pd.DataFrame(nights, columns=["q", "ai", "day", "next", "cands", "liquid", "mkt_open", "mkt_0915", "mkt_close", "cand_open", "topix_open", "topix_close", "topix_1500"])
    key.drop(columns="buy").to_csv(out / "bnf_rehearsal_key.csv", index=False)               # 株価そのものは書き出さない
    night.to_csv(out / "bnf_rehearsal_nights.csv", index=False)
    log(f"rehearsal: 場面 {len(order)}・候補 {night['cands'].min()}〜{night['cands'].max()}（真ん中 {night['cands'].median():.0f}）・市場の平均に使う銘柄 {night['liquid'].median():.0f}")
    log(f"rehearsal: 成績が空の候補 {int(key['r_open'].isna().sum())}・±30%を超える候補 {int((key['r_open'].abs() > 0.3).sum())}（値は見ない）")


def _t(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 and x.std(ddof=1) > 0 else np.nan


def score(key: pd.DataFrame, nights: pd.DataFrame, reply: dict, cost: float = 0.001, broken: tuple = ()) -> tuple[pd.DataFrame, dict]:
    """1晩ごとの成績と、決めておいた線とのくらべ。reply は {"Q01": {"regime", "hold", "picks"}, …}。broken は外して数える銘柄（計画の追記2）。"""
    if broken:
        key = key[~key["ticker"].isin(broken)].copy()
        r = key.assign(a=key["k"] >= 5).sort_values(["q", "a", "score"], ascending=[True, False, False]).groupby("q").head(PICKS).index
        key["machine"] = key.index.isin(r).astype(int)
    k = key.set_index(["q", "n"])
    rows = []
    for _, x in nights.sort_values("day").iterrows():
        a = reply.get(x["q"], {})
        seen: list = []
        for n in [str(v).zfill(2) for v in a.get("picks", [])]:
            if n not in seen and (x["q"], n) in k.index:
                seen.append(n)
        g = k.loc[[(x["q"], n) for n in seen[:PICKS]]]
        m = key[(key["q"] == x["q"]) & (key["machine"] == 1)]
        rows.append({"day": x["day"], "q": x["q"], "ai": x["ai"], "regime": a.get("regime", ""), "hold": float(np.clip(float(a.get("hold", 0)), 0, 90)) / 100,
                     "n": len(g), "same": len(set(g["ticker"]) & set(m["ticker"])),
                     "ai_open": g["r_open"].mean(), "ai10_open": g["r_open"].head(10).mean(), "ai_0915": g["r_0915"].mean(), "ai_close": g["r_close"].mean(),
                     "mach_open": m["r_open"].mean(), "mach_close": m["r_close"].mean(), "cand_open": x["cand_open"], "mkt_open": x["mkt_open"],
                     "mkt_0915": x["mkt_0915"], "mkt_close": x["mkt_close"], "topix_open": x["topix_open"], "topix_1500": x["topix_1500"]})
    d = pd.DataFrame(rows)
    d["edge"], d["port"] = d["ai_open"] - d["mkt_open"], d["hold"] * (d["ai_open"] - cost)
    topix = d["topix_1500"].iloc[-1] * (1 + d["topix_open"].iloc[-1]) / d["topix_1500"].iloc[0] - 1
    total = float((1 + d["port"]).prod() - 1)
    r = {"nights": len(d), "bad_answers": int((d["n"] < np.minimum(PICKS, d["q"].map(key.groupby("q").size()))).sum()),
         "A_edge": float(d["edge"].mean()), "A_t": _t(d["edge"]), "A_win": float((d["edge"] > 0).mean()),
         "ai_open": float(d["ai_open"].mean()), "mkt_open": float(d["mkt_open"].mean()), "mach_open": float(d["mach_open"].mean()),
         "cand_open": float(d["cand_open"].mean()), "ai_vs_mach": float((d["ai_open"] - d["mach_open"]).mean()), "ai_vs_mach_t": _t(d["ai_open"] - d["mach_open"]),
         "mach_vs_mkt": float((d["mach_open"] - d["mkt_open"]).mean()), "mach_vs_mkt_t": _t(d["mach_open"] - d["mkt_open"]),
         "ai10_vs_mkt": float((d["ai10_open"] - d["mkt_open"]).mean()), "ai10_vs_mkt_t": _t(d["ai10_open"] - d["mkt_open"]),
         "ai_0915_vs_mkt": float((d["ai_0915"] - d["mkt_0915"]).mean()), "ai_close": float(d["ai_close"].mean()), "mkt_close": float(d["mkt_close"].mean()),
         "ai_close_vs_mkt_t": _t(d["ai_close"] - d["mkt_close"]),
         "B_total": total, "topix_total": float(topix), "full_total": float((1 + 0.9 * (d["ai_open"] - cost)).prod() - 1),
         "mkt_total": float((1 + 0.9 * (d["mkt_open"] - cost)).prod() - 1), "hold_mean": float(d["hold"].mean())}
    r["A"] = bool(r["A_edge"] >= 0.001 and r["A_t"] >= 2.0)
    r["B"] = bool(total > topix and total > 0)
    return d, r


def main(argv: list[str]) -> int:
    pd.set_option("display.width", 220, "display.max_columns", 30)
    if argv[0] == "index":
        fetch_index(argv[1])
    elif argv[0] == "check":
        check(*argv[1:4])
    elif argv[0] == "build":
        build(argv[1], argv[2], argv[3], Path(argv[4]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
