"""フィボナッチ23.6%の枠の過去の当てはめ。判定は本番（stockbot/fib.py）と同じで、日報のルールで答え合わせする。

GitHub Actions の中で動かす（.github/workflows/backtest.yml）:
    python -m stockbot.backtest_fib run HIST.npz OUTDIR [最初の日 最後の日]

決めごと（docs/trend_fib_plan_2026-12-22.md）:
- 日報の日 D の候補は、D の前の営業日 t までの日足で作る。足切りは日報と同じ（20日平均売買代金・ATR・4か月に60本。
  stockbot/backtest.py の judge と同じ式）。決算の前後の除外はしない（過去の決算日が手に入らない）。
- ジグザグは本番と同じく、t までの直近 lookback 本（245本）だけで回す（classify_windows。本番の classify_all を
  日ごとに回したのと同じ結果になることを tests/test_backtest_fib.py で確かめている）。
- その波で初めて「来た」「来そう」に入った銘柄を、来た → 来そう、23.6% に近い順に並べ、上から max_list 銘柄。
- 答え合わせ: IN目安 = 23.6%の線の指値（5営業日のうちに届けば買い）、目標 = 50%の線、損切り = 下値の1%下、
  20営業日（stockbot/backtest.py の evaluate と同じ）。同じ日数の TOPIX（1306.T）と比べる。
- 今の銘柄リストだけ（上場廃止の銘柄は入らない）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import fib
from .backtest import ST_SL, ST_TIME, ST_TP, TOPIX_ETF, drop_holidays, evaluate, judge, load, ticker_days
from .config import CFG

R = CFG["run"]
FIRST_DAY, LAST_DAY = "2018-01-04", "2025-12-25"


def classify_windows(c: np.ndarray, s: dict | None = None) -> dict:
    """各日 t について、直近 lookback 本（足りなければ全部）だけで fib.classify_all を回したときの、t の結果。

    窓ごとのジグザグを、窓の位置をそろえて numpy でまとめて進める（1本ずつ回すより速い）。
    戻り値は配列の dict（low_i・high_i は c の中の位置。波が無ければ −1）: low_i, high_i, pos, kind, first。
    """
    s = s or fib.settings()
    c = np.asarray(c, dtype=float)
    n = len(c)
    W = int(s["lookback"])
    out = {"low_i": np.full(n, -1), "high_i": np.full(n, -1), "pos": np.full(n, np.nan),
           "kind": np.zeros(n, dtype=int), "first": np.zeros(n, dtype=bool)}
    # 窓が lookback 本に満たない最初の日々は、そのまま回す（上場して1年たたない銘柄など）
    for t in range(min(W - 1, n)):
        res = fib.classify_all(c[:t + 1], s)
        for k in out:
            out[k][t] = res[k][t]
    if n < W:
        return out
    r, lv, band, near = float(s["zigzag"]), float(s["level"]), float(s["band"]), float(s["near_level"])
    fd = int(s["falling_days"])
    K = n - W + 1                      # 窓 k は c[k : k + W]（最後の日は k + W − 1）
    base = np.arange(K)
    state = np.zeros(K, dtype=np.int8)
    mx_v, mn_v = c[:K].copy(), c[:K].copy()
    mx_i, mn_i = base.copy(), base.copy()
    up_low = np.full(K, -1)
    hi_v = np.zeros(K)
    hi_i = np.full(K, -1)
    dn_high = np.full(K, -1)
    dn_low = np.full(K, -1)
    lo_v = np.zeros(K)
    lo_i = np.full(K, -1)
    hist_wl = np.full((W, K), -1, dtype=np.int64)
    hist_wh = np.full((W, K), -1, dtype=np.int64)
    hist_kind = np.zeros((W, K), dtype=np.int8)
    p = np.full(K, np.nan)
    for j in range(W):
        i = base + j
        x = c[j:j + K]
        m0, m1, m2 = state == 0, state == 1, state == -1
        u = m0 & (x > mx_v)
        mx_v[u], mx_i[u] = x[u], i[u]
        u = m0 & (x < mn_v)
        mn_v[u], mn_i[u] = x[u], i[u]
        go_up = m0 & (x >= mn_v * (1 + r))
        go_dn = m0 & ~go_up & (x <= mx_v * (1 - r))
        new_hi = m1 & (x > hi_v)
        conf_hi = m1 & ~new_hi & (x <= hi_v * (1 - r))
        new_lo = m2 & (x < lo_v)
        conf_lo = m2 & ~new_lo & (x >= lo_v * (1 + r))
        # 0 → 上げ・下げ
        state[go_up] = 1
        up_low[go_up], hi_v[go_up], hi_i[go_up] = mn_i[go_up], x[go_up], i[go_up]
        state[go_dn] = -1
        dn_high[go_dn], dn_low[go_dn], lo_v[go_dn], lo_i[go_dn] = mx_i[go_dn], -1, x[go_dn], i[go_dn]
        # 上げ中
        hi_v[new_hi], hi_i[new_hi] = x[new_hi], i[new_hi]
        state[conf_hi] = -1
        dn_high[conf_hi], dn_low[conf_hi] = hi_i[conf_hi], up_low[conf_hi]
        lo_v[conf_hi], lo_i[conf_hi] = x[conf_hi], i[conf_hi]
        # 下げ中
        lo_v[new_lo], lo_i[new_lo] = x[new_lo], i[new_lo]
        state[conf_lo] = 1
        up_low[conf_lo], hi_v[conf_lo], hi_i[conf_lo] = lo_i[conf_lo], x[conf_lo], i[conf_lo]
        # 最後の上げの波
        wl = np.where(state == 1, up_low, np.where(state == -1, dn_low, -1))
        wh = np.where(state == 1, hi_i, np.where(state == -1, dn_high, -1))
        valid = (wl >= 0) & (wh > wl)
        lo = c[np.clip(wl, 0, None)]
        hi = c[np.clip(wh, 0, None)]
        with np.errstate(divide="ignore", invalid="ignore"):
            valid &= (hi / lo - 1 >= s["min_swing"]) & (i - wh <= s["max_high_age"]) & (i - wl <= s["max_low_age"])
            pj = (x - lo) / (hi - lo)
        kita = valid & (pj >= lv - band) & (pj <= lv + band)
        prev = c[np.clip(i - fd, 0, None)]
        kisou = valid & ~kita & (pj > lv + band) & (pj <= near) & (j >= fd) & (x < prev)
        hist_wl[j] = np.where(valid, wl, -1)
        hist_wh[j] = np.where(valid, wh, -1)
        hist_kind[j] = np.where(kita, fib.KITA, np.where(kisou, fib.KISOU, 0))
        if j == W - 1:
            p = np.where(valid, pj, np.nan)
    kind = hist_kind[W - 1].astype(int)
    wl, wh = hist_wl[W - 1], hist_wh[W - 1]
    seen = ((hist_kind[:W - 1] == kind) & (hist_wl[:W - 1] == wl) & (hist_wh[:W - 1] == wh)).any(axis=0)
    t = base + W - 1
    out["kind"][t] = kind
    out["first"][t] = (kind > 0) & ~seen
    out["low_i"][t] = wl
    out["high_i"][t] = wh
    out["pos"][t] = p
    return out


def signals(h: dict, universe: pd.DataFrame, first_day: str, last_day: str, s: dict | None = None,
            log=print) -> tuple[pd.DataFrame, dict]:
    """足切りを通り、その波で初めて「来た」「来そう」に入った銘柄と日（全部）。戻り値: (表, 銘柄 → 日足)。"""
    s = s or fib.settings()
    dates = h["dates"]
    col = {t: j for j, t in enumerate(h["tickers"])}
    report_next = np.empty(len(dates), dtype="datetime64[D]")
    report_next[:-1] = dates[1:]
    report_next[-1] = np.datetime64("NaT")
    fd, ld = np.datetime64(first_day), np.datetime64(last_day)
    uni = universe[universe["ticker"].isin(col)].reset_index(drop=True)
    rows, per = [], {}
    t0 = time.time()
    for ui, row in uni.iterrows():
        t = row["ticker"]
        j = col[t]
        ok = np.isfinite(h["C"][:, j]) & np.isfinite(h["O"][:, j])
        if ok.sum() < 75:
            continue
        d = dates[ok]
        o_, h_, l_, c_, v_ = (h[k][ok, j] for k in ("O", "H", "L", "C", "V"))
        base = judge(t, ticker_days(t, d, o_, h_, l_, c_, v_, report_next[ok]))["base"].to_numpy()
        in_range = (d >= fd) & (d <= ld)
        if not (base & in_range).any():
            continue
        per[t] = (d, o_, h_, l_, c_)
        res = classify_windows(c_, s)
        hit = np.flatnonzero(base & in_range & (res["kind"] > 0) & res["first"])
        for k in hit:
            wl, wh = int(res["low_i"][k]), int(res["high_i"][k])
            low, high = float(c_[wl]), float(c_[wh])
            rows.append({"data_date": str(d[k]), "report_day": str(report_next[ok][k]), "ticker": t,
                         "name": row["name"], "sector": row["sector"], "kind": fib.KIND_NAMES[int(res["kind"][k])],
                         "pos": float(res["pos"][k]), "low": low, "high": high, "low_date": str(d[wl]),
                         "high_date": str(d[wh]), "swing": high / low - 1, "price": float(c_[k]),
                         **fib.levels(low, high, s)})
        if ui % 500 == 0:
            log(f"backtest_fib: {ui}/{len(uni)} 銘柄（{time.time() - t0:.0f}秒）")
    log(f"backtest_fib: 判定おわり（{time.time() - t0:.0f}秒）。初めて入った日 {len(rows)}")
    return pd.DataFrame(rows), per


def run(h: dict, universe: pd.DataFrame, first_day: str = FIRST_DAY, last_day: str = LAST_DAY,
        s: dict | None = None, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """戻り値: (日報に出る上位の候補の結果, 初めて入った全部の結果)。"""
    s = s or fib.settings()
    sig, per = signals(h, universe, first_day, last_day, s, log)
    if sig.empty:
        return sig, sig
    col = {t: j for j, t in enumerate(h["tickers"])}
    tj = col[TOPIX_ETF]
    ok = np.isfinite(h["C"][:, tj])
    topix = pd.DataFrame({"open": h["O"][ok, tj], "close": h["C"][ok, tj]}, index=pd.DatetimeIndex(h["dates"][ok]))
    hold, fill_days = R["hold_days"], R["fill_days"]

    def ev(r):
        d, o_, h_, l_, c_ = per[r["ticker"]]
        st = int(np.searchsorted(d, np.datetime64(r["report_day"], "D"), side="left"))
        status, fi, fill, ei, ex = evaluate(o_, h_, l_, c_, st, r["entry"], r["tp"], r["sl"], False, hold, fill_days)
        done = status in (ST_TP, ST_SL, ST_TIME)
        ret = (ex / fill - 1) * 100 if done else np.nan
        tpx = np.nan
        if done:
            a, b = pd.Timestamp(d[fi]), pd.Timestamp(d[ei])
            if a in topix.index and b in topix.index:
                tpx = (topix.at[b, "close"] / topix.at[a, "open"] - 1) * 100
        simple = tpx_s = np.nan
        if st + hold - 1 < len(c_):
            simple = (c_[st + hold - 1] / o_[st] - 1) * 100
            a, b = pd.Timestamp(d[st]), pd.Timestamp(d[st + hold - 1])
            if a in topix.index and b in topix.index:
                tpx_s = (topix.at[b, "close"] / topix.at[a, "open"] - 1) * 100
        return {"status": status, "fill_date": str(d[fi]) if fi >= 0 else "", "exit_date": str(d[ei]) if done else "",
                "ret": ret, "days": (ei - fi + 1) if done else np.nan, "topix": tpx, "simple": simple,
                "topix_simple": tpx_s}

    t0 = time.time()
    res = pd.DataFrame([ev(r) for r in sig.to_dict("records")], index=sig.index)
    allr = pd.concat([sig, res], axis=1)
    allr["order"] = allr["kind"].map({fib.KIND_NAMES[fib.KITA]: 0, fib.KIND_NAMES[fib.KISOU]: 1})
    allr["dist"] = (allr["pos"] - s["level"]).abs()
    allr = allr.sort_values(["data_date", "order", "dist", "ticker"], kind="stable")
    allr["rank"] = allr.groupby("data_date").cumcount() + 1
    shown = allr[allr["rank"] <= int(s["max_list"])].copy()
    log(f"backtest_fib: 答え合わせおわり（{time.time() - t0:.0f}秒）。上位 {len(shown)} / 全部 {len(allr)}")
    return shown.drop(columns=["order", "dist"]), allr.drop(columns=["order", "dist"])


def main(argv: list[str]) -> int:
    if argv and argv[0] == "run" and len(argv) in (3, 5):
        from .data import load_universe

        out = Path(argv[2])
        out.mkdir(parents=True, exist_ok=True)
        first_day, last_day = (argv[3], argv[4]) if len(argv) == 5 else (FIRST_DAY, LAST_DAY)
        shown, allr = run(drop_holidays(load(argv[1])), load_universe(), first_day, last_day)
        shown.to_csv(out / "fib_picks.csv.gz", index=False)
        allr.to_csv(out / "fib_all.csv.gz", index=False)
        done = shown[shown["status"].isin([ST_TP, ST_SL, ST_TIME])]
        print(f"backtest_fib: 出した {len(shown)}（{shown['data_date'].nunique()} 日）、終わった {len(done)}、"
              f"1回の平均 {done['ret'].mean():+.2f}%、同じ日数の TOPIX {done['topix'].mean():+.2f}%")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
