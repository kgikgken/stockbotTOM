"""フィボナッチ23.6%の枠の過去の当てはめ。判定は本番（stockbot/fib.py）そのもので、日報のルールで答え合わせする。

GitHub Actions の中で動かす（.github/workflows/backtest.yml）:
    python -m stockbot.backtest_fib run HIST.npz OUTDIR [最初の日 最後の日]

決めごと（docs/rebuild_plan_2026-12-23.md）:
- 日報の日 D の候補は、D の前の営業日 t までの日足で作る。足切りは日報と同じ（20日平均売買代金・ATR・4か月に60本。
  stockbot/backtest.py の judge と同じ式）。決算の前後の除外はしない（過去の決算日が手に入らない）。
- 買う目安を出す「止まった」だけを数える（見張りの来た・来そうは入れない）。
- 判定は本番の fib.signal を、t までの直近 lookback 本（245本）で呼ぶ。全部の日で呼ぶと遅いので、「止まった」に
  なり得ない日を先に外す（may_stop。必要条件だけなので、取りこぼしはない）。
- 下げの途中の RSI が低い順に並べ、上から max_list 銘柄。
- 答え合わせ: IN目安（その日の終値）の指値（5営業日のうちに届けば買い）、目標 = 50%の線、損切り = 下げ止まった所の
  安値の1%下、20営業日（stockbot/backtest.py の evaluate と同じ）。同じ日数の TOPIX（1306.T）と比べる。
- 今の銘柄リストだけ（上場廃止の銘柄は入らない）。
- 組み直す前の版の結果は backtest-results の fib_picks.csv.gz。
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
from .indicators import after_plunge, wilder_rsi

R = CFG["run"]
FIRST_DAY, LAST_DAY = "2018-01-04", "2025-12-25"


def may_stop(o, h, c, v, s: dict) -> np.ndarray:
    """「止まった」になり得る日（必要条件だけ）。

    - 終値が始値と前日の高値を上回り、大商いの急落の直後でない
    - 位置が near_level 以下: 波の高値 H は max_high_age 本以内の終値で、下値 L ≤ H ÷ (1 + min_swing) なので、
      終値 ÷ H は near + (1 − near) ÷ (1 + min_swing) 以下になる
    - 波の高値からの RSI の最低が rsi_max 以下
    """
    span = int(s["max_high_age"]) + 1
    near = float(s["near_level"])
    limit = near + (1 - near) / (1 + float(s["min_swing"]))
    top = pd.Series(c).rolling(span, min_periods=1).max().to_numpy()
    low_rsi = pd.Series(wilder_rsi(c)).rolling(span, min_periods=1).min().to_numpy()
    with np.errstate(invalid="ignore"):
        return ((c > o) & (c > np.r_[np.inf, h[:-1]]) & (c <= top * limit * (1 + 1e-9))
                & (low_rsi <= s["rsi_max"]) & ~after_plunge(c, v))


def signals(h: dict, universe: pd.DataFrame, first_day: str, last_day: str, s: dict | None = None,
            log=print) -> tuple[pd.DataFrame, dict]:
    """足切りを通り、「止まった」になった銘柄と日（全部）。戻り値: (表, 銘柄 → 日足)。"""
    s = s or fib.settings()
    dates = h["dates"]
    col = {t: j for j, t in enumerate(h["tickers"])}
    report_next = np.empty(len(dates), dtype="datetime64[D]")
    report_next[:-1] = dates[1:]
    report_next[-1] = np.datetime64("NaT")
    fd, ld = np.datetime64(first_day), np.datetime64(last_day)
    uni = universe[universe["ticker"].isin(col)].reset_index(drop=True)
    rows, per = [], {}
    W = int(s["lookback"])
    stopped = fib.KIND_NAMES[fib.TOMATTA]
    n_called = 0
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
        for k in np.flatnonzero(base & in_range & may_stop(o_, h_, c_, v_, s)):
            a = max(0, k - W + 1)
            n_called += 1
            sig = fib.signal(o_[a:k + 1], h_[a:k + 1], l_[a:k + 1], c_[a:k + 1], v_[a:k + 1], d[a:k + 1], s)
            if sig and sig["kind"] == stopped:
                per[t] = (d, o_, h_, l_, c_)
                rows.append({"data_date": str(d[k]), "report_day": str(report_next[ok][k]), "ticker": t,
                             "name": row["name"], "sector": row["sector"], **sig})
        if ui % 500 == 0:
            log(f"backtest_fib: {ui}/{len(uni)} 銘柄（{time.time() - t0:.0f}秒）")
    log(f"backtest_fib: 判定おわり（{time.time() - t0:.0f}秒、本番の判定を {n_called} 回）。止まった日 {len(rows)}")
    return pd.DataFrame(rows), per


def run(h: dict, universe: pd.DataFrame, first_day: str = FIRST_DAY, last_day: str = LAST_DAY,
        s: dict | None = None, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """戻り値: (日報に出る上位の候補の結果, 止まった全部の結果)。"""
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
    allr = pd.concat([sig, res], axis=1).sort_values(["data_date", "rsi_low", "ticker"], kind="stable")
    allr["rank"] = allr.groupby("data_date").cumcount() + 1
    shown = allr[allr["rank"] <= int(s["max_list"])].copy()
    log(f"backtest_fib: 答え合わせおわり（{time.time() - t0:.0f}秒）。上位 {len(shown)} / 全部 {len(allr)}")
    return shown, allr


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
