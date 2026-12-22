"""指定した銘柄が Core・Watch・フィボナッチの条件のどこまで来ているかを、実データで出す（LINE には送らない）。

「この銘柄はなぜ出ない？」を調べるときと、お試し実行で足切り用の日足（2年分）が取れるかを確かめるときに使う。
Yahoo に届く場所（GitHub Actions）で動かす:
    python scripts/check_tickers.py 7203.T 9768.T
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import shintenchi  # noqa: E402
from stockbot import clock, fib, screen  # noqa: E402
from stockbot import trend_quality as tq  # noqa: E402
from stockbot.data import fetch_histories, load_credit, load_earnings, trim_to  # noqa: E402
from stockbot.indicators import after_plunge, column, safe_float  # noqa: E402


def core_line(ticker: str, df, earnings, credit) -> str:
    """Core・Watch の条件（右肩上がりの足切りの前まで）で、通らないもの。全部通れば区分と売買の目安。"""
    last = df.iloc[-1]
    close, ma25, rsi = (safe_float(last[k]) for k in ("close", "ma25", "rsi"))
    out = []
    for ok, why in (
        (screen.passes_liquidity(df), "売買代金が足りない"),
        (screen.passes_volatility(df), "値動きが荒い"),
        (screen.passes_event_risk(ticker, df, earnings), "決算の前後"),
        (screen.passes_credit_risk(ticker, df, credit), "信用残"),
        (screen.passes_trend(df), "上昇トレンドでない"),
        (abs(close / ma25 - 1) <= screen.get_ma_tolerance_for_ticker(ticker), f"25日線から {(close / ma25 - 1) * 100:+.1f}%"),
        (rsi >= screen.RSI_MIN, f"RSI が {screen.RSI_MIN} 未満"),
        (not after_plunge(column(df, "Close"), column(df, "Volume"))[-1], "大商いの急落の直後"),
        (screen.trade_levels(df)["rr"] >= screen.LV["min_rr"], f"損益比 {screen.trade_levels(df)['rr']:.1f}"),
    ):
        if not ok:
            out.append(why)
    head = f"{ticker}   Core・Watch: 終値 {close:.0f}円 / 25日線 {ma25:.0f}円 / RSI {rsi:.0f}"
    if out:
        return f"{head} → 通らない（{'、'.join(out)}）"
    got = screen.judge_pullback(ticker, df)
    return f"{head} → {got['class']}（IN {got['entry']} / TP {got['tp']} / SL {got['sl']} / RR {got['rr']:.1f}。このあと右肩上がりの足切り）"


def fib_line(ticker: str, df, s: dict) -> str:
    b = fib.bars(df).tail(int(s["lookback"])) if df is not None else []
    if len(b) < 2:
        return f"{ticker}   フィボナッチ: 日足が取れない"
    res = fib.classify_all(*(b[k].to_numpy() for k in fib.FIELDS), s)
    lo, hi = int(res["low_i"][-1]), int(res["high_i"][-1])
    if lo < 0:
        return f"{ticker}   フィボナッチ: 条件を満たす上げの波がない（{len(b)}本）"
    c = b["Close"]
    low, high = float(c.iloc[lo]), float(c.iloc[hi])
    kind = fib.KIND_NAMES.get(int(res["kind"][-1]), "出ない")
    low_rsi = np.nanmin(res["rsi"][hi:])
    past = [f"{c.index[i].strftime('%m/%d')} {fib.KIND_NAMES[int(res['kind'][i])]}" for i in np.flatnonzero(res["kind"])]
    line236 = low + s["level"] * (high - low)
    return (f"{ticker}   フィボナッチ: {low:.0f}円（{c.index[lo]:%m/%d}）→ {high:.0f}円（{c.index[hi]:%m/%d}） "
            f"位置 {res['pos'][-1] * 100:.0f}% / 23.6%の線 {line236:.0f}円 / 高値からの RSI の最低 {low_rsi:.0f} → 今日は{kind}"
            + (f"（この1年で出た日: {', '.join(past)}）" if past else ""))


def main(tickers: list[str]) -> int:
    if not tickers:
        print(__doc__)
        return 2
    cutoff = clock.data_date(clock.jst_now())
    print(f"日足は {cutoff} まで")
    rows = [{"ticker": t, "name": t, "class": "core"} for t in tickers]
    # 本番と同じ関数で、2年分の日足を取って判定する
    _, _, info = screen.apply_trend_quality(rows, [], cutoff)
    for r in rows:
        m = r["tq"]
        ok = "・".join(tq.TIER_NAMES[k] for k in tq.TIERS if m["pass"][k]) or "どれも通らない"
        why = f"（{info['tier']} で落ちた理由: {'、'.join(m['why'])}）" if m["why"] else ""
        print(f"{r['ticker']}{tq.line(m, info['tier'])} / {m.get('n', 0)}本 / 通る段階: {ok}{why}")

    frames = fetch_histories(tickers, cutoff)
    earnings, credit = load_earnings(), load_credit()
    for t in tickers:
        df = frames.get(t)
        print(core_line(t, df, earnings, credit) if df is not None and np.isfinite(safe_float(df["ma75"].iloc[-1]))
              else f"{t}   Core・Watch: 日足が取れない・足りない")

    s = fib.settings()
    daily = {t: trim_to(df, cutoff) for t, df in shintenchi.fetch_daily(tickers).items()}
    for t in tickers:
        print(fib_line(t, daily.get(t), s))
    return 0 if info["fetched"] >= 0.8 * len(tickers) and len(daily) >= 0.8 * len(tickers) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
