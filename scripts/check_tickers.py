"""指定した銘柄の、右肩上がりの指標とフィボナッチの位置を実データで出す（LINE には送らない）。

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
from stockbot.data import trim_to  # noqa: E402


def main(tickers: list[str]) -> int:
    if not tickers:
        print(__doc__)
        return 2
    cutoff = clock.data_date(clock.jst_now())
    print(f"日足は {cutoff} まで")
    rows = [{"ticker": t, "name": t, "class": "core"} for t in tickers]
    # 本番と同じ関数で、2年分の日足を取って判定する
    kept, _, info = screen.apply_trend_quality(rows, [], cutoff)
    for r in rows:
        m = r["tq"]
        ok = "・".join(tq.TIER_NAMES[k] for k in tq.TIERS if m["pass"][k]) or "どれも通らない"
        why = f"（{info['tier']} で落ちた理由: {'、'.join(m['why'])}）" if m["why"] else ""
        print(f"{r['ticker']}{tq.line(m, info['tier'])} / {m.get('n', 0)}本 / 通る段階: {ok}{why}")

    s = fib.settings()
    daily = {t: trim_to(df, cutoff) for t, df in shintenchi.fetch_daily(tickers).items()}
    for t in tickers:
        df = daily.get(t)
        c = df["Close"].dropna().tail(int(s["lookback"])) if df is not None else []
        if len(c) < 2:
            print(f"{t}   フィボナッチ: 日足が取れない")
            continue
        res = fib.classify_all(c.to_numpy(), s)
        lo, hi = int(res["low_i"][-1]), int(res["high_i"][-1])
        if lo < 0:
            print(f"{t}   フィボナッチ: 条件を満たす上げの波がない（{len(c)}本）")
            continue
        low, high = float(c.iloc[lo]), float(c.iloc[hi])
        kind = fib.KIND_NAMES.get(int(res["kind"][-1]), "帯の外")
        first = "・今日が初めて" if res["first"][-1] else ""
        past = np.flatnonzero(res["first"])
        last = f" / この1年で入った日: {', '.join(c.index[i].strftime('%m/%d') for i in past)}" if len(past) else ""
        print(f"{t}   フィボナッチ: {low:.0f}円（{c.index[lo]:%m/%d}）→ {high:.0f}円（{c.index[hi]:%m/%d}） "
              f"位置 {res['pos'][-1] * 100:.0f}% {kind}{first} / 23.6%の線 {fib.levels(low, high, s)['entry']}円{last}")
    return 0 if info["fetched"] >= 0.8 * len(tickers) and len(daily) >= 0.8 * len(tickers) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
