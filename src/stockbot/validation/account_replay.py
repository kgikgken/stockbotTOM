"""口座の検証に使う成立リストの再生（docs/PREREGISTRATION_ACCOUNT.md §4・§10-2）。

各判定日 T に、今の `features/pattern.py` の判定をそのまま走らせ、**成立した行**と
**その日のユニバース（銘柄・終値・ATR14 ÷ 終値・売買代金）**を日別ファイルに残す。
ラベル（T+1 以降）は作らない —— 売買は `account_sim` が四本値から計算する。

**判定式・閾値は変更しない**（検出は `pattern_replay.detect_one_day` を共有する）。

**未来参照はしない。** 検出・ユニバース・ATR はどれも T の引けまでのバーで決まる
（`pattern_replay` の設計と同じ。`tests/test_account_replay.py` で T 以降を消しても
同じ行になることを固定している）。

**ホールドアウトは読まない**（CLAUDE.md・BACKTEST.md §12.7「以後どの仮説にも使わない」）。
期間の終わりはホールドアウトの前日までに限り、四本値自体もホールドアウトの始まりより
前で打ち切る。

**東証の休業日の足は落とす**（BACKTEST.md §14.7）。store には休業日に足を持つ銘柄が
あり、そのまま使うと開いていない日の終値から形を引いてしまう。休業日の一覧は
`data/reference/tse_holidays.csv`（`scripts/make_tse_holidays.py` で作る）。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from ..features import pattern as pattern_mod
from . import pattern_replay
from .replay import (
    HOLDOUT_WINDOW,
    MIN_HISTORY_BARS,
    _date_position,
    _real_trading_days,
    _truncate_before_holdout,
)

# §4。前回のバックテストの確認窓の始まりから、ホールドアウトの前の営業日まで
PERIOD = (pd.Timestamp("2017-03-15"), pd.Timestamp("2026-01-30"))

# 静的な参照データなので、DRYRUN でも本番の data/reference から読む（書き込みはしない）
HOLIDAYS_CSV = Path(__file__).resolve().parents[3] / "data" / "reference" / "tse_holidays.csv"

ROWS_PREFIX = "account_rows_"
UNIV_PREFIX = "account_universe_"
SUFFIX = ".csv.gz"

ROW_COLS = pattern_replay.DETECT_COLS
UNIVERSE_COLS = ["date", "ticker", "close", "atr_pct", "adv_jpy"]


# ------------------------------------------------------------------ calendar
def load_holidays(path: Path = HOLIDAYS_CSV) -> pd.DatetimeIndex:
    """東証の休業日（平日のみ）。"""
    df = pd.read_csv(path, dtype=str)
    return pd.DatetimeIndex(pd.to_datetime(df["date"])).sort_values()


def drop_closed_days(ohlcv: Dict[str, pd.DataFrame],
                     holidays: Iterable[pd.Timestamp]) -> tuple[Dict[str, pd.DataFrame], int]:
    """休業日と土日の足を落とす（BACKTEST.md §14.7）。戻り値: (新しい dict, 落とした足の数)。"""
    hol = pd.DatetimeIndex(holidays)
    out: Dict[str, pd.DataFrame] = {}
    n = 0
    for ticker, df in ohlcv.items():
        if df is None or len(df) == 0:
            out[ticker] = df
            continue
        bad = df.index.isin(hol) | (df.index.dayofweek >= 5)
        n += int(bad.sum())
        out[ticker] = df[~bad] if bad.any() else df
    return out, n


def calendar_days(start: pd.Timestamp, end: pd.Timestamp,
                  holidays: Iterable[pd.Timestamp]) -> pd.DatetimeIndex:
    """start〜end の東証の営業日（平日 − 休業日）。"""
    d = pd.bdate_range(start, end)
    return d[~d.isin(pd.DatetimeIndex(holidays))]


# ------------------------------------------------------------------ one day
def universe_rows(date_t: pd.Timestamp, prepared: dict, tickers: List[str]) -> pd.DataFrame:
    """その日のユニバースの各銘柄の終値・ATR14 ÷ 終値・20 日平均売買代金（§3.1 の 3 分位に使う）。

    ATR は `pattern_replay._prepared` が作った Wilder の ATR14（検出行の `atr_t` と同じ値）。
    """
    rows = []
    for t in tickers:
        item = prepared[t]
        pos = _date_position(item["df"].index, date_t)
        close = float(item["df"]["Close"].to_numpy(dtype=float)[pos])
        atr = float(item["atr"][pos])
        rows.append({"date": date_t, "ticker": t, "close": close,
                     "atr_pct": atr / close if np.isfinite(atr) and close > 0 else np.nan,
                     "adv_jpy": float(item["adv"][pos])})
    return pd.DataFrame(rows, columns=UNIVERSE_COLS)


def day_paths(out_dir: Path, date_t: pd.Timestamp) -> tuple[Path, Path]:
    d = f"{pd.Timestamp(date_t):%Y-%m-%d}"
    return (Path(out_dir) / f"{ROWS_PREFIX}{d}{SUFFIX}",
            Path(out_dir) / f"{UNIV_PREFIX}{d}{SUFFIX}")


def _done(out_dir: Path, date_t: pd.Timestamp) -> bool:
    # ユニバースのファイルを後に書くので、これがあればその日は書き終わっている
    return day_paths(out_dir, date_t)[1].exists()


def source_hash() -> str:
    """検出の実装（pattern.py と swings.py）の指紋。再生と判定で同じ実装かを確かめる。"""
    from ..features import swings
    h = hashlib.sha256()
    for mod in (pattern_mod, swings):
        h.update(Path(mod.__file__).read_bytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ run
def replay(ohlcv: Dict[str, pd.DataFrame], listed: pd.DataFrame, out_dir: Path,
           start: pd.Timestamp, end: pd.Timestamp, k: int,
           min_adv_jpy: float, min_price: float, holidays: Iterable[pd.Timestamp],
           sectors: Optional[Dict[str, str]] = None,
           min_history_bars: int = MIN_HISTORY_BARS,
           max_minutes: Optional[float] = None, log=print) -> dict:
    """start〜end の営業日ごとに再生し、日別ファイルに保存する（§10-2）。

    中断再開: 書き終わった日は飛ばす。`max_minutes` を過ぎたら次の日に入らずに戻る
    （残りは次の実行で続ける）。

    戻り値: {"days": 対象の営業日の数, "written": 今回書いた日数, "left": 残りの日数,
    "dates": 対象の営業日, "dropped_bars": 落とした休業日の足,
    "dropped_days": 足が少なく外した平日}
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end >= HOLDOUT_WINDOW[0]:
        raise ValueError(f"end {end.date()} はホールドアウト（{HOLDOUT_WINDOW[0].date()}〜）に"
                         "入っている。口座の検証はホールドアウトを使わない（BACKTEST.md §12.7）")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sectors = sectors or {}
    t0 = time.monotonic()

    ohlcv = _truncate_before_holdout(ohlcv)
    ohlcv, n_bars = drop_closed_days(ohlcv, holidays)
    log(f"[account-replay] 東証の休業日・土日の足を {n_bars} 本落とした（BACKTEST.md §14.7）")

    cal = calendar_days(start, end, holidays)
    stock = {t: df for t, df in ohlcv.items() if t != "__IDX__"}
    dates = _real_trading_days(cal, stock, log=log)
    kept = set(dates)
    dropped = [d for d in cal if d not in kept]
    log(f"[account-replay] {start.date()}〜{end.date()}: 東証の営業日 {len(cal)}日 / "
        f"再生する日 {len(dates)}日（足のある銘柄が半分未満の {len(dropped)}日を外す）")

    todo = [d for d in dates if not _done(out_dir, d)]
    result = {"days": len(dates), "written": 0, "left": len(todo),
              "dates": list(dates), "dropped_bars": n_bars,
              "dropped_days": [f"{d:%Y-%m-%d}" for d in dropped]}
    if not todo:
        log(f"[account-replay] {len(dates)}日ぶんすべて保存済み")
        return result

    all_tickers = sorted(stock)
    prepared = pattern_replay._prepared(stock, all_tickers, k)
    equities = set(listed[listed["is_equity"].astype(bool)]["ticker"].astype(str))
    log(f"[account-replay] スイング表と ATR を用意: {len(prepared)}/{len(all_tickers)}銘柄 "
        f"（{time.monotonic() - t0:.0f}秒）")
    log(f"[account-replay] ユニバース: 履歴 {min_history_bars}本以上 / 20日平均売買代金 "
        f"{min_adv_jpy / 1e8:.1f}億円以上 / 株価 {min_price:.0f}円以上（運用と同じ値）")

    for n, date_t in enumerate(todo, start=1):
        if max_minutes is not None and (time.monotonic() - t0) / 60 > max_minutes:
            log(f"[account-replay] {max_minutes:.0f}分を過ぎたので止める。残り {len(todo) - n + 1}日")
            break
        tickers = pattern_replay.universe_at(prepared, equities, date_t, min_adv_jpy,
                                             min_price, min_history_bars)
        rows, _ = pattern_replay.detect_one_day(date_t, prepared, tickers, sectors, k)
        rpath, upath = day_paths(out_dir, date_t)
        pd.DataFrame(rows, columns=ROW_COLS).to_csv(rpath, index=False, encoding="utf-8",
                                                    compression="gzip")
        universe_rows(date_t, prepared, tickers).to_csv(upath, index=False, encoding="utf-8",
                                                        compression="gzip")
        result["written"] += 1
        result["left"] -= 1
        if n % 50 == 0 or n == len(todo):
            log(f"[account-replay] {n}/{len(todo)} {date_t.date()} ユニバース {len(tickers)}銘柄 "
                f"/ 成立 {len(rows)}行 / 経過 {time.monotonic() - t0:.0f}秒")
    return result


def collect(out_dir: Path, dest_dir: Path, dates: Iterable[pd.Timestamp], meta: dict,
            log=print) -> Optional[dict]:
    """日別ファイルを年ごとにまとめる（§10-2。コミットして残す）。

    全日そろっていなければ何も書かずに None を返す。書くもの:

    - `candidates_<年>.csv.gz` —— 成立した行（`DETECT_COLS`）
    - `universe_<年>.csv.gz` —— 各日のユニバース（`UNIVERSE_COLS`）
    - `days.csv` —— 再生した日（date, n_universe, n_rows）。口座の日付軸になる
    - `replay_meta.json` —— 期間・設定・検出の実装の指紋（`meta` にこちらで足す）
    """
    out_dir, dest_dir = Path(out_dir), Path(dest_dir)
    dates = list(pd.DatetimeIndex(dates))
    missing = [d for d in dates if not _done(out_dir, d)]
    if missing:
        log(f"[account-collect] 未再生の日が {len(missing)}日ある（最初 {missing[0].date()}）。"
            "まとめない")
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    days = []
    by_year: Dict[int, tuple[list, list]] = {}
    for d in dates:
        rpath, upath = day_paths(out_dir, d)
        r = pd.read_csv(rpath, dtype={"ticker": str, "pattern": str, "sector33": str})
        u = pd.read_csv(upath, dtype={"ticker": str})
        days.append({"date": f"{d:%Y-%m-%d}", "n_universe": len(u), "n_rows": len(r)})
        rs, us = by_year.setdefault(d.year, ([], []))
        if len(r):
            rs.append(r)
        us.append(u)
    for year, (rs, us) in sorted(by_year.items()):
        r = pd.concat(rs, ignore_index=True) if rs else pd.DataFrame(columns=ROW_COLS)
        r[ROW_COLS].to_csv(dest_dir / f"candidates_{year}.csv.gz", index=False,
                           encoding="utf-8", compression="gzip")
        u = pd.concat(us, ignore_index=True)
        u[UNIVERSE_COLS].to_csv(dest_dir / f"universe_{year}.csv.gz", index=False,
                                encoding="utf-8", compression="gzip", float_format="%.6g")
    pd.DataFrame(days).to_csv(dest_dir / "days.csv", index=False)
    meta = {**meta, "n_days": len(days), "first_day": days[0]["date"], "last_day": days[-1]["date"],
            "n_rows": int(sum(x["n_rows"] for x in days)), "detector": source_hash()}
    (dest_dir / "replay_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    log(f"[account-collect] {len(days)}日 / 成立 {meta['n_rows']}行を {dest_dir} にまとめた")
    return meta


def load_collected(dest_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """`collect` が書いたものを読む。戻り値: (成立の行, ユニバース, 日, meta)。"""
    dest_dir = Path(dest_dir)
    rows = [x for x in (pd.read_csv(f, dtype={"ticker": str, "pattern": str, "sector33": str})
                        for f in sorted(dest_dir.glob("candidates_*.csv.gz"))) if len(x)]
    univ = [x for x in (pd.read_csv(f, dtype={"ticker": str})
                        for f in sorted(dest_dir.glob("universe_*.csv.gz"))) if len(x)]
    r = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=ROW_COLS)
    u = pd.concat(univ, ignore_index=True) if univ else pd.DataFrame(columns=UNIVERSE_COLS)
    days = pd.read_csv(dest_dir / "days.csv")
    meta = json.loads((dest_dir / "replay_meta.json").read_text(encoding="utf-8"))
    for df in (r, u, days):
        if len(df):
            df["date"] = pd.to_datetime(df["date"])
    return r, u, days, meta
