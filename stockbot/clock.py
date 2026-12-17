"""日本時間と東証の営業日、どの取引日向けの日報か。

- 日報は「次の取引日の寄り付き前に読む」もの。朝 8:27 に動けばその日向け、引けの後に動けば翌営業日向け。
- 日足は引けの後（config の close_cutoff 以降）でないとその日の分が確定しないので、
  それより前に動いたときは前の営業日までの足だけ使う。
"""
from __future__ import annotations

import csv
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache

from .config import CFG, path

JST = timezone(timedelta(hours=9))


def jst_now() -> datetime:
    return datetime.now(JST)


@lru_cache(maxsize=1)
def holidays() -> frozenset:
    """東証が休みの平日（data/reference/tse_holidays.csv）。"""
    out = set()
    with open(path("holidays"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.add(date.fromisoformat(row["date"]))
    return frozenset(out)


def holidays_cover(d: date) -> bool:
    """休業日の表がその年まで入っているか（年に1回伸ばす）。"""
    return any(h.year >= d.year for h in holidays())


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in holidays()


def previous_trading_day(d: date) -> date:
    """d より前の直近の営業日。"""
    d = d - timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def next_trading_day(d: date) -> date:
    """d より後の直近の営業日。"""
    d = d + timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def _hm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def data_date(now: datetime) -> date:
    """使える日足の最後の日（引けの後ならその日、そうでなければ前の営業日）。"""
    d = now.date()
    if is_trading_day(d) and now.time() >= _hm(CFG["run"]["close_cutoff"]):
        return d
    return previous_trading_day(d)


def target_session(now: datetime) -> date:
    """この日報が向けた取引日（使える日足の次の営業日）。"""
    return next_trading_day(data_date(now))


def in_window(now: datetime, window: list) -> bool:
    return _hm(window[0]) <= now.time() <= _hm(window[1])
