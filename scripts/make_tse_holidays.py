"""Write data/reference/tse_holidays.csv: weekdays on which the Tokyo Stock Exchange was closed.

docs/PREREGISTRATION_ACCOUNT.md §4 / docs/BACKTEST.md §14.7. The store has bars on some
of these days (fetch-side breakage), so the account replay drops them.

- national holidays, substitute holidays and citizens' holidays (jpholiday)
- year-end and new-year closure: Dec 31, Jan 1-3
- 2020-10-01: all-day trading halt (arrowhead system failure)

Needs `pip install jpholiday` (not in requirements.txt; the CSV is committed).
Usage: python scripts/make_tse_holidays.py [first_year] [last_year]
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import jpholiday

SPECIAL = {dt.date(2020, 10, 1): "全銘柄の売買停止（システム障害）"}


def tse_holidays(first_year: int, last_year: int) -> list[tuple[str, str, str]]:
    rows = []
    d = dt.date(first_year, 1, 1)
    while d <= dt.date(last_year, 12, 31):
        if d.weekday() < 5:
            name = jpholiday.is_holiday_name(d)
            if name:
                rows.append((d.isoformat(), "holiday", name))
            elif (d.month, d.day) in ((12, 31), (1, 1), (1, 2), (1, 3)):
                rows.append((d.isoformat(), "year_end", "年末年始の休業日"))
            elif d in SPECIAL:
                rows.append((d.isoformat(), "special", SPECIAL[d]))
        d += dt.timedelta(days=1)
    return rows


def main(argv: list[str]) -> int:
    first, last = (int(argv[0]), int(argv[1])) if len(argv) == 2 else (2015, 2027)
    out = Path(__file__).resolve().parents[1] / "data" / "reference" / "tse_holidays.csv"
    rows = tse_holidays(first, last)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("date,kind,name\n")
        for r in rows:
            f.write(",".join(r) + "\n")
    print(f"{out}: {len(rows)} days ({first}-{last})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
