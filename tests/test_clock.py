"""日本時間・東証の営業日・どの取引日向けの日報か。"""
from datetime import date, datetime

from stockbot.clock import JST, data_date, in_window, is_trading_day, next_trading_day, target_session


def jst(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=JST)


def test_trading_days():
    assert is_trading_day(date(2026, 12, 17))          # 木
    assert not is_trading_day(date(2026, 12, 19))      # 土
    assert not is_trading_day(date(2026, 12, 31))      # 年末の休業日
    assert not is_trading_day(date(2027, 1, 1))        # 元日
    assert next_trading_day(date(2026, 12, 30)) == date(2027, 1, 4)


def test_morning_run_is_for_today():
    now = jst(2026, 12, 17, 8, 27)
    assert data_date(now) == date(2026, 12, 16)
    assert target_session(now) == date(2026, 12, 17)


def test_run_during_the_session_uses_yesterdays_bars():
    now = jst(2026, 12, 17, 10, 0)
    assert data_date(now) == date(2026, 12, 16)
    assert target_session(now) == date(2026, 12, 17)


def test_evening_run_is_for_the_next_session():
    now = jst(2026, 12, 17, 19, 14)
    assert data_date(now) == date(2026, 12, 17)
    assert target_session(now) == date(2026, 12, 18)


def test_after_midnight_and_weekends_and_year_end():
    assert target_session(jst(2026, 12, 16, 1, 55)) == date(2026, 12, 16)
    assert data_date(jst(2026, 12, 19, 8, 0)) == date(2026, 12, 18)
    assert target_session(jst(2026, 12, 19, 8, 0)) == date(2026, 12, 21)
    assert data_date(jst(2026, 12, 31, 8, 27)) == date(2026, 12, 30)
    assert target_session(jst(2026, 12, 31, 8, 27)) == date(2027, 1, 4)


def test_in_window():
    assert in_window(jst(2026, 12, 17, 8, 27), ["05:00", "09:30"])
    assert not in_window(jst(2026, 12, 17, 19, 14), ["05:00", "09:30"])
