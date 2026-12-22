"""答え合わせのルール。"""
import pandas as pd
import pytest

from stockbot import record
from stockbot.config import CFG


def bars(rows, start="2026-12-17"):
    idx = pd.bdate_range(start=start, periods=len(rows))
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx, dtype=float)


def ev(pick, b, hold=20, fill=5):
    return record.evaluate_pick(pick, b, hold, fill)


CORE = {"list": "core", "entry": 1000, "tp": 1100, "sl": 950}


def test_limit_fill_then_target():
    r = ev(CORE, bars([[1010, 1020, 1005, 1015], [1008, 1012, 995, 1000], [1002, 1105, 1000, 1100]]))
    assert r["status"] == "目標到達"
    assert (r["fill_date"], r["fill_price"]) == ("2026-12-18", 1000)
    assert r["exit_price"] == 1100 and r["ret_pct"] == 10.0 and r["days"] == 2


def test_gap_down_fills_at_the_open_and_stop_first_when_both_hit():
    r = ev(CORE, bars([[990, 1000, 985, 995], [990, 1120, 940, 1000]]))
    assert r["fill_price"] == 990
    assert r["status"] == "損切り" and r["exit_price"] == 950


def test_gap_below_stop_exits_at_the_open():
    r = ev(CORE, bars([[1005, 1010, 1001, 1004], [1003, 1006, 998, 1000], [930, 940, 920, 935]]))
    assert r["status"] == "損切り" and r["exit_price"] == 930


def test_not_filled():
    b = bars([[1050, 1060, 1040, 1055]] * 5)
    assert ev(CORE, b)["status"] == "買えず"
    assert ev(CORE, b.head(3))["status"] == "途中"


def test_time_exit_and_still_open():
    b = bars([[1000, 1010, 990, 1000]] + [[1001, 1010, 990, 1005]] * 20)
    r = ev(CORE, b)
    assert r["status"] == "期限" and r["exit_date"] == b.index[19].strftime("%Y-%m-%d") and r["days"] == 20
    r = ev(CORE, b.head(10))
    assert r["status"] == "途中" and r["ret_pct"] == 0.5 and r["days"] == 10


def test_short_term_buys_at_the_open_and_checks_three_days():
    pick = {"list": "short", "entry": "", "tp": 1050, "sl": ""}
    hold = record.hold_days_for("short", "2026-12-18")
    r = ev(pick, bars([[1000, 1020, 990, 1010], [1010, 1055, 1000, 1040]]), hold)
    assert r["status"] == "目標到達" and r["fill_price"] == 1000 and r["ret_pct"] == 5.0
    r = ev(pick, bars([[1000, 1020, 990, 1010], [1010, 1030, 1000, 1020], [1020, 1040, 1010, 1030], [1, 2, 0, 1]]), hold)
    assert r["status"] == "期限" and r["exit_price"] == 1030


def test_new_theory_picks_are_held_longer_from_the_rebuild():
    since = record.RULES_SINCE
    before = (pd.Timestamp(since) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    assert record.hold_days_for("sh_buy", since) == 120 and record.hold_days_for("sh_buy", before) == 20
    for lst in ("core", "fib", "sh_bottom", "watch"):
        assert record.hold_days_for(lst, since) == 20


@pytest.fixture
def tmp_paths(tmp_path, monkeypatch):
    for k, v in (("runs_dir", "runs"), ("picks", "picks.csv"), ("outcomes", "outcomes.csv")):
        monkeypatch.setitem(CFG["paths"], k, str(tmp_path / v))
    return tmp_path


def test_picks_and_outcomes_roundtrip(tmp_paths):
    lists = {
        "core": [{"class": "core", "ticker": "1111.T", "name": "A", "price": 1010, "entry_price": 1000, "tp": 1100, "sl": 950}],
        "watch": [], "short": [{"ticker": "2222.T", "name": "B", "price": 500, "tp_short": 520}],
        "sh_buy": [{"ticker": "3333.T", "name": "C", "price": 300.0, "buy_low": 290.0, "buy_high": 300.0, "tp": 330.0, "sl": 280.0}],
        "sh_bottom": [],
    }
    rows = record.picks_from_lists(lists, pd.Timestamp("2026-12-17").date())
    record.save_picks(rows)
    record.save_picks(rows)                     # 同じ日の作り直しは置き換え
    assert len(record.load_picks()) == 3
    f1 = bars([[1010, 1020, 995, 1000], [1010, 1020, 1005, 1015]], start="2026-12-16")   # 12/16 は日報の前の日
    frames = {"1111.T": f1}
    out = record.update_outcomes(frames, pd.Timestamp("2026-12-18").date())
    got = out.set_index("ticker")
    assert got.loc["1111.T", "status"] == "途中"          # 12/17 の1本だけ（IN目安に届かず、まだ5日たっていない）
    f1 = bars([[1010, 1020, 995, 1000], [1000, 1101, 999, 1090], [1090, 1110, 1080, 1100]], start="2026-12-17")
    out = record.update_outcomes({"1111.T": f1}, pd.Timestamp("2026-12-21").date())
    assert out.set_index("ticker").loc["1111.T", "status"] == "目標到達"
    out = record.update_outcomes({}, pd.Timestamp("2026-12-22").date())     # 日足が取れなくても終わった結果は残る
    assert out.set_index("ticker").loc["1111.T", "status"] == "目標到達"
    text = record.summarize(out)
    assert "Core: 1 件" in text and "目標到達 1" in text


def test_long_holding_picks_use_the_one_year_bars(tmp_paths):
    """長く持つ候補は、4か月分の日足が日報の日まで届かなくなったら1年分で数える。どちらも足りなければ前の結果を残す。"""
    day = "2027-01-05"
    pick = {"date": day, "list": "sh_buy", "ticker": "1111.T", "name": "A", "price": "1000", "entry": "1000", "tp": "1230",
            "sl": "935"}
    record.save_picks([pick])
    n = 100
    rows = [[1000, 1010, 990, 1005]] * n
    full = bars(rows, start=day)
    short = full.tail(60)                                 # 4か月分: 日報の日より後から始まる
    assert record.need_long_bars({"1111.T": short}, {}) == ["1111.T"]
    assert record.need_long_bars({"1111.T": short}, {"1111.T": full}) == []
    out = record.update_outcomes({"1111.T": short}, full.index[-1].date(), long_frames={"1111.T": full})
    r = out.iloc[0]
    assert r["status"] == "途中" and r["fill_date"] == day and int(r["days"]) == n       # 20日では終わらない
    out = record.update_outcomes({"1111.T": short}, full.index[-1].date())               # 1年分が取れない日
    assert out.iloc[0]["fill_date"] == day and int(out.iloc[0]["days"]) == n
    more = bars(rows + [[1005, 1240, 1000, 1235]], start=day)
    out = record.update_outcomes({}, more.index[-1].date(), long_frames={"1111.T": more})
    assert out.iloc[0]["status"] == "目標到達" and record.need_long_bars({}, {}) == []


def test_summary_separates_the_rebuilt_lists():
    row = {"ticker": "1111.T", "name": "A", "status": "目標到達", "ret_pct": "5"}
    df = pd.DataFrame([{**row, "date": "2026-12-22", "list": "watch"}, {**row, "date": record.RULES_SINCE, "list": "core"}])
    text = record.summarize(df)
    new, old = text.split("■ 前の版")
    assert f"■ 組み直した枠（{record.RULES_SINCE} の日報から）" in new and "Core: 1 件" in new and "Watch: 1 件" in old


def test_triggers_and_worker_recent(tmp_paths):
    from datetime import datetime
    from stockbot.clock import JST
    now = datetime(2026, 12, 17, 8, 27, tzinfo=JST)
    d = now.date()
    assert not record.worker_recent(now, 3)
    record.log_trigger(now, "schedule", d, "sent")
    assert not record.worker_recent(now, 3)
    record.log_trigger(now, "worker", d, "skip", "x")
    assert record.worker_recent(now, 3)
    later = datetime(2026, 12, 21, 8, 28, tzinfo=JST)
    assert not record.worker_recent(later, 3)


def test_only_picks_with_levels_are_checked(tmp_paths):
    """買う目安を出したもの（Core・止まった）だけが答え合わせに入り、見張りは記録だけ。Core/Watch には右肩上がりの指標が残る。"""
    import json

    from stockbot import trend_quality as tq
    from stockbot.pipeline import Report

    s = tq.settings({"mode": "filter", "tier": "standard"})
    close = pd.Series([1000 * 1.0012 ** i for i in range(300)], index=pd.bdate_range(end="2026-12-23", periods=300))
    core = {"class": "core", "ticker": "1111.T", "name": "A", "sector": "機械", "price": 1000, "ma25": 998, "rsi": 52.3,
            "entry_price": 1000, "tp": 1100, "sl": 950, "rr": 2.0, "tq": tq.evaluate(close, None, s)}
    watch = {**core, "class": "watch", "ticker": "2222.T"}
    wave = {"name": "いであ", "sector": "サービス業", "pos": 0.2412, "low": 2990.0, "high": 3950.0, "low_date": "2026-09-01",
            "high_date": "2026-11-02", "swing": 0.3211, "price": 3222, "rsi": 34.56, "rsi_low": 27.1, "line236": 3217}
    stopped = {**wave, "ticker": "9768.T", "kind": "止まった", "entry": 3222, "tp": 3470, "sl": 3090, "rr": 1.88}
    rep = Report(today="2026-12-24", market={}, risk_cfg={}, core=[core], watch=[watch], top3_sectors=[], top_sector_name="",
                 sh_result=None, sh_error="", fib_mode="show",
                 fib_result={"candidates": [stopped], "watch": [{**wave, "ticker": "3333.T", "kind": "来た"}], "n": 1})
    lists = record.compact_lists(rep)
    json.dumps(lists, ensure_ascii=False, allow_nan=False)            # そのまま JSON にできる
    assert lists["core"][0]["tq"]["pass"] == {"loose": True, "standard": True, "strict": True}
    assert lists["core"][0]["tq"]["annual"] > 0.3 and lists["core"][0]["rsi"] == 52.3
    assert lists["watch"][0]["ticker"] == "2222.T"
    assert lists["fib"][0]["kind"] == "止まった" and lists["fib"][0]["rsi_low"] == 27.1
    assert lists["fib_watch"][0]["ticker"] == "3333.T" and lists["fib_watch"][0]["entry"] is None
    rows = record.picks_from_lists(lists, pd.Timestamp("2026-12-24").date())
    assert [(r["list"], r["ticker"], int(r["entry"]), int(r["tp"]), int(r["sl"])) for r in rows] == [
        ("core", "1111.T", 1000, 1100, 950), ("fib", "9768.T", 3222, 3470, 3090)]
    record.save_picks(rows)
    # 12/24 の寄りは指値より下 → 寄りで買い、次の日に 50% の線へ
    f = bars([[3200, 3260, 3190, 3250], [3260, 3480, 3250, 3470]], start="2026-12-24")
    out = record.update_outcomes({"9768.T": f}, pd.Timestamp("2026-12-25").date()).set_index("ticker")
    assert out.loc["9768.T", "status"] == "目標到達" and float(out.loc["9768.T", "fill_price"]) == 3200
    assert "フィボナッチ23.6%: 1 件" in record.summarize(out.reset_index())
    # 記録だけ（log）のときは、出していないので候補には入れない
    rep.fib_mode = "log"
    assert "fib" not in record.compact_lists(rep)
