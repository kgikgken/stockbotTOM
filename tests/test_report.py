"""日報の組み立てと送信のテスト（yfinance・LINE には触らない）。"""
import numpy as np
import pandas as pd

import shintenchi
from stockbot import notify, pipeline
from stockbot.report import CORE_TITLE, FIB_TITLE, MAX_CHARS, WATCH_TITLE, split_message
from stockbot.screen import Refs


def _refs():
    empty = pd.DataFrame()
    return Refs(universe=pd.DataFrame(columns=["ticker", "name", "sector"]), earnings=empty, credit=empty)


def _core(ticker, cls="core"):
    return {
        "ticker": ticker, "name": "テスト", "sector": "機械", "class": cls, "price": 1000, "ma25": 996, "rsi": 52.4,
        "entry_price": 1000, "tp": 1060, "sl": 970, "rr": 2.0,
        "tq": {"ok": True, "annual": 0.42, "r2": 0.912, "pass": {"standard": True}, "why": []},
    }


def _patch_market(monkeypatch):
    monkeypatch.setattr(pipeline, "calc_market_summary", lambda: {"score": 50, "label": "中立", "regime": "neutral"})
    monkeypatch.setattr(pipeline, "fetch_topix17_moves", lambda *a: ([], "なし"))


def test_three_messages_with_warning_on_core(monkeypatch):
    _patch_market(monkeypatch)
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([_core("1111.T"), _core("2222.T")], [], {}))
    result = {
        "candidates": [], "n_candidates": 0, "bottoms": [],
        "info": {
            "1111.T": {"stage": "天井圏", "dangers": ["高値圏で値動きが荒い"]},
            "2222.T": {"stage": "上昇中", "dangers": []},
        },
        "stages": {"天井圏": 1, "上昇中": 1}, "weekly_ok": True, "n_daily": 2, "n_weekly": 2, "errors": 0,
    }
    monkeypatch.setattr(pipeline, "fetch_daily_1y", lambda extras, cutoff=None: ({}, ""))
    monkeypatch.setattr(pipeline, "run_shintenchi", lambda extras, cutoff=None, daily_1y=None: (result, ""))
    msgs = pipeline.build_report(refs=_refs(), today="2026-12-18").messages
    assert len(msgs) == 3
    assert msgs[0].startswith("📅 2026-12-18 stockbotTOM 日報")
    assert "◆ 今日の相場3行まとめ" in msgs[0] and CORE_TITLE in msgs[0]               # 1通目＝まとめ＋Core
    assert "・買う目安は Core 2銘柄（長く持つ枠は3通目）。" in msgs[0]
    core_msg = msgs[0].split(CORE_TITLE)[1]
    assert "   IN目安: 1000円（前日の終値）\n   TP目安: 1060円（+6.0%） / SL目安: 970円（-3.0%） / RR: 2.0\n" in core_msg
    assert "   1年の上がり方: 年+42% / きれいさ 0.91 / RSI 52\n" in core_msg
    assert "⚠ 新天地流: 週足は天井圏（相場の一生の右側） / 高値圏で値動きが荒い" in core_msg
    block_2222 = core_msg.split("2222.T")[1]
    assert "⚠" not in block_2222
    assert msgs[1].startswith(WATCH_TITLE) and FIB_TITLE in msgs[1]
    assert msgs[2].startswith("◆ 相場の一生チェック（新天地流）")
    assert "ShortTerm" not in "".join(msgs) and "X投稿用メモ" not in "".join(msgs)


def test_shintenchi_failure_does_not_break_report(monkeypatch):
    _patch_market(monkeypatch)
    extras = {"liquid": {"1111.T": ("x", "y", None)}, "breadth": shintenchi.BreadthCollector()}
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([_core("1111.T")], [], extras))

    def boom(tickers, **kw):
        raise RuntimeError("yahoo down")

    monkeypatch.setattr(pipeline.shintenchi, "fetch_daily", lambda tickers: {})
    monkeypatch.setattr(pipeline.shintenchi, "fetch_index", lambda t: None)
    monkeypatch.setattr(pipeline.shintenchi, "fetch_weekly", boom)
    msgs = pipeline.build_report(refs=_refs(), today="2026-12-18").messages
    assert len(msgs) == 3
    assert "1111.T" in msgs[0] and "⚠" not in msgs[0]
    assert "エラー" in msgs[2]


def test_watch_shows_the_sign_to_wait_for_and_no_levels(monkeypatch):
    _patch_market(monkeypatch)
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([], [_core("1111.T", "watch")], {}))
    monkeypatch.setattr(pipeline, "fetch_daily_1y", lambda extras, cutoff=None: ({}, ""))
    monkeypatch.setattr(pipeline, "run_shintenchi", lambda extras, cutoff=None, daily_1y=None: (None, "x"))
    msgs = pipeline.build_report(refs=_refs(), today="2026-12-24").messages
    assert "・Coreとフィボナッチに買う目安はなし。見張りの銘柄が止まるのを待つ（長く持つ枠は3通目）。" in msgs[0]
    assert "今日は買う目安に届いた銘柄なし。" in msgs[0].split(CORE_TITLE)[1]
    watch = msgs[1].split(FIB_TITLE)[0]
    assert "1. 1111.T テスト / 機械\n   現値: 1000円 / 25日線: 996円\n   止まる合図: 1000円より高く終わる陽線\n" in watch
    assert "IN目安" not in watch and "TP目安" not in watch


def _bars(knots, end="2026-12-21"):
    xs, ys = zip(*knots)
    c = np.interp(np.arange(xs[-1] + 1), xs, ys)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.002, "Low": np.minimum(o, c) * 0.998, "Close": c,
                         "Volume": 1e6}, index=pd.bdate_range(end=end, periods=len(c)))


# いであの例の形: 下値2,990 → 高値3,950 → まっすぐ 3,150 まで下げて止まる
IDEA = [(0, 3100), (80, 2990), (120, 3950), (150, 3150), (151, 3150), (152, 3205)]


def _down_to_the_line():
    """23.6%の帯に初めて入った日で終わる日足。"""
    return _bars(IDEA).iloc[:147]


def _fib_extras():
    return {"liquid": {"9768.T": ("いであ", "サービス業", None), "1111.T": ("A", "機械", None),
                       "2222.T": ("B", "機械", None)},
            "hard_ok": ["9768.T", "2222.T"], "breadth": shintenchi.BreadthCollector()}


def test_fib_section_shows_levels_only_for_the_stopped(monkeypatch):
    _patch_market(monkeypatch)
    daily = {"9768.T": _bars(IDEA), "1111.T": _bars(IDEA), "2222.T": _down_to_the_line()}
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([], [], _fib_extras()))
    monkeypatch.setattr(pipeline, "fetch_daily_1y", lambda extras, cutoff=None: (daily, ""))
    monkeypatch.setattr(pipeline, "run_shintenchi", lambda extras, cutoff=None, daily_1y=None: (None, "x"))
    rep = pipeline.build_report(refs=_refs(), today="2026-12-22")
    assert "・買う目安は フィボナッチ 1銘柄（長く持つ枠は3通目）。" in rep.messages[0]
    text = rep.messages[1].split(FIB_TITLE)[1]
    assert "1111.T" not in text                                    # 足切りを通っていない銘柄は出さない
    stopped, watching = text.split("◇ 見張り（まだ止まっていない）")
    assert "◇ 止まった（買う目安）\n1. 9768.T いであ / サービス業\n   IN目安: 3205円（前日の終値・位置 22%）\n" in stopped
    assert "   TP目安(50%): 3470円（+8.3%） / SL目安: 3112円（-2.9%） / RR: 2.8\n" in stopped
    assert "   上げの波: 2990円 → 3950円（+32%） / 下げの途中のRSI " in stopped
    assert "・2222.T B【来た】現値 3257円 / 23.6%の線 3217円 / RSI " in watching and "目安" not in watching
    assert rep.fib_result["n_checked"] == 2 and rep.fib_error == ""


def test_fib_failure_does_not_stop_the_other_messages(monkeypatch):
    _patch_market(monkeypatch)
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([_core("1111.T")], [], _fib_extras()))
    monkeypatch.setattr(pipeline, "fetch_daily_1y", lambda extras, cutoff=None: ({"9768.T": _down_to_the_line()}, ""))
    monkeypatch.setattr(pipeline, "run_shintenchi", lambda extras, cutoff=None, daily_1y=None: (None, "x"))

    def boom(daily, s=None):
        raise ValueError("bad data")

    monkeypatch.setattr(pipeline.fib, "screen", boom)
    msgs = pipeline.build_report(refs=_refs(), today="2026-12-22").messages
    assert len(msgs) == 3 and "1111.T" in msgs[0]
    assert f"{FIB_TITLE}\n今日はエラーで作れませんでした" in msgs[1] and "bad data" in msgs[1]


def test_daily_fetch_failure_is_told_in_both_parts(monkeypatch):
    """日足1年分が取れなくても、1通目と Watch は出す。"""
    _patch_market(monkeypatch)
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([_core("1111.T")], [], _fib_extras()))

    def down(tickers, **kw):
        raise RuntimeError("yahoo down")

    monkeypatch.setattr(pipeline.shintenchi, "fetch_daily", down)
    msgs = pipeline.build_report(refs=_refs(), today="2026-12-22").messages
    assert len(msgs) == 3 and "1111.T" in msgs[0]
    assert "日足1年分が取れなかった" in msgs[1] and "エラー" in msgs[2]


def test_fib_mode_log_is_not_shown(monkeypatch):
    _patch_market(monkeypatch)
    s = {**pipeline.fib.settings(), "mode": "log"}
    monkeypatch.setattr(pipeline.fib, "settings", lambda overrides=None: s)
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([], [], _fib_extras()))
    monkeypatch.setattr(pipeline, "fetch_daily_1y", lambda extras, cutoff=None: ({"9768.T": _down_to_the_line()}, ""))
    monkeypatch.setattr(pipeline, "run_shintenchi", lambda extras, cutoff=None, daily_1y=None: (None, "x"))
    rep = pipeline.build_report(refs=_refs(), today="2026-12-22")
    assert "フィボナッチ23.6%" not in rep.messages[1] and rep.fib_result["n_kita"] == 1


def test_trend_quality_notes_in_the_messages(monkeypatch):
    _patch_market(monkeypatch)
    monkeypatch.setattr(pipeline, "fetch_daily_1y", lambda extras, cutoff=None: ({}, ""))
    monkeypatch.setattr(pipeline, "run_shintenchi", lambda extras, cutoff=None, daily_1y=None: (None, "x"))
    info = {"mode": "filter", "tier": "standard", "skipped": False, "removed_core": 2, "removed_watch": 0}
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([], [], {"trend_quality": info}))
    msgs = pipeline.build_report(refs=_refs(), today="2026-12-22").messages
    assert "※右肩上がりの条件で2銘柄を外した" in msgs[0].split(CORE_TITLE)[1]
    assert "右肩上がり" not in msgs[1]
    # 日足が足りない日は休みにして、1通目の頭で伝える
    info2 = {**info, "skipped": True, "removed_core": 0}
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([_core("1111.T")], [], {"trend_quality": info2}))
    msgs = pipeline.build_report(refs=_refs(), today="2026-12-22", header_note="（遅れて実行）").messages
    head = msgs[0].split("\n")
    assert head[1] == "（遅れて実行）" and head[2] == pipeline.TQ_SKIP_NOTE
    assert "銘柄を外した" not in msgs[0]


def test_long_messages_are_split_at_line_breaks():
    lines = [f"{i:03d} " + "あ" * 60 for i in range(200)]
    parts = split_message("\n".join(lines))
    assert len(parts) == 3 and all(len(x) <= MAX_CHARS for x in parts)
    assert "\n".join(parts).split("\n") == lines               # 抜け・重なりなし
    assert split_message("短い") == ["短い"]
    long_line = "い" * (MAX_CHARS + 10)
    parts = split_message("頭\n" + long_line + "\n尻")
    assert "".join(parts).replace("\n", "") == "頭" + long_line + "尻" and all(len(x) <= MAX_CHARS for x in parts)


class _Resp:
    def __init__(self, code=200):
        self.status_code = code
        self.text = "ok"


def test_worker_sends_all_six(monkeypatch):
    sent = []
    monkeypatch.setenv("WORKER_URL", "https://example.invalid/push")
    monkeypatch.setattr(notify.requests, "post", lambda url, headers=None, json=None, timeout=None: sent.append(json) or _Resp())
    res = notify.send_line([f"m{i}" for i in range(1, 7)])
    assert [p["text"] for p in sent] == [f"m{i}" for i in range(1, 7)]
    assert res == {"via": "worker", "codes": [200] * 6, "ok": True}


def test_worker_retries_server_errors_but_not_client_errors(monkeypatch):
    codes = iter([500, 200, 403])
    calls = []
    monkeypatch.setenv("WORKER_URL", "https://example.invalid/push")
    monkeypatch.setattr(notify, "RETRY_WAIT", 0)
    monkeypatch.setattr(notify.requests, "post", lambda url, headers=None, json=None, timeout=None: calls.append(json) or _Resp(next(codes)))
    res = notify.send_line(["a", "b"])
    assert [c["text"] for c in calls] == ["a", "a", "b"]     # 500 は取り直す、403 は取り直さない
    assert res["codes"] == [200, 403] and res["ok"] is False


def test_broadcast_splits_into_fives(monkeypatch):
    sent = []
    monkeypatch.delenv("WORKER_URL", raising=False)
    monkeypatch.setenv("LINE_TOKEN", "dummy")
    monkeypatch.setattr(notify.requests, "post", lambda url, headers=None, json=None, timeout=None: sent.append(json) or _Resp())
    notify.send_line([f"m{i}" for i in range(1, 7)])
    assert [len(p["messages"]) for p in sent] == [5, 1]


def test_run_shintenchi_uses_one_year_daily_when_available(monkeypatch):
    idx = pd.bdate_range(end="2026-12-11", periods=250)
    c = np.linspace(1000, 1200, 250)
    long_df = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6}, index=idx)
    short_df = long_df.tail(82)          # 日報の銘柄ループは4か月分
    extras = {
        "liquid": {"1111.T": ("名前", "機械", short_df), "2222.T": ("名前2", "機械", short_df)},
        "breadth": shintenchi.BreadthCollector(),
    }
    monkeypatch.setattr(pipeline.shintenchi, "fetch_daily", lambda tickers: {"1111.T": long_df})
    monkeypatch.setattr(pipeline.shintenchi, "fetch_weekly", lambda tickers: {})
    monkeypatch.setattr(pipeline.shintenchi, "fetch_index", lambda t: None)
    seen = {}

    def fake_screen(daily, weekly, breadth):
        seen.update({t: len(v[2]) for t, v in daily.items()})
        return {"info": {}, "n_candidates": 0, "bottoms": [], "stages": {}, "errors": 0}

    monkeypatch.setattr(pipeline.shintenchi, "screen", fake_screen)
    result, err = pipeline.run_shintenchi(extras)
    assert err == ""
    assert seen == {"1111.T": 250, "2222.T": 82}   # 1年分が取れなかった銘柄は4か月分で判定
