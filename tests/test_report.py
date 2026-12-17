"""日報の組み立てと送信のテスト（yfinance・LINE には触らない）。"""
import numpy as np
import pandas as pd

import shintenchi
from stockbot import notify, pipeline
from stockbot.screen import Refs


def _refs():
    empty = pd.DataFrame()
    return Refs(universe=pd.DataFrame(columns=["ticker", "name", "sector"]), earnings=empty, credit=empty)


def _core(ticker):
    return {
        "ticker": ticker, "name": "テスト", "sector": "機械", "class": "core",
        "entry_edge": 80, "theme_score": 70, "market_fit": 80, "final_rank": 70.0,
        "price": 1000, "buy_low": 980, "buy_high": 1000, "tp": 1100, "sl": 950,
        "entry_price": 990, "rr": 2.2, "news_score": 0, "news_flag": "", "reasons": "",
    }


def _patch_market(monkeypatch):
    monkeypatch.setattr(pipeline, "calc_market_summary", lambda: {"score": 50, "label": "中立", "regime": "neutral"})
    monkeypatch.setattr(pipeline, "fetch_topix17_moves", lambda *a: ([], "なし"))


def test_six_messages_with_warning_on_core(monkeypatch):
    _patch_market(monkeypatch)
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([_core("1111.T"), _core("2222.T")], [], [], {}))
    result = {
        "candidates": [], "n_candidates": 0, "bottoms": [],
        "info": {
            "1111.T": {"stage": "天井圏", "dangers": ["高値圏で値動きが荒い"]},
            "2222.T": {"stage": "上昇中", "dangers": []},
        },
        "stages": {"天井圏": 1, "上昇中": 1}, "weekly_ok": True, "n_daily": 2, "n_weekly": 2, "errors": 0,
    }
    monkeypatch.setattr(pipeline, "run_shintenchi", lambda extras, cutoff=None: (result, ""))
    msgs = pipeline.build_report(refs=_refs(), today="2026-12-18").messages
    assert len(msgs) == 6
    assert msgs[0].startswith("📅 2026-12-18 stockbotTOM 日報")
    core_msg = msgs[1]
    assert "⚠ 新天地流: 週足は天井圏（相場の一生の右側） / 高値圏で値動きが荒い" in core_msg
    block_2222 = core_msg.split("2222.T")[1]
    assert "⚠" not in block_2222
    assert msgs[5].startswith("◆ 相場の一生チェック（新天地流）")


def test_shintenchi_failure_does_not_break_report(monkeypatch):
    _patch_market(monkeypatch)
    extras = {"liquid": {"1111.T": ("x", "y", None)}, "breadth": shintenchi.BreadthCollector()}
    monkeypatch.setattr(pipeline, "screen_all", lambda market, refs, cutoff=None: ([_core("1111.T")], [], [], extras))

    def boom(tickers, **kw):
        raise RuntimeError("yahoo down")

    monkeypatch.setattr(pipeline.shintenchi, "fetch_daily", lambda tickers: {})
    monkeypatch.setattr(pipeline.shintenchi, "fetch_index", lambda t: None)
    monkeypatch.setattr(pipeline.shintenchi, "fetch_weekly", boom)
    msgs = pipeline.build_report(refs=_refs(), today="2026-12-18").messages
    assert len(msgs) == 6
    assert "1111.T" in msgs[1] and "⚠" not in msgs[1]
    assert "エラー" in msgs[5]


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
