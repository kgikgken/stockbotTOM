"""main.py の日報の組み立てと送信のテスト（yfinance・LINE には触らない）。"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if "yfinance" not in sys.modules:
    sys.modules["yfinance"] = types.ModuleType("yfinance")

_cwd = os.getcwd()
os.chdir(ROOT)           # main.py は import 時に universe_jpx.csv を読む
import main  # noqa: E402
os.chdir(_cwd)


def _core(ticker):
    return {
        "ticker": ticker, "name": "テスト", "sector": "機械", "class": "core",
        "entry_edge": 80, "theme_score": 70, "market_fit": 80, "final_rank": 70.0,
        "price": 1000, "buy_low": 980, "buy_high": 1000, "tp": 1100, "sl": 950,
        "entry_price": 990, "rr": 2.2, "news_score": 0, "news_flag": "", "reasons": "",
    }


def test_six_messages_with_warning_on_core(monkeypatch):
    monkeypatch.setattr(main, "calc_market_summary", lambda: {"score": 50, "label": "中立", "regime": "neutral"})
    monkeypatch.setattr(main, "fetch_topix17_moves", lambda: ([], "なし"))
    monkeypatch.setattr(main, "screen_all", lambda market: ([_core("1111.T"), _core("2222.T")], [], [], {}))
    result = {
        "candidates": [], "n_candidates": 0, "bottoms": [],
        "info": {
            "1111.T": {"stage": "天井圏", "dangers": ["高値圏で値動きが荒い"]},
            "2222.T": {"stage": "上昇中", "dangers": []},
        },
        "stages": {"天井圏": 1, "上昇中": 1}, "weekly_ok": True, "n_daily": 2, "n_weekly": 2, "errors": 0,
    }
    monkeypatch.setattr(main, "run_shintenchi", lambda liquid: (result, ""))
    msgs = main.build_line_messages()
    assert len(msgs) == 6
    core_msg = msgs[1]
    assert "⚠ 新天地流: 週足は天井圏（相場の一生の右側） / 高値圏で値動きが荒い" in core_msg
    # 2222.T には警告が付かない
    block_2222 = core_msg.split("2222.T")[1]
    assert "⚠" not in block_2222
    assert msgs[5].startswith("◆ 相場の一生チェック（新天地流）")


def test_shintenchi_failure_does_not_break_report(monkeypatch):
    monkeypatch.setattr(main, "calc_market_summary", lambda: {"score": 50, "label": "中立", "regime": "neutral"})
    monkeypatch.setattr(main, "fetch_topix17_moves", lambda: ([], "なし"))
    extras = {"liquid": {"1111.T": ("x", "y", None)}, "breadth": main.shintenchi.BreadthCollector()}
    monkeypatch.setattr(main, "screen_all", lambda market: ([_core("1111.T")], [], [], extras))

    def boom(tickers, **kw):
        raise RuntimeError("yahoo down")

    monkeypatch.setattr(main.shintenchi, "fetch_weekly", boom)
    msgs = main.build_line_messages()
    assert len(msgs) == 6
    assert "1111.T" in msgs[1] and "⚠" not in msgs[1]
    assert "エラー" in msgs[5]


def test_worker_sends_all_six(monkeypatch):
    sent = []

    class Resp:
        status_code = 200
        text = "ok"

    monkeypatch.setenv("WORKER_URL", "https://example.invalid/push")
    monkeypatch.setattr(main.requests, "post", lambda url, headers=None, json=None, timeout=None: sent.append(json) or Resp())
    main.send_line([f"m{i}" for i in range(1, 7)])
    assert [p["text"] for p in sent] == [f"m{i}" for i in range(1, 7)]


def test_broadcast_splits_into_fives(monkeypatch):
    sent = []

    class Resp:
        status_code = 200
        text = "ok"

    monkeypatch.delenv("WORKER_URL", raising=False)
    monkeypatch.setenv("LINE_TOKEN", "dummy")
    monkeypatch.setattr(main.requests, "post", lambda url, headers=None, json=None, timeout=None: sent.append(json) or Resp())
    main.send_line([f"m{i}" for i in range(1, 7)])
    assert [len(p["messages"]) for p in sent] == [5, 1]


def test_dry_run_does_not_send(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DRY_RUN", "1")
    monkeypatch.setattr(main, "build_line_messages", lambda: [f"m{i}" for i in range(1, 7)])
    called = []
    monkeypatch.setattr(main, "send_line", lambda msgs: called.append(msgs))
    main.main()
    assert called == []
    assert (tmp_path / "line_message.txt").read_text(encoding="utf-8").count("===== MESSAGE") == 6


def test_run_shintenchi_uses_long_daily_when_available(monkeypatch):
    import numpy as np
    import pandas as pd

    idx = pd.bdate_range(end="2026-12-11", periods=250)
    c = np.linspace(1000, 1200, 250)
    long_df = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6}, index=idx)
    short_df = long_df.tail(82)          # 日報の銘柄ループは4か月分
    extras = {
        "liquid": {"1111.T": ("名前", "機械", short_df), "2222.T": ("名前2", "機械", short_df)},
        "breadth": main.shintenchi.BreadthCollector(),
    }
    monkeypatch.setattr(main.shintenchi, "fetch_daily", lambda tickers: {"1111.T": long_df})
    monkeypatch.setattr(main.shintenchi, "fetch_weekly", lambda tickers: {})
    monkeypatch.setattr(main.shintenchi, "fetch_monthly", lambda tickers: {"1111.T": "M"})
    monkeypatch.setattr(main.shintenchi, "fetch_index", lambda t: None)
    seen = {}

    def fake_screen(daily, weekly, breadth, monthly=None, today=None):
        seen.update({t: len(v[2]) for t, v in daily.items()})
        seen["monthly"] = monthly
        return {"info": {}, "n_candidates": 0, "bottoms": [], "stages": {}, "errors": 0}

    monkeypatch.setattr(main.shintenchi, "screen", fake_screen)
    result, err = main.run_shintenchi(extras)
    assert err == ""
    assert seen["monthly"] == {"1111.T": "M"}
    del seen["monthly"]
    assert seen == {"1111.T": 250, "2222.T": 82}   # 長い日足が取れなかった銘柄は4か月分で判定
