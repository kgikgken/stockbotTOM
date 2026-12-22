"""いつ送るか・止めるか・記録（run.py）。日報の中身・送信・JPX は差し替えて試す。"""
import json
from datetime import datetime

import pandas as pd
import pytest

from stockbot import record, run
from stockbot.clock import JST
from stockbot.config import CFG
from stockbot.pipeline import Report


def jst(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=JST)


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k, v in (("runs_dir", "runs"), ("picks", "picks.csv"), ("outcomes", "outcomes.csv")):
        monkeypatch.setitem(CFG["paths"], k, str(tmp_path / v))
    for k in ("DRY_RUN", "FORCE", "SOURCE", "TOKEN_EXPIRES", "WORKER_URL", "LINE_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    state = {"now": jst(2026, 12, 17, 8, 27), "fetched": 3600, "sent": [], "ok": True, "boom": False}
    monkeypatch.setattr(run, "jst_now", lambda: state["now"])
    monkeypatch.setattr(run, "refresh", lambda today: {"universe": "x", "earnings": "y"})

    def fake_build(today, header_note, cutoff):
        if state["boom"]:
            raise RuntimeError("yahoo")
        state["build"] = (today, header_note, cutoff)
        idx = pd.bdate_range(end=str(cutoff), periods=3)
        frame = pd.DataFrame({"Open": 990.0, "High": 1000.0, "Low": 980.0, "Close": 995.0}, index=idx)
        core = [{"ticker": "1111.T", "name": "A", "sector": "機械", "class": "core", "entry_edge": 80,
                 "theme_score": 50, "market_fit": 60, "final_rank": 60.0, "price": 995, "entry_price": 990,
                 "tp": 1100, "sl": 950, "rr": 1.0, "reasons": "", "sh_warn": ""}]
        msgs = [f"📅 {today} stockbotTOM 日報" + (f"\n{header_note}" if header_note else "")] + [f"m{i}" for i in range(2, 4)]
        return Report(today=today, market={"score": 50, "label": "中立", "regime": "neutral"}, risk_cfg={},
                      core=core, watch=[], top3_sectors=[], top_sector_name="なし", sh_result=None,
                      sh_error="", extras={"n_universe": 3700, "n_fetched": state["fetched"], "liquid": {},
                                           "frames": {"1111.T": frame}}, messages=msgs)

    monkeypatch.setattr(run, "build_report", fake_build)

    def fake_send(messages):
        state["sent"].append(list(messages))
        return {"via": "worker", "codes": [200] * len(messages), "ok": state["ok"]}

    monkeypatch.setattr(run, "send_line", fake_send)
    state["dir"] = tmp_path
    return state


def rec(env, d="2026-12-17"):
    return json.loads((env["dir"] / "runs" / f"{d}.json").read_text(encoding="utf-8"))


def triggers(env):
    return pd.read_csv(env["dir"] / "runs" / "triggers.csv").to_dict("records")


def test_morning_worker_run_sends_once_and_records(env, monkeypatch):
    monkeypatch.setenv("SOURCE", "worker")
    assert run.main() == 0
    assert len(env["sent"]) == 1 and len(env["sent"][0]) == 3
    assert env["build"] == ("2026-12-17", "", pd.Timestamp("2026-12-16").date())
    r = rec(env)
    assert r["status"] == "sent" and r["coverage"]["fetched"] == 3600 and r["lists"]["core"][0]["ticker"] == "1111.T"
    assert record.load_picks()["ticker"].tolist() == ["1111.T"]
    # 同じ日にもう一度起動されても送らない
    env["now"] = jst(2026, 12, 17, 8, 40)
    assert run.main() == 0
    assert len(env["sent"]) == 1
    assert [t["action"] for t in triggers(env)] == ["sent", "skip"]


def test_late_github_run_sends_for_the_next_session_with_a_note(env, monkeypatch):
    monkeypatch.setenv("SOURCE", "schedule")
    env["now"] = jst(2026, 12, 17, 19, 14)
    assert run.main() == 0
    today, note, cutoff = env["build"]
    assert today == "2026-12-18" and str(cutoff) == "2026-12-17"
    assert "19:14 に遅れて実行" in note and "12/17 の終値まで" in note
    assert env["sent"][0][0].startswith("📅 2026-12-18 stockbotTOM 日報\n（12/17 19:14 に遅れて実行")


def test_late_github_run_is_skipped_once_the_worker_runs(env, monkeypatch):
    monkeypatch.setenv("SOURCE", "worker")
    env["now"] = jst(2026, 12, 16, 8, 27)
    run.main()
    monkeypatch.setenv("SOURCE", "schedule")
    env["now"] = jst(2026, 12, 16, 19, 14)        # 遅れて来た 12/16 の定期実行（12/17 向けになる）
    assert run.main() == 0
    assert len(env["sent"]) == 1
    assert triggers(env)[-1]["note"].startswith("Worker から起動しているので")
    env["now"] = jst(2026, 12, 17, 6, 20)         # 前の日の分がほぼ1日遅れて来ても、8:27 の Worker より先には送らない
    run.main()
    assert len(env["sent"]) == 1
    env["now"] = jst(2026, 12, 17, 8, 27)         # 定期実行が時間どおりに来たら送る（Worker より先なら）
    run.main()
    assert len(env["sent"]) == 2


def test_backup_sends_on_a_day_the_worker_failed(env, monkeypatch):
    """Worker が動いている間でも、その日の起動が失敗したら、遅れて来た予備がその日のうちに送る。"""
    monkeypatch.setenv("SOURCE", "worker")
    env["now"] = jst(2026, 12, 16, 8, 27)
    run.main()
    monkeypatch.setenv("SOURCE", "schedule")
    env["now"] = jst(2026, 12, 17, 11, 30)        # 12/17 は Worker が来なかった
    assert run.main() == 0
    assert len(env["sent"]) == 2 and rec(env, "2026-12-17")["status"] == "sent"
    assert "11:30 に遅れて実行" in env["build"][1]
    env["now"] = jst(2026, 12, 17, 15, 40)        # もう1本来ても、同じ日の日報は1回だけ
    run.main()
    assert len(env["sent"]) == 2


def test_worker_does_nothing_on_holidays(env, monkeypatch):
    monkeypatch.setenv("SOURCE", "worker")
    env["now"] = jst(2026, 12, 31, 8, 27)
    assert run.main() == 0
    assert env["sent"] == [] and triggers(env)[0]["note"] == "東証の休業日"


def test_low_coverage_stops_and_notifies_only_once(env, monkeypatch):
    monkeypatch.setenv("SOURCE", "worker")
    env["fetched"] = 500
    assert run.main() == 1
    assert len(env["sent"]) == 1 and len(env["sent"][0]) == 1
    assert env["sent"][0][0].startswith("⚠️ stockbotTOM 2026-12-17 の日報は停止しました\n理由: 株価を取れた銘柄が少ない（500/3,700）")
    r = rec(env)
    assert r["status"] == "stopped" and r["notice_sent"] is True and "lists" not in r
    env["now"] = jst(2026, 12, 17, 8, 50)        # 手で再実行してもまだ取れない → 一言はもう送らない
    monkeypatch.setenv("SOURCE", "manual")
    assert run.main() == 1
    assert len(env["sent"]) == 1
    env["fetched"] = 3600                         # 取れるようになったら日報を送る
    assert run.main() == 0
    assert len(env["sent"]) == 2 and rec(env)["status"] == "sent"


def test_error_while_building_sends_a_stop_notice(env, monkeypatch):
    env["boom"] = True
    assert run.main() == 1
    assert "日報を作る途中でエラー（RuntimeError）" in env["sent"][0][0]
    assert rec(env)["status"] == "error"


def test_send_failure_is_recorded_and_can_be_retried(env, monkeypatch):
    env["ok"] = False
    assert run.main() == 1
    assert rec(env)["status"] == "send_failed"
    env["ok"] = True
    assert run.main() == 0
    assert rec(env)["status"] == "sent"


def test_dry_run_does_not_send(env, monkeypatch):
    monkeypatch.setenv("DRY_RUN", "1")
    env["now"] = jst(2026, 12, 19, 10, 0)        # 土曜でも作る
    assert run.main() == 0
    assert env["sent"] == []
    assert (env["dir"] / "line_message.txt").read_text(encoding="utf-8").count("===== MESSAGE") == 3
    assert rec(env, "2026-12-21.dryrun")["status"] == "dry_run"
    assert not (env["dir"] / "runs" / "2026-12-21.json").exists()
    assert not (env["dir"] / "runs" / "triggers.csv").exists()
    assert not (env["dir"] / "picks.csv").exists() and not (env["dir"] / "outcomes.csv").exists()


def test_token_note():
    now = jst(2026, 12, 17, 8, 27)
    assert run.token_note("2027-12-16 15:00:00 UTC", now) == ""
    assert run.token_note("2026-12-30 15:00:00 UTC", now) == "⚠️ 朝の起動に使う GitHub のトークンが 12/30 に期限切れになります（作り直しが必要）"
    assert run.token_note("", now) == ""


def test_token_note_reaches_the_first_message(env, monkeypatch):
    monkeypatch.setenv("SOURCE", "worker")
    monkeypatch.setenv("TOKEN_EXPIRES", "2026-12-25 15:00:00 UTC")
    run.main()
    assert "12/25 に期限切れ" in env["sent"][0][0]
