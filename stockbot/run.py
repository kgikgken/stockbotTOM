"""実行の入口（python main.py）。

流れ: 送るかどうか決める → 参照データ（銘柄リスト・決算日）の更新 → 日報を作る →
株価が取れていなければ止める → 送る → 記録と答え合わせ。

環境変数（GitHub Actions のワークフローが渡す）
- SOURCE        … 何から起動されたか: worker（Cloudflare の定時起動）/ schedule（GitHub の定期実行）/ manual
- TOKEN_EXPIRES … Worker が使う GitHub のトークンの期限（Worker が渡す）
- DRY_RUN=1     … お試し実行。LINE に送らず文面を表示する（記録はコミットされない）
- FORCE=1       … 送信済み・休業日などの判定をせずに作って送る（手で送り直すとき）
"""
from __future__ import annotations

import os
import traceback
from datetime import datetime, timedelta

import shintenchi

from . import record
from .clock import data_date, holidays_cover, in_window, is_trading_day, jst_now, target_session
from .config import CFG
from .data import trim_to
from .notify import send_line
from .pipeline import build_report
from .references import refresh
from .report import build_stop_notice

R = CFG["run"]
TOKEN_WARN_DAYS = 14


def flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() not in ("", "0", "false", "no")


def write_debug_files(messages: list[str]) -> None:
    # ローカル/Actionsデバッグ用: ファイルにも書き出し
    try:
        with open("line_message.txt", "w", encoding="utf-8") as f:
            for i, m in enumerate(messages, 1):
                f.write(f"===== MESSAGE {i} =====\n")
                f.write(m)
                f.write("\n\n")
    except Exception:
        pass


def skip_reason(now: datetime, source: str, target, force: bool) -> str:
    """送らない理由（送るなら空文字）。"""
    if force:
        return ""
    rec = record.load_record(target)
    if rec and rec.get("status") == "sent":
        return f"{target} 向けの日報は送信済み"
    today = now.date()
    if source == "worker" and not is_trading_day(today):
        return "東証の休業日"
    if source == "schedule" and record.worker_recent(now, R["worker_recent_days"]):
        # 朝の日報は Worker に任せる。Worker の時刻を過ぎても今日の分がまだなら（起動に失敗した日）、遅れて来た
        # 予備で送る。引けの後は翌営業日向けになるので、翌朝の Worker に任せる
        if target != today or not in_window(now, [R["backup_after"], "23:59"]):
            return "Worker から起動しているので、GitHub の定期実行では送らない"
    return ""


def token_note(expires: str, now: datetime) -> str:
    """Worker のトークンの期限が近ければ、1通目に出す一行。"""
    try:
        exp = datetime.strptime(expires.strip()[:10], "%Y-%m-%d").date()
    except Exception:
        return ""
    days = (exp - now.date()).days
    if days > TOKEN_WARN_DAYS:
        return ""
    return f"⚠️ 朝の起動に使う GitHub のトークンが {exp:%m/%d} に期限切れになります（作り直しが必要）"


def with_missing_bars(frames: dict, long_frames: dict, cutoff) -> dict:
    """答え合わせに日足が足りない候補（4か月より前に出て、1年分も取っていない銘柄）の分だけ、1年分を取って足す。"""
    need = record.need_long_bars(frames, long_frames)
    if not need:
        return long_frames
    got = {t: trim_to(df, cutoff) for t, df in shintenchi.fetch_daily(need, min_rows=1).items()}
    print(f"run: 答え合わせのための日足 {len(got)}/{len(need)} 銘柄")
    return {**long_frames, **got}


def main() -> int:
    now = jst_now()
    dry = flag("DRY_RUN")
    force = flag("FORCE") or dry
    source = os.getenv("SOURCE", "").strip() or "manual"
    d_date = data_date(now)
    target = target_session(now)
    print(f"run: {now:%Y-%m-%d %H:%M} JST / 起動元 {source} / 日足 {d_date} まで / 日報の日付 {target}"
          f"{' / お試し' if dry else ''}{' / 強制' if force and not dry else ''}")

    reason = skip_reason(now, source, target, force)
    if reason:
        print(f"run: 送らない（{reason}）")
        record.log_trigger(now, source, target, "skip", reason)
        return 0
    # お試し実行は起動の記録に残さない（本番の判定に使うので）

    rec = {
        "target": target.isoformat(), "data_date": d_date.isoformat(),
        "started": now.strftime("%Y-%m-%d %H:%M:%S"), "source": source, "dry_run": dry,
        "token_expires": os.getenv("TOKEN_EXPIRES", "").strip(),
    }
    prev = record.load_record(target) or {}

    # 参照データ（銘柄リスト・決算日）。失敗しても前のファイルで続ける
    try:
        rec["references"] = refresh(now.date())
    except Exception as e:
        rec["references"] = {"error": repr(e)[:200]}
        traceback.print_exc()

    notes = []
    if not in_window(now, R["normal_window"]):
        notes.append(f"（{now:%m/%d %H:%M} に遅れて実行。データは {d_date:%m/%d} の終値まで）")
    tn = token_note(rec["token_expires"], now)
    if tn:
        notes.append(tn)
    if not holidays_cover(now.date() + timedelta(days=60)):
        notes.append("⚠️ 東証の休業日の表を来年分まで伸ばす必要があります")

    report = None
    try:
        report = build_report(today=target.isoformat(), header_note="\n".join(notes), cutoff=d_date)
        n_u, n_f = report.extras.get("n_universe", 0), report.extras.get("n_fetched", 0)
        rec["coverage"] = {"universe": n_u, "fetched": n_f, "liquid": len(report.extras.get("liquid", {}))}
        rec["market"] = report.market
        rec["sectors"] = [{"name": x["name"], "chg": round(x["chg"], 2)} for x in report.top3_sectors]
        rec["trend_quality"] = report.extras.get("trend_quality")
        fr = report.fib_result or {}
        rec["fib"] = {"mode": report.fib_mode, "checked": fr.get("n_checked"), "stopped": fr.get("n_tomatta"),
                      "kita": fr.get("n_kita"), "kisou": fr.get("n_kisou"), "error": report.fib_error or None}
        if report.fib_mode == "log":     # 記録だけのときは、出していない候補もここに残す
            rec["fib"]["candidates"] = [{k: r.get(k) for k in ("ticker", "kind", "pos", "low", "high", "entry", "tp", "sl")}
                                        for r in fr.get("candidates", [])]
        rec["shintenchi"] = {k: (report.sh_result or {}).get(k) for k in ("n_candidates", "n_too_high", "n_not_right")}
        coverage = n_f / n_u if n_u else 0.0
        m = report.market
        print(f"run: 地合い {m['score']}点（{m['label']}） 米国4指数の平均 {m.get('us_avg')}% VIX {m.get('vix')} "
              f"米10年 {m.get('y10')}%")
        print(f"run: 株価を取れた銘柄 {n_f}/{n_u}（{coverage:.0%}）")
        if coverage < R["min_coverage"]:
            status = "stopped"
            reason = f"株価を取れた銘柄が少ない（{n_f:,}/{n_u:,}）。Yahoo の不調の可能性"
        else:
            status = "ready"
    except Exception as e:
        traceback.print_exc()
        status = "error"
        reason = f"日報を作る途中でエラー（{type(e).__name__}）"
        rec["error"] = repr(e)[:500]

    if status == "ready":
        messages = report.messages
        print(f"run: 送る文面 {len(messages)} 通（文字数 {', '.join(str(len(m)) for m in messages)}）")
        rec["lists"] = record.compact_lists(report)
    else:
        rec["stop_reason"] = reason
        messages = [build_stop_notice(target.isoformat(), reason)]
        if prev.get("notice_sent") and not dry:
            print("run: 停止のお知らせは送信済みなので、もう送らない")
            messages = []
    rec["messages"] = messages
    write_debug_files(messages)

    if dry:
        print("DRY_RUN のため LINE には送りません。")
        for i, m in enumerate(messages, 1):
            print(f"\n===== MESSAGE {i} =====")
            print(m)
        rec["status"] = "dry_run" if status == "ready" else f"dry_run_{status}"
    elif messages:
        res = send_line(messages)
        rec["send"] = res
        if status == "ready":
            rec["status"] = "sent" if res["ok"] else "send_failed"
        else:
            rec["status"] = status
            rec["notice_sent"] = bool(res["ok"])
    else:
        rec["status"] = status
        rec["notice_sent"] = True

    rec["finished"] = jst_now().strftime("%Y-%m-%d %H:%M:%S")
    record.save_record(rec)
    if not dry:
        record.log_trigger(now, source, target, rec["status"], rec.get("stop_reason", ""))

    # 候補の一覧と答え合わせ（日報を作れたときだけ）。お試し実行はファイルを変えずに表示だけ
    if status == "ready" and report is not None:
        try:
            frames = report.extras.get("frames", {})
            long_frames = with_missing_bars(frames, report.extras.get("frames_1y") or {}, d_date)
            picks = record.picks_from_lists(rec["lists"], target)
            if dry:
                out = record.update_outcomes(frames, d_date, extra_picks=picks, save=False, long_frames=long_frames)
            else:
                if rec["status"] == "sent":
                    record.save_picks(picks)
                out = record.update_outcomes(frames, d_date, long_frames=long_frames)
            print(record.summarize(out))
        except Exception:
            traceback.print_exc()

    print(f"run: 結果 {rec['status']}")
    return 0 if rec["status"] in ("sent", "dry_run") else 1
