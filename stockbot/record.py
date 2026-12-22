"""実行の記録と答え合わせ。

- data/runs/<取引日>.json … その日の日報の記録（送った文面・候補・地合い・取れた銘柄数・送信結果）
- data/runs/triggers.csv  … 起動のたびに1行（いつ・何から起動されたか・どうしたか）。GitHub の遅れの確認にも使う
- data/picks.csv          … 配信した候補（IN目安・目標・損切り）
- data/outcomes.csv       … 答え合わせ（毎回、新しい日足で計算し直す）

答え合わせのルール（config の [run]）
- Core・Watch・新天地流の買い候補・フィボナッチ23.6%: IN目安に指値。fill_days 営業日のうちに安値が届けば買えた
  （寄りが下なら寄りで）。買えたら、損切り（安値が SL 以下）→ 目標（高値が TP 以上）の順に見て、hold_days 営業日で
  終わり（終値）。同じ日に両方届いたら損切りにする（悪いほうに数える）。
  フィボナッチは IN目安 = 23.6%の線、目標 = 50%の線、損切り = 下値の1%下（仮。確かめで決める）。
- 新天地流の底打ち候補: 日報の日の寄りで買い、損切り・目標・hold_days。
- ShortTerm（2026-12-22 にやめた。過去の分だけ）: 日報の日の寄りで買い、short_days 営業日のうちに TP に届いたか。
"""
from __future__ import annotations

import csv
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CFG, path

R = CFG["run"]
TRIGGER_COLS = ["started", "source", "target", "action", "note"]
PICK_COLS = ["date", "list", "ticker", "name", "price", "entry", "tp", "sl"]
OUTCOME_COLS = ["date", "list", "ticker", "name", "entry", "tp", "sl", "status",
                "fill_date", "fill_price", "exit_date", "exit_price", "ret_pct", "days", "checked"]
LIST_NAMES = {"core": "Core", "watch": "Watch", "fib": "フィボナッチ23.6%", "short": "ShortTerm（やめた一覧）",
              "sh_buy": "新天地流・買い", "sh_bottom": "新天地流・底打ち"}
MARKET_ENTRY = ("short", "sh_bottom")      # 寄りで買う一覧（それ以外は IN目安の指値）
FINAL = ("目標到達", "損切り", "期限", "買えず")


def runs_dir() -> Path:
    d = path("runs_dir")
    d.mkdir(parents=True, exist_ok=True)
    return d


# ==========================================
# 起動の記録
# ==========================================

def log_trigger(now: datetime, source: str, target: date, action: str, note: str = "") -> None:
    p = runs_dir() / "triggers.csv"
    new = not p.exists()
    with open(p, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(TRIGGER_COLS)
        w.writerow([now.strftime("%Y-%m-%d %H:%M"), source, target.isoformat(), action, note])


def worker_recent(now: datetime, days: int) -> bool:
    """Cloudflare の Worker からの起動が最近（days 日以内）あったか。"""
    p = runs_dir() / "triggers.csv"
    if not p.exists():
        return False
    since = (now - timedelta(days=days)).strftime("%Y-%m-%d %H:%M")
    with open(p, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("source") == "worker" and row.get("started", "") >= since:
                return True
    return False


# ==========================================
# 日報の記録
# ==========================================

def record_path(target: date) -> Path:
    return runs_dir() / f"{target.isoformat()}.json"


def load_record(target: date) -> dict | None:
    p = record_path(target)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _clean(o):
    """JSON にできない値（NaN・numpy の数・日付）を直す。"""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_record(rec: dict) -> Path:
    """お試し実行の記録は <日付>.dryrun.json に書く（本番の記録・送信済みの判定に混ざらないように）。"""
    p = record_path(date.fromisoformat(rec["target"]))
    if rec.get("dry_run"):
        p = p.with_name(p.stem + ".dryrun.json")
    text = json.dumps(_clean(rec), ensure_ascii=False, indent=1, default=_json_default, allow_nan=False)
    p.write_text(text + "\n", encoding="utf-8")
    return p


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    return str(o)


def _round(x, nd=2):
    try:
        x = float(x)
    except Exception:
        return None
    return round(x, nd) if np.isfinite(x) else None


def compact_lists(report) -> dict:
    """記録に残す候補（文面に出たもの）。Core/Watch には右肩上がりの指標（tq）も残す。"""
    from .trend_quality import brief

    keep_cw = ("ticker", "name", "sector", "class", "entry_edge", "theme_score", "market_fit", "final_rank",
               "price", "entry_price", "tp", "sl", "rr", "reasons", "sh_warn")
    out = {
        "core": [{**{k: r.get(k) for k in keep_cw}, "tq": brief(r.get("tq"))} for r in report.core],
        "watch": [{**{k: r.get(k) for k in keep_cw}, "tq": brief(r.get("tq"))} for r in report.watch],
    }
    if getattr(report, "fib_mode", "off") == "show" and getattr(report, "fib_result", None):
        out["fib"] = [
            {"ticker": r["ticker"], "name": r["name"], "sector": r.get("sector"), "kind": r["kind"],
             "pos": _round(r["pos"], 3), "low": _round(r["low"]), "high": _round(r["high"]), "low_date": r["low_date"],
             "high_date": r["high_date"], "swing": _round(r["swing"], 3), "price": r["price"], "entry": r["entry"],
             "tp": r["tp"], "sl": r["sl"]}
            for r in report.fib_result.get("candidates", [])
        ]
    sh = report.sh_result or {}
    out["sh_buy"] = [
        {"ticker": r["ticker"], "name": r["name"], "price": _round(r.get("price")), "stage": r.get("stage"),
         "score": r.get("score"), "buy_low": _round(r.get("buy_low")), "buy_high": _round(r.get("buy_high")),
         "tp": _round(r.get("tp")), "sl": _round(r.get("sl")), "labels": r.get("labels")}
        for r in sh.get("candidates", [])
    ]
    out["sh_bottom"] = [
        {"ticker": r["ticker"], "name": r["name"], "price": _round(r.get("price")), "kind": r.get("kind"),
         "tp": _round(r.get("tp")), "sl": _round(r.get("sl"))}
        for r in sh.get("bottoms", [])
    ]
    return out


# ==========================================
# 候補の一覧と答え合わせ
# ==========================================

def _num(x) -> str:
    """CSV に書く数字（整数ならそのまま、小数は2桁）。空・欠けは空文字。"""
    try:
        v = float(x)
    except Exception:
        return ""
    if not np.isfinite(v):
        return ""
    return str(int(v)) if v == int(v) else f"{v:.2f}"


def picks_from_lists(lists: dict, target: date) -> list[dict]:
    rows = []
    d = target.isoformat()
    for r in lists.get("core", []) + lists.get("watch", []):
        rows.append({"date": d, "list": r["class"], "ticker": r["ticker"], "name": r["name"], "price": r["price"],
                     "entry": r["entry_price"], "tp": r["tp"], "sl": r["sl"]})
    for r in lists.get("fib", []):
        rows.append({"date": d, "list": "fib", "ticker": r["ticker"], "name": r["name"], "price": r["price"],
                     "entry": r["entry"], "tp": r["tp"], "sl": r["sl"]})
    for r in lists.get("short", []):            # やめる前の記録だけ
        rows.append({"date": d, "list": "short", "ticker": r["ticker"], "name": r["name"], "price": r["price"],
                     "entry": "", "tp": r["tp_short"], "sl": ""})
    for r in lists.get("sh_buy", []):
        entry = _round((r["buy_low"] + r["buy_high"]) / 2) if r.get("buy_low") and r.get("buy_high") else ""
        rows.append({"date": d, "list": "sh_buy", "ticker": r["ticker"], "name": r["name"], "price": r["price"],
                     "entry": entry, "tp": r["tp"], "sl": r["sl"]})
    for r in lists.get("sh_bottom", []):
        rows.append({"date": d, "list": "sh_bottom", "ticker": r["ticker"], "name": r["name"], "price": r["price"],
                     "entry": "", "tp": r["tp"], "sl": r["sl"]})
    for row in rows:
        for k in ("price", "entry", "tp", "sl"):
            row[k] = _num(row[k])
    return rows


def load_picks() -> pd.DataFrame:
    p = path("picks")
    if not p.exists():
        return pd.DataFrame(columns=PICK_COLS)
    return pd.read_csv(p, dtype=str).fillna("")


def save_picks(new_rows: list[dict]) -> pd.DataFrame:
    """同じ日・一覧・銘柄は新しいほうで置き換える（同じ日の日報を作り直したとき）。"""
    old = load_picks()
    new = pd.DataFrame(new_rows, columns=PICK_COLS).astype(str) if new_rows else pd.DataFrame(columns=PICK_COLS)
    if len(new):
        dates = set(new["date"])
        old = old[~old["date"].isin(dates)]
    df = pd.concat([old, new], ignore_index=True)
    df = df.sort_values(["date", "list", "ticker"], kind="stable").reset_index(drop=True)
    df.to_csv(path("picks"), index=False, encoding="utf-8", lineterminator="\n")
    return df


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    s = df[name]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s.astype(float)


def ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """答え合わせ用に Open/High/Low/Close だけの表にする（yfinance の2段の列名にも対応）。"""
    out = pd.DataFrame({k: _col(df, k) for k in ("Open", "High", "Low", "Close")})
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    return out.dropna()


def _f(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def evaluate_pick(pick: dict, bars: pd.DataFrame, hold_days: int, fill_days: int, short_days: int) -> dict:
    """1つの候補の結果。bars は日報の日（pick['date']）以降の日足（Open/High/Low/Close）。"""
    out = {"status": "途中", "fill_date": "", "fill_price": "", "exit_date": "", "exit_price": "",
           "ret_pct": "", "days": ""}
    if bars is None or len(bars) == 0:
        return out
    o, h, l, c = (bars[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    dates = [d.strftime("%Y-%m-%d") for d in bars.index]
    entry, tp, sl = _f(pick.get("entry")), _f(pick.get("tp")), _f(pick.get("sl"))
    lst = pick["list"]

    # 買い
    if lst in MARKET_ENTRY:
        fi, fill = 0, float(o[0])
    else:
        if not np.isfinite(entry):
            return out
        fi = None
        for i in range(min(fill_days, len(bars))):
            if l[i] <= entry:
                fi, fill = i, float(min(o[i], entry))
                break
        if fi is None:
            if len(bars) >= fill_days:
                out["status"] = "買えず"
            return out
    out["fill_date"], out["fill_price"] = dates[fi], round(fill, 2)

    # 売り
    horizon = short_days if lst == "short" else hold_days
    last = fi + horizon - 1
    exit_i, exit_p, status = None, None, None
    for j in range(fi, min(len(bars), last + 1)):
        first = j == fi
        if np.isfinite(sl) and l[j] <= sl:
            exit_i, status = j, "損切り"
            exit_p = (sl if fill > sl else fill) if first else min(o[j], sl)
            break
        if np.isfinite(tp) and h[j] >= tp:
            exit_i, status = j, "目標到達"
            exit_p = tp if first else max(o[j], tp)
            break
    if exit_i is None:
        if len(bars) > last:
            exit_i, exit_p, status = last, float(c[last]), "期限"
        else:   # まだ終わっていない（今の終値で途中の損益）
            j = len(bars) - 1
            out["ret_pct"] = round((float(c[j]) / fill - 1) * 100, 2)
            out["days"] = j - fi + 1
            return out
    out.update({"status": status, "exit_date": dates[exit_i], "exit_price": round(float(exit_p), 2),
                "ret_pct": round((float(exit_p) / fill - 1) * 100, 2), "days": exit_i - fi + 1})
    return out


def update_outcomes(frames: dict, checked: date, extra_picks: list[dict] | None = None,
                    save: bool = True) -> pd.DataFrame:
    """配信した候補を、取った日足で答え合わせし直す。終わった結果は日足が取れなくなっても残す。

    お試し実行は save=False（ファイルは変えない）。extra_picks はまだ保存していない今回の候補。
    """
    picks = load_picks()
    if extra_picks:
        extra = pd.DataFrame(extra_picks, columns=PICK_COLS).astype(str)
        picks = pd.concat([picks[~picks["date"].isin(set(extra["date"]))], extra], ignore_index=True)
    p = path("outcomes")
    old = pd.read_csv(p, dtype=str).fillna("") if p.exists() else pd.DataFrame(columns=OUTCOME_COLS)
    old_final = {(r["date"], r["list"], r["ticker"]): r for r in old.to_dict("records") if r["status"] in FINAL}
    rows = []
    for pk in picks.to_dict("records"):
        key = (pk["date"], pk["list"], pk["ticker"])
        if key in old_final:
            rows.append(old_final[key])
            continue
        df = frames.get(pk["ticker"])
        res = {"status": "途中", "fill_date": "", "fill_price": "", "exit_date": "", "exit_price": "",
               "ret_pct": "", "days": ""}
        if df is not None:
            bars = ohlc(df)
            bars = bars[bars.index >= pd.Timestamp(pk["date"])]
            res = evaluate_pick(pk, bars, R["hold_days"], R["fill_days"], R["short_days"])
        rows.append({**{k: pk[k] for k in ("date", "list", "ticker", "name", "entry", "tp", "sl")},
                     **res, "checked": checked.isoformat()})
    df = pd.DataFrame(rows, columns=OUTCOME_COLS)
    if save:
        df.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
    return df


def summarize(outcomes: pd.DataFrame) -> str:
    """一覧ごとのまとめ（python -m stockbot.outcomes で表示）。"""
    if outcomes is None or len(outcomes) == 0:
        return "まだ答え合わせする候補がありません。"
    df = outcomes.copy()
    df["ret"] = pd.to_numeric(df["ret_pct"], errors="coerce")
    lines = [f"答え合わせ（{df['date'].min()}〜{df['date'].max()} の日報、{len(df)} 件）"]
    for key, name in LIST_NAMES.items():
        g = df[df["list"] == key]
        if len(g) == 0:
            continue
        done = g[g["status"].isin(("目標到達", "損切り", "期限"))]
        n = len(done)
        cnt = g["status"].value_counts()
        parts = [f"{name}: {len(g)} 件"]
        if n:
            win = (done["ret"] > 0).mean() * 100
            parts.append(f"終わった {n} 件の平均 {done['ret'].mean():+.2f}%、プラス {win:.0f}%")
        parts.append("、".join(f"{s} {int(cnt.get(s, 0))}" for s in ("目標到達", "損切り", "期限", "買えず", "途中")
                              if cnt.get(s, 0)))
        lines.append(" / ".join(parts))
    return "\n".join(lines)
