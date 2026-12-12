"""Reviewer (mode B) and the evaluation log (docs/STRATEGY.md §7).

The reviewer prompt ``prompts/judge.md`` ends with a paste template. Only the
fields mode B uses are filled (【プロンプト③】【出力①】【出力②】【出力③】), and one
sentence asks for a machine-readable summary at the end. Versions come from the
first line of each prompt, never from the AI.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional

from .runner import extract_json

PASTE_MARKER = "以下に審査対象を貼ります。"
SUMMARY_INSTRUCTION = (
    "最後に、次の形のJSONを1つだけ付けてください。"
    '{"verdict": "合格|条件付き合格|不合格", "total": 0〜20, "scores": [10個の0〜2], '
    '"cutoff": true|false, "facts_checked": 件数, "facts_wrong": 件数, "facts_unverified": 件数}')
VERDICTS = ("合格", "条件付き合格", "不合格")
EVAL_COLUMNS = ["date", "v_s1", "v_s2", "v_s3", "v_judge", "verdict", "total", "cutoff",
                "scores", "facts_checked", "facts_wrong", "facts_unverified",
                "check_mismatches", "check_violations", "picks", "failed_stages", "run_started"]


def build_prompt(judge_md: str, s3_template: str, s1_text: str, s2_text: str,
                 s3_text: str) -> str:
    """Reviewer prompt for mode B (§7)."""
    head = judge_md.split(PASTE_MARKER)[0].rstrip()
    return (f"{head}\n\n{PASTE_MARKER}\n\n【プロンプト③】\n{s3_template.strip()}\n\n"
            f"【出力①】\n{s1_text.strip()}\n\n【出力②】\n{s2_text.strip()}\n\n"
            f"【出力③】\n{s3_text.strip()}\n\n{SUMMARY_INSTRUCTION}\n")


def summary_errors(obj: Optional[dict]) -> list[str]:
    """Checks of the summary JSON (§7)."""
    if obj is None:
        return ["末尾のJSONが読めない"]
    errors = []
    if obj.get("verdict") not in VERDICTS:
        errors.append(f"verdict が選択肢にない: {obj.get('verdict')}")
    scores = obj.get("scores")
    if not (isinstance(scores, list) and len(scores) == 10
            and all(isinstance(s, int) and 0 <= s <= 2 for s in scores)):
        errors.append("scores は 0〜2 の整数 10 個")
    total = obj.get("total")
    if not (isinstance(total, int) and 0 <= total <= 20):
        errors.append("total は 0〜20 の整数")
    elif isinstance(scores, list) and len(scores) == 10 and all(isinstance(s, int) for s in scores) \
            and sum(scores) != total:
        errors.append(f"total が scores の合計と違う: {total} != {sum(scores)}")
    if not isinstance(obj.get("cutoff"), bool):
        errors.append("cutoff は true か false")
    for k in ("facts_checked", "facts_wrong", "facts_unverified"):
        if not isinstance(obj.get(k), int):
            errors.append(f"{k} は整数")
    return errors


def parse_summary(text: str) -> tuple[Optional[dict], list[str]]:
    """The summary JSON at the end of the reviewer's answer (§7)."""
    obj = extract_json(text, last=True)
    return obj, summary_errors(obj)


def append_eval_log(path: Path, row: dict) -> None:
    """One row per day in ``eval_log.csv``; a re-run of the same day replaces its row (§7)."""
    rows: list[dict] = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("date") != row.get("date")]
    clean = {k: "" if row.get(k) is None else
             (json.dumps(row[k], ensure_ascii=False) if isinstance(row.get(k), (list, dict)) else str(row[k]))
             for k in EVAL_COLUMNS}
    rows.append(clean)
    rows.sort(key=lambda r: r.get("date", ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EVAL_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in EVAL_COLUMNS})
