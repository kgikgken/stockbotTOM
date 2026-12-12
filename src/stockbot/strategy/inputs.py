"""Placeholder values for the prompts (docs/STRATEGY.md §3).

Business-day logic, the target trading day, recent themes, holdings and budget.
The prompt text itself is never rewritten: only ``{{KEY}}`` placeholders are
filled (docs/STRATEGY.md §0.1).
"""
from __future__ import annotations

import csv
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Mapping, Optional

JST = timezone(timedelta(hours=9))
CUTOFF_HOUR = 15  # from 15:00 JST the target is the next business day (§3)
PLACEHOLDER_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
VERSION_RE = re.compile(r"（(v[0-9][0-9.]*)）")
HOLDINGS_COLUMNS = ["code", "name", "buy_date", "buy_price", "shares", "reason",
                    "exit_if", "t1", "stop", "horizon_end"]
DEFAULT_BUDGET_YEN = 1_000_000
NONE_TEXT = "なし"
EMPTY_TEXT = "（なし）"


def now_jst() -> datetime:
    """Current time in JST (§1)."""
    return datetime.now(JST)


def load_holidays(path: Path) -> set[date]:
    """Read ``tse_holidays.csv`` (columns: date, kind, name). Missing file -> empty set (§1)."""
    out: set[date] = set()
    if not path.exists():
        return out
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                out.add(date.fromisoformat(str(row.get("date", "")).strip()))
            except ValueError:
                continue
    return out


def is_business_day(d: date, holidays: set[date]) -> bool:
    """Weekday and not a TSE holiday (§1)."""
    return d.weekday() < 5 and d not in holidays


def next_business_day(d: date, holidays: set[date]) -> date:
    """First business day strictly after ``d`` (§3)."""
    x = d + timedelta(days=1)
    while not is_business_day(x, holidays):
        x += timedelta(days=1)
    return x


def previous_business_day(d: date, holidays: set[date]) -> date:
    """Last business day strictly before ``d`` (§5.1: data up to the previous close)."""
    x = d - timedelta(days=1)
    while not is_business_day(x, holidays):
        x -= timedelta(days=1)
    return x


def target_date(now: datetime, holidays: set[date]) -> date:
    """Target trading day (§3): before 15:00 JST today if it is a business day, else next."""
    local = now.astimezone(JST)
    d = local.date()
    if local.hour >= CUTOFF_HOUR:
        return next_business_day(d, holidays)
    return d if is_business_day(d, holidays) else next_business_day(d, holidays)


def business_days_inclusive(start: date, end: date, holidays: set[date]) -> int:
    """Number of business days in ``[start, end]`` (0 if end < start). Used for §12 horizon."""
    if end < start:
        return 0
    n = 0
    x = start
    while x <= end:
        if is_business_day(x, holidays):
            n += 1
        x += timedelta(days=1)
    return n


def format_now(now: datetime) -> str:
    """``YYYY-MM-DD HH:MM`` in JST (§3 ``{{NOW}}``)."""
    return now.astimezone(JST).strftime("%Y-%m-%d %H:%M")


def placeholders(template: str) -> set[str]:
    """Placeholder names used in a prompt (§3)."""
    return set(PLACEHOLDER_RE.findall(template))


def fill(template: str, values: Mapping[str, str]) -> str:
    """Fill every ``{{KEY}}`` of the template (§0.1, §3).

    Raises KeyError when the template uses a placeholder that ``values`` lacks, so
    no ``{{...}}`` can reach Claude. The substitution is a single pass: text inside
    the inserted values (for example JSON) is not scanned again.
    """
    missing = sorted(placeholders(template) - set(values))
    if missing:
        raise KeyError(f"placeholders without values: {', '.join(missing)}")
    return PLACEHOLDER_RE.sub(lambda m: str(values[m.group(1)]), template)


def prompt_version(text: str) -> str:
    """Version such as ``v1.0`` from the first line of a prompt (§7: not written by the AI)."""
    first = text.splitlines()[0] if text else ""
    m = VERSION_RE.search(first)
    return m.group(1) if m else ""


def recent_themes(strategy_dir: Path, target: date, n: int = 5) -> str:
    """``{{RECENT_THEMES}}``: the last ``n`` stage-1 outputs before ``target`` (§3).

    One line per day, the same format as the manual send page:
    ``- YYYY-MM-DD：見出し「a／b／c」 テーマ：名前（状態・業種／業種）：summary``.
    """
    lines: list[str] = []
    for path in sorted(strategy_dir.glob("????-??-??/stage1.json"), reverse=True):
        try:
            d = date.fromisoformat(path.parent.name)
        except ValueError:
            continue
        if d >= target:
            continue
        try:
            j = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(j, dict):
            continue
        heads = "／".join(str(x) for x in (j.get("headlines") or []))
        themes = "、".join(
            f"{t.get('name', '')}（{t.get('status', '')}・{'／'.join(t.get('sectors') or [])}）"
            f"：{t.get('summary', '')}"
            for t in (j.get("themes") or []) if isinstance(t, dict))
        lines.append(f"- {d.isoformat()}：見出し「{heads}」 テーマ：{themes}")
        if len(lines) >= n:
            break
    return "\n".join(lines) if lines else EMPTY_TEXT


def load_holdings(path: Path) -> list[dict[str, str]]:
    """Rows of ``data/strategy/holdings.csv`` with a code (§9). Missing file -> []."""
    if not path.exists():
        return []
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            clean = {k: str(row.get(k) or "").strip() for k in HOLDINGS_COLUMNS}
            if clean["code"]:
                rows.append(clean)
    return rows


def holdings_codes(rows: Iterable[Mapping[str, str]]) -> str:
    """``{{HOLDINGS_CODES}}`` (§3)."""
    codes = [r["code"] for r in rows if r.get("code")]
    return "、".join(dict.fromkeys(codes)) if codes else NONE_TEXT


def holdings_text(rows: Iterable[Mapping[str, str]]) -> str:
    """``{{HOLDINGS}}``: one sentence per holding (§3, §9)."""
    def v(row: Mapping[str, str], key: str, suffix: str = "") -> str:
        x = row.get(key) or ""
        return f"{x}{suffix}" if x else "空欄"

    out = []
    for r in rows:
        out.append(
            f"{r.get('code', '')} {r.get('name', '')}：買った日 {v(r, 'buy_date')}、"
            f"買値 {v(r, 'buy_price', '円')}、{v(r, 'shares', '株')}、"
            f"買った理由：{v(r, 'reason')}、撤退条件：{v(r, 'exit_if')}、"
            f"買ったときの目標① {v(r, 't1', '円')}、損切りライン {v(r, 'stop', '円')}、"
            f"保有の目安の最終日 {v(r, 'horizon_end')}")
    return "\n".join(out) if out else NONE_TEXT


def budget_yen(raw: Optional[str]) -> int:
    """``STRATEGY_BUDGET`` in yen; empty or invalid -> 1,000,000 (§3)."""
    try:
        v = int(str(raw).replace(",", "").strip()) if raw not in (None, "") else 0
    except ValueError:
        v = 0
    return v if v > 0 else DEFAULT_BUDGET_YEN


def budget_text(raw: Optional[str]) -> str:
    """``{{BUDGET_PER_STOCK}}`` such as ``100万円`` (§3)."""
    v = budget_yen(raw)
    return f"{v // 10_000}万円" if v % 10_000 == 0 else f"{v:,}円"
