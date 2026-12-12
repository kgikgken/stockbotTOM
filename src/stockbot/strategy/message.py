"""LINE text of the morning strategy during the trial (docs/STRATEGY.md §8.2).

Built by code from the JSON files; the AI writes none of it directly. One text
message, at most 4,900 characters (the Worker's limit).
"""
from __future__ import annotations

from datetime import date
from typing import Any, Iterable, Optional

MAX_CHARS = 4900
WEEKDAYS = "月火水木金土日"
CATEGORIES = ("優先", "材料枠", "リバウンド")
TRUNCATED = "…（文字数の上限で以下を省略）"
FOOTER = "※試験中です。売買の判断には使わないでください"


def _yen(v: Any) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    return f"{x:,.0f}円" if x == int(x) else f"{x:,.1f}円"


def _pct(v: Any) -> str:
    try:
        return f"{float(v):+.1f}%"
    except (TypeError, ValueError):
        return "—"


def header(target: date) -> str:
    """First line (§8.2)."""
    return f"【朝の戦略・試験中】{target.isoformat()}（{WEEKDAYS[target.weekday()]}）"


def pick_lines(picks: list[dict], flagged: set[str],
               unchecked: Optional[set[str]] = None) -> list[str]:
    """Picks grouped by category in rank order (§8.2)."""
    lines: list[str] = []
    for cat in CATEGORIES:
        items = sorted((p for p in picks if p.get("category") == cat),
                       key=lambda p: (p.get("rank") or 99))
        if not items:
            continue
        lines.append(cat)
        for p in items:
            code = str(p.get("code"))
            mark = ("（計算違い）" if code in flagged
                    else "（未検算）" if code in (unchecked or set()) else "")
            lines.append(f"{p.get('rank')}. {p.get('code')} {p.get('name', '')}{mark}　"
                         f"{p.get('order_rule', '')}")
            lines.append(f"   損切り {_yen((p.get('stop_loss') or {}).get('price'))}／"
                         f"目標① {_yen(((p.get('targets') or {}).get('t1') or {}).get('price'))}／"
                         f"上値余地 {_pct(p.get('upside_pct'))}")
    return lines


def build_message(target: date, s3: Optional[dict], check: Optional[dict],
                  judge: Optional[dict], failures: Iterable[str],
                  flagged: Optional[set[str]] = None,
                  unchecked: Optional[set[str]] = None) -> str:
    """Whole message (§8.2). Sent even with zero picks or after a failure."""
    lines = [header(target)]
    if s3:
        heads = [h for h in s3.get("headlines") or [] if h]
        if heads:
            lines.append("見出し：" + "／".join(heads))
        if s3.get("input_problem"):
            lines.append(f"入力の問題：{s3['input_problem']}")
        picks = [p for p in s3.get("picks") or [] if isinstance(p, dict)]
        lines += pick_lines(picks, flagged or set(), unchecked) if picks else ["候補：なし"]
        hold = [f"{h.get('code')} {h.get('status')}" for h in s3.get("holdings_review") or []
                if isinstance(h, dict)]
        if hold:
            lines.append("保有：" + "、".join(hold))
    if judge:
        cut = "あり" if judge.get("cutoff") else "なし"
        jl = f"審査：{judge.get('verdict')} {judge.get('total')}／20（足切り{cut}）"
    else:
        jl = "審査：なし"
    if check is not None:
        jl += f"　計算違い {len(flagged or set())}件"
        if unchecked:
            jl += f"・未検算 {len(unchecked)}件"
    lines.append(jl)
    fails = [f for f in failures if f]
    if fails:
        lines.append("止まった段：" + "／".join(fails))
    lines.append(FOOTER)
    text = "\n".join(lines)
    if len(text) > MAX_CHARS:
        keep = MAX_CHARS - len(TRUNCATED) - len(FOOTER) - 2
        text = text[:keep] + "\n" + TRUNCATED + "\n" + FOOTER
    return text
