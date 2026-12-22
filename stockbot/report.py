"""LINE の文面（日報3通。2026-12-22 から）。

1通目: まとめ（遅れて実行などの一言・地合い・TOPセクター・3行まとめ）＋ Core（本命）
2通目: Watch（注目）＋ フィボナッチ23.6%（来た・来そう）
3通目: 相場の一生チェック（新天地流）

ShortTerm と X投稿用メモは 2026-12-22 にやめた。1通が MAX_CHARS を超えたら行の切れ目で分ける。
"""
from __future__ import annotations

import shintenchi

MAX_CHARS = 4800             # LINE の1通は5000文字まで
FIB_TITLE = "◆ フィボナッチ23.6%（来た・来そう）"


def split_message(text: str, limit: int = MAX_CHARS) -> list[str]:
    """limit 文字を超える文面を、行の切れ目で分ける（1行が limit を超えるときだけ行の途中で切る）。"""
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    cur: list[str] = []
    size = 0
    for line in text.split("\n"):
        while len(line) > limit:
            if cur:
                parts.append("\n".join(cur))
                cur, size = [], 0
            parts.append(line[:limit])
            line = line[limit:]
        add = len(line) + (1 if cur else 0)
        if cur and size + add > limit:
            parts.append("\n".join(cur))
            cur, size, add = [], 0, len(line)
        cur.append(line)
        size += add
    if cur:
        parts.append("\n".join(cur))
    return [p.strip("\n") for p in parts if p.strip()]


def build_three_line_summary(market: dict, top_sector_name: str, core: list[dict], watch: list[dict],
                             fib_rows: list[dict]) -> list[str]:
    lines: list[str] = []

    regime = market["regime"]
    if regime == "risk_on":
        lines.append("・地合いはやや強め。押し目狙いは前向きに検討。")
    elif regime == "risk_off":
        lines.append("・地合いは弱め。新規は慎重に、サイズ控えめ。")
    else:
        lines.append("・地合いは中立〜レンジ。無理なフルベットは不要。")

    if top_sector_name != "なし":
        lines.append(f"・セクターでは「{top_sector_name}」が相対的に優勢。")
    else:
        lines.append("・セクターは全面的に重く、方向感は出にくい。")

    if core:
        lines.append("・中期はCore中心、Watch・フィボナッチの枠も必要に応じて確認。")
    elif watch or fib_rows:
        lines.append("・本命押し目は形成途中。Watch・フィボナッチの枠を中心にチェック。")
    else:
        lines.append("・条件が揃うまで待ち優位。ポジション調整と観察がメイン。")

    return lines


def _removed_line(tq_info: dict | None, key: str) -> str:
    n = (tq_info or {}).get(f"removed_{key}", 0)
    return f"※右肩上がりの条件で{n}銘柄を外した" if n else ""


def core_section(core: list[dict], tq_info: dict | None = None) -> list[str]:
    lines = ["◆ Core（本命候補）"]
    if core:
        for i, r in enumerate(core, 1):
            lines.append(f"{i}. {r['ticker']} {r['name']} / {r['sector']}")
            lines.append(f"   Edge {r['entry_edge']} / Theme {r['theme_score']} / Fit {r['market_fit']}")
            lines.append(f"   IN目安: {r['entry_price']}円 / 現値: {r['price']}円")
            lines.append(f"   TP目安: {r['tp']}円 / SL目安: {r['sl']}円 / RR: {r['rr']:.2f}")
            if r.get("tq_line"):
                lines.append(r["tq_line"])
            if r.get("sh_warn"):
                lines.append(r["sh_warn"])
            lines.append("")
    else:
        lines.append("本命条件を満たす銘柄なし。今日は無理に攻めない選択もあり。")
    note = _removed_line(tq_info, "core")
    if note:
        if lines[-1] != "":
            lines.append("")
        lines.append(note)
    return lines


def watch_section(watch: list[dict], tq_info: dict | None = None) -> list[str]:
    lines = ["◆ Watch（注目候補）"]
    if watch:
        for i, r in enumerate(watch, 1):
            lines.append(f"{i}. {r['ticker']} {r['name']} / {r['sector']}")
            lines.append(f"   Edge {r['entry_edge']} / IN目安: {r['entry_price']}円 / 現値: {r['price']}円")
            if r.get("tq_line"):
                lines.append(r["tq_line"])
            if r.get("sh_warn"):
                lines.append(r["sh_warn"])
            lines.append("")
    else:
        lines.append("現時点で条件を満たす注目押し目候補は少ない。")
    note = _removed_line(tq_info, "watch")
    if note:
        if lines[-1] != "":
            lines.append("")
        lines.append(note)
    return lines


def fib_section(fib_result: dict | None, fib_error: str = "") -> list[str]:
    lines = [FIB_TITLE]
    if fib_result is None:
        lines.append("今日はエラーで作れませんでした（ほかの欄には影響なし）。")
        if fib_error:
            lines.append(f"理由: {fib_error[:120]}")
        return lines
    rows = fib_result.get("candidates", [])
    if not rows:
        lines.append("今日は23.6%の線に来た・来そうな銘柄なし。")
        return lines
    for i, r in enumerate(rows, 1):
        lines.append(f"{i}. {r['ticker']} {r['name']} / {r['sector']}【{r['kind']}】")
        lines.append(f"   上げの波: {round(r['low'])}円 → {round(r['high'])}円（+{r['swing'] * 100:.0f}%）")
        lines.append(f"   IN目安(23.6%): {r['entry']}円 / 現値: {r['price']}円（位置 {r['pos'] * 100:.0f}%）")
        lines.append(f"   TP目安(50%): {r['tp']}円 / SL目安: {r['sl']}円")
        lines.append("")
    more = fib_result.get("n", 0) - len(rows)
    if more > 0:
        lines.append(f"（ほか {more} 銘柄が条件を満たした）")
    return lines


def build_messages(
    today: str,
    market: dict,
    risk_cfg: dict,
    core: list[dict],
    watch: list[dict],
    top3_sectors: list[dict],
    top_sector_name: str,
    sh_result: dict | None,
    sh_error: str,
    fib_result: dict | None = None,
    fib_error: str = "",
    fib_mode: str = "show",
    tq_info: dict | None = None,
    header_note: str = "",
) -> list[str]:
    show_fib = fib_mode == "show"
    fib_rows = (fib_result or {}).get("candidates", []) if show_fib else []

    # ① 今日の結論＋TOP3＋相場3行＋Core
    m1: list[str] = [f"📅 {today} stockbotTOM 日報"]
    if header_note:
        m1.append(header_note)
    m1.append("")
    m1.append("◆ 今日の結論")
    m1.append(f"- 地合いスコア: {market['score']}点（{market['label']} / {risk_cfg['regime_label']}）")
    m1.append(f"- レバ目安: 最大 約{risk_cfg['max_leverage']:.1f}倍 / ポジ数目安: {risk_cfg['max_positions']}銘柄")
    m1.append(f"- コメント: {risk_cfg['comment']}")
    m1.append("")
    m1.append("◆ 今日のTOPセクター（TOPIX-17）")
    if top3_sectors:
        for i, s in enumerate(top3_sectors, 1):
            m1.append(f"{i}位: {s['name']}（{s['chg']:+.1f}%）")
    else:
        m1.append("プラスのセクターなし（全面マイナス）")
    m1.append("")
    m1.append("◆ 今日の相場3行まとめ")
    m1.extend(build_three_line_summary(market, top_sector_name, core, watch, fib_rows))
    m1.append("")
    m1.extend(core_section(core, tq_info))
    msg1 = "\n".join(m1).rstrip()

    # ② Watch＋フィボナッチ23.6%
    m2 = watch_section(watch, tq_info)
    if show_fib:
        while m2 and m2[-1] == "":
            m2.pop()
        m2.append("")
        m2.extend(fib_section(fib_result, fib_error))
    msg2 = "\n".join(m2).rstrip()

    # ③ 相場の一生チェック（新天地流）
    msg3 = shintenchi.build_message(sh_result, sh_error)

    out: list[str] = []
    for m in (msg1, msg2, msg3):
        out.extend(split_message(m))
    return out


def build_stop_notice(target: str, reason: str) -> str:
    """日報を止めたときに送る一言。"""
    return f"⚠️ stockbotTOM {target} の日報は停止しました\n理由: {reason}"
