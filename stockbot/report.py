"""LINE の文面（日報3通。2026-12-22 から）。

1通目: まとめ（遅れて実行などの一言・地合い・TOPセクター・3行まとめ）＋ Core（強い株の浅い休み。買う目安）
2通目: Watch（Core の一歩手前。見張り）＋ フィボナッチ23.6%（売られすぎの反発。止まった＝買う目安、来た・来そう＝見張り）
3通目: 相場の一生チェック（新天地流）

買う目安（IN・TP・SL）を出すのは Core と「止まった」と新天地流だけ。見張りは銘柄と、止まる合図だけを出す（2026-12-23）。
1通が MAX_CHARS を超えたら行の切れ目で分ける。
"""
from __future__ import annotations

import shintenchi

MAX_CHARS = 4800             # LINE の1通は5000文字まで
CORE_TITLE = "◆ Core（強い株の浅い休み・買う目安）"
WATCH_TITLE = "◆ Watch（見張り・まだ下げ止まっていない）"
FIB_TITLE = "◆ フィボナッチ23.6%（売られすぎの反発）"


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
                             fib_rows: list[dict], fib_watch: list[dict] | None = None) -> list[str]:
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

    # 新天地流（長く持つ枠）は3通目にあるので、ここでは Core とフィボナッチのことだけを書く
    if core or fib_rows:
        parts = [f"{name} {len(rows)}銘柄" for name, rows in (("Core", core), ("フィボナッチ", fib_rows)) if rows]
        lines.append(f"・買う目安は {'・'.join(parts)}（長く持つ枠は3通目）。")
    elif watch or fib_watch:
        lines.append("・Coreとフィボナッチに買う目安はなし。見張りの銘柄が止まるのを待つ（長く持つ枠は3通目）。")
    else:
        lines.append("・Coreとフィボナッチは候補なし。条件が揃うまで待ち優位（長く持つ枠は3通目）。")

    return lines


def _pct(x: float, base: float) -> str:
    return f"{(x / base - 1) * 100:+.1f}%" if base else "-"


def _levels_line(r: dict, entry: float, tp_name: str = "TP目安") -> str:
    return (f"   {tp_name}: {r['tp']}円（{_pct(r['tp'], entry)}） / SL目安: {r['sl']}円（{_pct(r['sl'], entry)}） / "
            f"RR: {r['rr']:.1f}")


def _shape_line(r: dict) -> str:
    """1年の上がり方（右肩上がりの足切りで測った値）。測れていなければ RSI だけ。"""
    m = r.get("tq") or {}
    rsi = f"RSI {r['rsi']:.0f}" if r.get("rsi") is not None else ""
    if not m.get("ok"):
        return f"   {rsi}" if rsi else ""
    parts = [f"1年の上がり方: 年{m['annual'] * 100:+.0f}%", f"きれいさ {m['r2']:.2f}"] + ([rsi] if rsi else [])
    return "   " + " / ".join(parts)


def _removed_line(tq_info: dict | None, key: str) -> str:
    n = (tq_info or {}).get(f"removed_{key}", 0)
    return f"※右肩上がりの条件で{n}銘柄を外した" if n else ""


def _close_section(lines: list[str], note: str) -> list[str]:
    if note:
        if lines[-1] != "":
            lines.append("")
        lines.append(note)
    return lines


def core_section(core: list[dict], tq_info: dict | None = None) -> list[str]:
    lines = [CORE_TITLE]
    if core:
        for i, r in enumerate(core, 1):
            lines.append(f"{i}. {r['ticker']} {r['name']} / {r['sector']}")
            lines.append(f"   IN目安: {r['entry_price']}円（前日の終値）")
            lines.append(_levels_line(r, r["entry_price"]))
            for x in (_shape_line(r), r.get("tq_line"), r.get("sh_warn")):
                if x:
                    lines.append(x)
            lines.append("")
    else:
        lines.append("今日は買う目安に届いた銘柄なし。")
    return _close_section(lines, _removed_line(tq_info, "core"))


def watch_section(watch: list[dict], tq_info: dict | None = None) -> list[str]:
    lines = [WATCH_TITLE]
    if watch:
        for i, r in enumerate(watch, 1):
            lines.append(f"{i}. {r['ticker']} {r['name']} / {r['sector']}")
            lines.append(f"   現値: {r['price']}円 / 25日線: {r['ma25']}円")
            lines.append(f"   止まる合図: {r['price']}円より高く終わる陽線")
            for x in (_shape_line(r), r.get("tq_line"), r.get("sh_warn")):
                if x:
                    lines.append(x)
            lines.append("")
    else:
        lines.append("今日は見張る銘柄なし。")
    return _close_section(lines, _removed_line(tq_info, "watch"))


def fib_section(fib_result: dict | None, fib_error: str = "") -> list[str]:
    lines = [FIB_TITLE]
    if fib_result is None:
        lines.append("今日はエラーで作れませんでした（ほかの欄には影響なし）。")
        if fib_error:
            lines.append(f"理由: {fib_error[:120]}")
        return lines
    rows, watching = fib_result.get("candidates", []), fib_result.get("watch", [])
    if not rows and not watching:
        lines.append("今日は売られすぎまで下げた銘柄なし。")
        return lines
    lines.append("◇ 止まった（買う目安）")
    for i, r in enumerate(rows, 1):
        lines.append(f"{i}. {r['ticker']} {r['name']} / {r['sector']}")
        lines.append(f"   IN目安: {r['entry']}円（前日の終値・位置 {r['pos'] * 100:.0f}%）")
        lines.append(_levels_line(r, r["entry"], "TP目安(50%)"))
        lines.append(f"   上げの波: {round(r['low'])}円 → {round(r['high'])}円（+{r['swing'] * 100:.0f}%） / "
                     f"下げの途中のRSI {r['rsi_low']:.0f}")
        lines.append("")
    if not rows:
        lines.append("なし")
    more = fib_result.get("n", 0) - len(rows)
    if more > 0:
        lines.append(f"（ほか {more} 銘柄が条件を満たした）")
    if watching:
        if lines[-1] != "":
            lines.append("")
        lines.append("◇ 見張り（まだ止まっていない）")
        for r in watching:
            lines.append(f"・{r['ticker']} {r['name']}【{r['kind']}】現値 {r['price']}円 / "
                         f"23.6%の線 {r['line236']}円 / RSI {r['rsi']:.0f}")
        more = fib_result.get("n_watch", 0) - len(watching)
        if more > 0:
            lines.append(f"（ほか {more} 銘柄）")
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
    fib_watch = (fib_result or {}).get("watch", []) if show_fib else []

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
    m1.extend(build_three_line_summary(market, top_sector_name, core, watch, fib_rows, fib_watch))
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
