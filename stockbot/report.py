"""LINE の文面（日報6通）。文面は 2025-11 版＋6通目（新天地流）のまま。"""
from __future__ import annotations

import shintenchi


def build_three_line_summary(
    market: dict,
    top_sector_name: str,
    core: list[dict],
    watch: list[dict],
    short_rows: list[dict],
) -> list[str]:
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
        lines.append("・中期はCore中心、短期はShortTerm候補を必要に応じて確認。")
    elif short_rows:
        lines.append("・本命押し目は形成途中。短期リバウンド候補を中心にチェック。")
    else:
        lines.append("・条件が揃うまで待ち優位。ポジション調整と観察がメイン。")

    return lines


def build_x_templates(
    core: list[dict],
    watch: list[dict],
    short_rows: list[dict],
    market: dict,
) -> str:
    lines: list[str] = []
    lines.append("【X投稿用メモ（stockbotTOM）】")
    lines.append(f"今日の地合い：{market['score']}点 / {market['label']}")
    lines.append("")

    def core_block(r: dict) -> list[str]:
        t = r["ticker"].replace(".T", "")
        name = r["name"]
        edge = r["entry_edge"]
        price = r["price"]
        tp = r["tp"]
        return [
            f"{t} {name}",
            f"Edge {edge} / 現{price}円 / TP{tp}円",
            "気づけるやつだけ見ればいい。",
        ]

    def watch_block(r: dict) -> list[str]:
        t = r["ticker"].replace(".T", "")
        name = r["name"]
        edge = r["entry_edge"]
        price = r["price"]
        return [
            f"{t} {name}",
            f"Edge {edge} / 現{price}円",
            "理解できるやつだけ来い。",
        ]

    def short_block(r: dict) -> list[str]:
        t = r["ticker"].replace(".T", "")
        name = r["name"]
        price = r["price"]
        tp_short = r.get("tp_short", 0)
        return [
            f"{t} {name}",
            f"短期リバ（1〜3日） / 現{price}円 / TP{tp_short}円",
            "判断できるやつだけ残ればいい。",
        ]

    if core:
        lines.append("[Core]")
        for r in core:
            lines.extend(core_block(r))
            lines.append("")

    if watch:
        lines.append("[Watch]")
        for r in watch:
            lines.extend(watch_block(r))
            lines.append("")

    if short_rows:
        lines.append("[ShortTerm]")
        for r in short_rows:
            lines.extend(short_block(r))
            lines.append("")

    if not core and not watch and not short_rows:
        lines.append("今日は条件を満たす銘柄なし。静観メモ。")

    return "\n".join(lines).rstrip()


def build_messages(
    today: str,
    market: dict,
    risk_cfg: dict,
    core: list[dict],
    watch: list[dict],
    short_rows: list[dict],
    top3_sectors: list[dict],
    top_sector_name: str,
    sh_result: dict | None,
    sh_error: str,
    header_note: str = "",
) -> list[str]:
    # ① 今日の結論＋TOP3＋相場3行
    msg1_lines: list[str] = []
    msg1_lines.append(f"📅 {today} stockbotTOM 日報")
    if header_note:
        msg1_lines.append(header_note)
    msg1_lines.append("")
    msg1_lines.append("◆ 今日の結論")
    msg1_lines.append(f"- 地合いスコア: {market['score']}点（{market['label']} / {risk_cfg['regime_label']}）")
    msg1_lines.append(
        f"- レバ目安: 最大 約{risk_cfg['max_leverage']:.1f}倍 / ポジ数目安: {risk_cfg['max_positions']}銘柄"
    )
    msg1_lines.append(f"- コメント: {risk_cfg['comment']}")
    msg1_lines.append("")
    msg1_lines.append("◆ 今日のTOPセクター（TOPIX-17）")
    if top3_sectors:
        for i, s in enumerate(top3_sectors, 1):
            msg1_lines.append(f"{i}位: {s['name']}（{s['chg']:+.1f}%）")
    else:
        msg1_lines.append("プラスのセクターなし（全面マイナス）")
    msg1_lines.append("")
    msg1_lines.append("◆ 今日の相場3行まとめ")
    three_lines = build_three_line_summary(market, top_sector_name, core, watch, short_rows)
    msg1_lines.extend(three_lines)
    msg1 = "\n".join(msg1_lines).rstrip()

    # ② Core
    msg2_lines: list[str] = []
    msg2_lines.append("◆ Core（本命候補）")
    if core:
        for i, r in enumerate(core, 1):
            msg2_lines.append(f"{i}. {r['ticker']} {r['name']} / {r['sector']}")
            msg2_lines.append(
                f"   Edge {r['entry_edge']} / Theme {r['theme_score']} / Fit {r['market_fit']}"
            )
            msg2_lines.append(
                f"   IN目安: {r['entry_price']}円 / 現値: {r['price']}円"
            )
            msg2_lines.append(
                f"   TP目安: {r['tp']}円 / SL目安: {r['sl']}円 / RR: {r['rr']:.2f}"
            )
            if r.get("news_flag"):
                msg2_lines.append(
                    f"   News: {r['news_flag']}（score {r['news_score']}）"
                )
            if r.get("sh_warn"):
                msg2_lines.append(r["sh_warn"])
            msg2_lines.append("")
    else:
        msg2_lines.append("本命条件を満たす銘柄なし。今日は無理に攻めない選択もあり。")
    msg2 = "\n".join(msg2_lines).rstrip()

    # ③ Watch
    msg3_lines: list[str] = []
    msg3_lines.append("◆ Watch（注目候補）")
    if watch:
        for i, r in enumerate(watch, 1):
            msg3_lines.append(f"{i}. {r['ticker']} {r['name']} / {r['sector']}")
            msg3_lines.append(
                f"   Edge {r['entry_edge']} / IN目安: {r['entry_price']}円 / 現値: {r['price']}円"
            )
            if r.get("news_flag"):
                msg3_lines.append(
                    f"   News: {r['news_flag']}（score {r['news_score']}）"
                )
            if r.get("sh_warn"):
                msg3_lines.append(r["sh_warn"])
            msg3_lines.append("")
    else:
        msg3_lines.append("現時点で条件を満たす注目押し目候補は少ない。")
    msg3 = "\n".join(msg3_lines).rstrip()

    # ④ ShortTerm
    msg4_lines: list[str] = []
    msg4_lines.append("◆ ShortTerm（短期1〜3日候補）")
    if short_rows:
        for i, r in enumerate(short_rows, 1):
            msg4_lines.append(f"{i}. {r['ticker']} {r['name']} / {r['sector']}")
            msg4_lines.append(f"   パターン: {r['patterns']}")
            msg4_lines.append(
                f"   短期イメージ: {r['range_low']}〜{r['range_high']}円 / TP: {r['tp_short']}円 / 現値: {r['price']}円"
            )
            if r.get("news_flag"):
                msg4_lines.append(
                    f"   News: {r['news_flag']}（score {r['news_score']}）"
                )
            if r.get("sh_warn"):
                msg4_lines.append(r["sh_warn"])
            msg4_lines.append("")
    else:
        msg4_lines.append("現在、条件を満たす短期パターン候補はなし。")
    msg4 = "\n".join(msg4_lines).rstrip()

    # ⑤ X投稿用メモ
    x_text = build_x_templates(core, watch, short_rows, market)
    msg5_lines = [x_text, "", "Only the edge. Nothing else."]
    msg5 = "\n".join(msg5_lines).rstrip()

    # ⑥ 相場の一生チェック（新天地流）
    msg6 = shintenchi.build_message(sh_result, sh_error)

    return [msg1, msg2, msg3, msg4, msg5, msg6]


def build_stop_notice(target: str, reason: str) -> str:
    """日報を止めたときに送る一言。"""
    return f"⚠️ stockbotTOM {target} の日報は停止しました\n理由: {reason}"
