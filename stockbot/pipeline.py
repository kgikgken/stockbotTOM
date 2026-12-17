"""日報を作る流れ: 地合い → スクリーニング → セクター → 新天地流 → 文面。"""
from __future__ import annotations

import traceback
from dataclasses import dataclass, field

import shintenchi

from .clock import jst_now
from .data import load_credit, load_earnings, load_universe, trim_to
from .market import calc_market_summary, decide_risk_regime_action, fetch_topix17_moves
from .report import build_messages
from .screen import Refs, screen_all


@dataclass
class Report:
    today: str
    market: dict
    risk_cfg: dict
    core: list
    watch: list
    short: list
    top3_sectors: list
    top_sector_name: str
    sh_result: dict | None
    sh_error: str
    extras: dict = field(default_factory=dict)
    messages: list = field(default_factory=list)


def load_refs() -> Refs:
    return Refs(universe=load_universe(), earnings=load_earnings(), credit=load_credit())


# ==========================================
# 相場の一生チェック（新天地流）
# ==========================================

def _jp(ticker: str) -> bool:
    return ticker.endswith(".T") or ticker == "^N225"


def run_shintenchi(extras: dict, cutoff=None) -> tuple[dict | None, str]:
    """新天地流の判定。失敗しても日報の他の部分は止めない。

    cutoff を渡すと、日本株・日経平均の日足はその日までに切る（取引時間中に動いたときの未確定の足を使わない）。
    """
    try:
        liquid = extras.get("liquid", {})
        tickers = list(liquid.keys())
        # 日報の銘柄ループは4か月分だけなので、52週高値や75日線に使う1年分の日足は別にまとめて取る
        daily_1y = shintenchi.fetch_daily(tickers)
        if cutoff is not None:
            daily_1y = {t: trim_to(df, cutoff) for t, df in daily_1y.items()}
        daily = {t: (name, sector, daily_1y.get(t, df)) for t, (name, sector, df) in liquid.items()}
        fetch_index = shintenchi.fetch_index
        if cutoff is not None:
            def fetch_index(t, _f=shintenchi.fetch_index):
                df = _f(t)
                return trim_to(df, cutoff) if _jp(t) else df
        breadth = {}
        try:
            collector = extras["breadth"]
            for t, df in daily_1y.items():
                collector.add_long(t, df)
            breadth = shintenchi.compute_breadth(collector, fetch_index)
        except Exception:
            traceback.print_exc()
        weekly = shintenchi.fetch_weekly(tickers)
        result = shintenchi.screen(daily, weekly, breadth)
        print(
            f"shintenchi: 判定 {len(result['info'])} 銘柄 / 買い候補 {result['n_candidates']} / "
            f"底打ち {len(result['bottoms'])} / 局面 {result['stages']} / エラー {result['errors']}"
        )
        # しきい値の見直し用: 各サイン・警告が何銘柄に出たか（候補に残ったかどうかは問わない）
        print(f"shintenchi: サインの数 {result.get('signal_counts', {})}")
        print(f"shintenchi: 警告の数 {result.get('danger_counts', {})}")
        if breadth.get("ok"):
            print(
                "shintenchi: 地合い 騰落レシオ {ad_ratio25:.0f} 新高値 {new_highs} 新安値 {new_lows} "
                "（{hl_issues}銘柄中） マクレラン {mcclellan:.0f} ヒンデンブルグ {hindenburg} "
                "騰落の銘柄数 {issues}".format(**breadth)
            )
        return result, ""
    except Exception as e:
        traceback.print_exc()
        return None, repr(e)


def build_report(refs: Refs | None = None, today: str | None = None, header_note: str = "",
                 cutoff=None) -> Report:
    """日報を作る。today は日報の日付（向けた取引日）、cutoff は使う日足の最後の日。"""
    if refs is None:
        refs = load_refs()
    if today is None:
        today = jst_now().strftime("%Y-%m-%d")

    market = calc_market_summary()
    risk_cfg = decide_risk_regime_action(market)
    core, watch, short_rows, extras = screen_all(market, refs, cutoff)
    top3_sectors, top_sector_name = fetch_topix17_moves(cutoff)

    # 新天地流: 本命・注目・短期の候補に、右側の局面や売り抜けの形があれば一行添える
    sh_result, sh_error = run_shintenchi(extras, cutoff)
    sh_info = sh_result["info"] if sh_result else {}
    for r in core + watch + short_rows:
        r["sh_warn"] = shintenchi.warning_line(sh_info.get(r["ticker"]))

    messages = build_messages(
        today, market, risk_cfg, core, watch, short_rows, top3_sectors, top_sector_name,
        sh_result, sh_error, header_note=header_note,
    )
    return Report(
        today=today, market=market, risk_cfg=risk_cfg, core=core, watch=watch, short=short_rows,
        top3_sectors=top3_sectors, top_sector_name=top_sector_name, sh_result=sh_result,
        sh_error=sh_error, extras=extras, messages=messages,
    )
