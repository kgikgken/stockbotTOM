"""相場の一生チェック（新天地流）

X の「新天地(ラプラスの悪魔）」(@KLEn1Af4pHkb02B) が、有料メルマガの号の題名（2021〜2026年）、
ブログ、MONEY VOICE、X の投稿で繰り返し書いているチャートの見方を、日足と週足（yfinance）で
判定できる形にしたもの。有料メルマガの本文は使っていない。公開されている投稿と、各手法の一般的な
定義（グランビルの法則・OBV・ボリンジャーバンド・酒田五法・ヒンデンブルグオーメンなど）だけで作った。
本人は数値の基準を公開していないので、しきい値はこちらで決めた（各モジュールの先頭の定数）。
調べた内容と、組み込んだもの・組み込めなかったものは docs/shintenchi.md にまとめた。

柱
1. 相場の一生（買い集め→上昇→売り抜け→下落）のどこにいるかを週足で見る。勝負は左側。
2. 長い足を見る。何年も抜けなかった高値・レンジを抜けるのは大相場の入口。抜けた高値は次の支え。
   ラウンドボトム＋プラットフォーム、上昇三角形。
3. トレンドライン・チャネル・移動平均線（25日・50日・75日、グランビル）。半値押し。
4. 出来高: 上がる日に増え下がる日に減るのは買い集め。枯れ草に火。出来高のピークは天井になりやすい。
5. 酒田の足は長い足ほど強い（包み足・はらみ足・宵の明星・かぶせ・毛抜き・三兵・たすき・出会い線）。
6. 売り抜けの形: 高値圏で好材料なのに陰線、激しい上下動、戻りが高値を抜けない、三尊・2番天井、
   一文新値、ウェッジ、ブロードニング、放物線、急騰中の窓開け寄り。
7. 地合い: ヒンデンブルグ・オーメン、騰落レシオ、新高値と新安値、225の25日線乖離率、VIX、売買代金。

main.py からは BreadthCollector・compute_breadth・fetch_index・fetch_daily・fetch_weekly・fetch_monthly・
screen・build_message・warning_line を使う。ネットワークを使うのは fetch_daily・fetch_weekly・fetch_monthly・
fetch_index だけ。決まりの正本は文書「新天地流の手法と再現チェック」の指示書（番号 C・L・B・P・S・M）。
"""
from . import breadth, candles, common, daily, formations, scan, weekly
from .breadth import BreadthCollector, fetch_index
from .breadth import compute as compute_breadth
from .common import swing_points
from .daily import (
    MIN_DAYS, SWING_K, accumulation, bb_squeeze_breakout, bottom_signals, danger_signals,
    daily_frame, dormant_ignition, granville, half_retrace, obv_bollinger, trendlines,
)
from .scan import MIN_SCORE, build_message, evaluate, fetch_daily, fetch_monthly, fetch_weekly, screen, warning_line
from .weekly import (
    MIN_MONTHS, MIN_WEEKS, analyze_weekly, base_breakout, breakout_retest, long_high_breakout,
    monthly_candles, round_top, saucer_breakout, to_monthly_closed, trendline_w, weekly_candles,
)

_daily_frame = daily_frame   # 旧名

__all__ = [
    "BreadthCollector", "compute_breadth", "fetch_index", "fetch_daily", "fetch_monthly", "fetch_weekly", "screen", "evaluate",
    "build_message", "warning_line", "analyze_weekly", "long_high_breakout", "breakout_retest",
    "base_breakout", "saucer_breakout", "weekly_candles", "monthly_candles", "round_top", "trendline_w", "to_monthly_closed", "daily_frame", "granville", "trendlines",
    "obv_bollinger", "bb_squeeze_breakout", "accumulation", "dormant_ignition", "half_retrace", "bottom_signals",
    "danger_signals", "swing_points", "MIN_DAYS", "SWING_K", "MIN_SCORE", "MIN_WEEKS", "MIN_MONTHS",
    "breadth", "candles", "common", "daily", "formations", "scan", "weekly",
]
