"""stockbotTOM: 日本株の日報（LINE 配信）。

構成（詳しくは CLAUDE.md）
- config.py    … 設定（config.toml）を読む
- clock.py     … 日本時間・東証の営業日・どの取引日向けの日報か
- data.py      … 銘柄リスト・決算日の読み込み、株価の取得（yfinance）
- indicators.py… 移動平均・RSI・ATR
- market.py    … 地合いスコア・強いセクター
- screen.py    … 足切り・押し目のスコア・Core/Watch
- trend_quality.py … 右肩上がりの足切り（Core/Watch）
- fib.py       … フィボナッチ23.6%の枠（来た・来そう）
- report.py    … LINE の文面（3通）
- notify.py    … LINE への送信
- pipeline.py  … 日報を作る流れ
- run.py       … 入口（いつ送るか・記録・失敗時の停止）
"""
