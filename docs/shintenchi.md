# 相場の一生チェック（新天地流）

日報の6通目と、本命・注目・短期の候補に付く「⚠ 新天地流」の一行のもと。

## 決まりの正本

文書「新天地流の手法と再現チェック」（https://claude.ai/artifact/HJfN2eZ6dvxvhY2YT3XpUL 、持ち主だけが開ける）。

- 1章: 手法の言語化（X の新天地(ラプラスの悪魔) @KLEn1Af4pHkb02B の投稿、MONEY VOICE の記事、メルマガの号の題名から。出典つき）
- 2章: 指示書（番号 C・L・B・P・S・M の決まりと数値）
- 3章: 設定（どの番号をどこで実装したか）
- 4章: 照合（手法・指示書・設定・テスト・本人の実例の突き合わせ）

決まりを変えるときは、まず文書の2章を直し、次にコードとテストを直す。

## 番号とコード

| 番号 | 中身 | 場所 |
| --- | --- | --- |
| C1〜C4 | 対象・データ・移動平均線（5・25・50）・山と谷 | `main.py` の `run_shintenchi`、`scan.fetch_daily`（2年）・`fetch_weekly`（10年）・`fetch_monthly`（10年）、`daily.daily_frame` |
| L1〜L7 | 局面（相場の一生） | `weekly.analyze_weekly` |
| B1〜B4 | 長年の高値抜け・抜けた高値への押し・長いレンジ・ソーサー | `weekly.long_high_breakout`・`breakout_retest`・`base_breakout`・`saucer_breakout` |
| B5 | 上昇三角形（上抜け・下辺の押し目） | `formations.detect`（日足・週足） |
| B6 | トレンドライン（日足・週足） | `daily.trendlines`・`weekly.trendline_w` |
| B7〜B11 | グランビル・半値押し・買い集め・枯れ草に火・ボリンジャー | `daily.granville`・`half_retrace`・`accumulation`・`dormant_ignition`・`bb_squeeze_breakout`・`obv_bollinger` |
| B12・S11 | 酒田の足（日足・週足・月足） | `daily._candle_tops`・`candle_buys`、`weekly.weekly_candles`・`monthly_candles` |
| B13・S10 | 形（逆三尊・2番底・三角保ち合い・ウェッジ・三尊・ダイヤモンドなど） | `formations.detect`、`weekly.round_top` |
| P1〜P5 | 右側のピンポイント | `daily.bottom_signals` |
| S1〜S13 | 売り抜けの警告 | `daily.danger_signals`（S9 は `_largest_pullback`） |
| S14・点数・出し方 | 局面による除外、点数、6通目の文面 | `scan.evaluate`・`screen`・`build_message`・`warning_line` |
| M1〜M7 | 地合い | `breadth.py` |

## 確かめ方

- `tests/test_spec_rules.py`: 番号ごとのテスト（作った株価で、決まりどおりに出るか・出すぎないか）
- `tools/verify_examples.py`: 本人が挙げた実例（銘柄と日付）で、その日までのデータだけで判定が出るか。PR のお試し実行で動き、結果はログの表に出る
- `.github/workflows/dryrun.yml`: PR を出すと、テスト・本物のデータでのお試し実行（LINE には送らない）・実例の確認をする
- 実行ログの「shintenchi: サインの数」「shintenchi: 警告の数」で、各サインと警告が何銘柄に出たかがわかる

## 入れていないもの

信用残（yfinance にない）、空売り、決算や材料の中身、アノマリー、建玉の分け方、
3・3・3の法則・タイミングデバイス・三角保ち合いの行方を知る指標・最後の抱き線（定義を確かめられず）。
