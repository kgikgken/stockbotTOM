# 朝の戦略（AI）— 仕様と実装タスク

AI（Claude）が毎朝、相場のテーマと個別の材料を調べ、その日の候補銘柄と売買の目安を出して LINE に送る。
2026-12-11 に設計責任者の指示で、stockbotTOM に別のワークフローとして追加する（D-S1）。

## 0. 位置づけと、触れないもの

- パターン検出（`data-daily`、平日 18:13 JST）とは別の機能。ワークフローは `strategy.yml`、記録は `data/strategy/` だけに書く
- 次のものには触れない（CLAUDE.md「絶対に守ること」）
  - パターン側の記録：`data/daily/` の `delivered_*.csv`・`pattern_summary_*.json`・`pattern_outcome_*.csv` など
  - `data.yml` の Notify ステップと、パターンの配信の中身
  - LINE 経路：`src/worker.js`、`wrangler.toml`、Secrets 名。LINE へは既存の `notify/line_send.py` の `push_text` を**変更せずに**呼ぶ
- 保存データ（`data/store/`）は読むだけ。書き込まない

### 0.1 正の情報源（この順で優先）

1. `prompts/stage1_market.md`・`stage2_materials.md`・`stage3_strategy.md`（①②③）、`prompts/judge.md`（審査役）
2. `prompts/*.schema.json`（出力の形式）
3. `docs/prompt_eval_rules.md`（審査・試験・成績の測り方）
4. この文書（配管）

**プロンプトの文面はコードで書き換えない。** `{{…}}` の差し込みを埋めるだけにする。プロンプトを直すのは設計責任者で、直したら `docs/prompt_eval_rules.md` の手順で審査する。

## 1. 毎朝の流れ（平日 06:37 JST）

1. 休日なら何もせず終わる（`data/reference/tse_holidays.csv` に JST の今日がある日）
2. 差し込みを作る（§3）
3. ①と②を同時に動かす（§2）。形式を検査する（§4）
4. 銘柄データを作る（②の銘柄と保有銘柄。§5）
5. ③を動かす。形式を検査し、計算を検算する（§6）
6. 審査役を動かす（モードB。§7）
7. 保存してコミットし、LINE に送る（§8）

①か②が失敗しても③は動かす（③のプロンプトに「入力が足りないとき」の決まりがある）。どこかで止まったら、止まった段を LINE に知らせる。

## 2. Claude の動かし方

- Claude Code の CLI を非対話（`claude -p`）で動かす。認証は Secrets の `CLAUDE_CODE_OAUTH_TOKEN`（Pro の利用枠を使う。API の課金ではない）
- **使わせる道具は WebSearch と WebFetch だけ。** Bash・Read・Edit・Write などは使わせない。Web のページに埋め込まれた指示で、環境変数のトークンを持ち出されないようにするため（D-S3）
- プロンプトは標準入力で渡す。出力は JSON 形式で受け取り、最後の回答の文と、回数・時間・使用量をメタ情報として残す
- 段ごとの時間の上限は 40 分。超えたら、その段は失敗として扱う。全体の締切（既定 135 分）も持ち、残りが 2 分を切ったら次の段は動かさない
- モデルは環境変数で段ごとに選べるようにする（`STRATEGY_MODEL_S1`・`_S2`・`_S3`・`_JUDGE`。空なら CLI の既定）
- 答えが JSON として読めないか形式に合わないときは、同じセッションを続けて（resume）「指定の形式のJSONだけで出し直してください。調べ直さないでください」と 1 回だけ頼む。最初の呼び出しと出し直しは同じ作業フォルダで動かす
- 途中で例外が起きても、それまでの結果と `meta.json`（止まった場所 `crash`）は残す
- 実際の呼び出し（`strategy/runner.py`）：`claude -p --output-format json --tools "WebSearch,WebFetch" --allowedTools "WebSearch,WebFetch" --disallowedTools "mcp__*" --permission-mode dontAsk --strict-mcp-config --max-turns 150`。空の一時フォルダで動かし（リポジトリの CLAUDE.md や設定を読ませない）、環境変数は PATH・HOME・認証など必要なものだけ渡す
- `--bare` は使わない（bare では `CLAUDE_CODE_OAUTH_TOKEN` が使われない）。`--json-schema` は `STRATEGY_USE_JSON_SCHEMA=1` のときだけ付ける（既定は付けない）

## 3. 差し込みの作り方

| 差し込み | 中身 |
|---|---|
| `{{NOW}}` | 実行した時刻。`YYYY-MM-DD HH:MM`（JST） |
| `{{TARGET_DATE}}` | 対象の営業日 `YYYY-MM-DD`。JST で 15:00 より前なら今日、以降なら次の営業日（休日と土日は飛ばす。送信台と同じ決め方） |
| `{{SECTOR_DATA}}` | §5.2 の業種別データ。作れなければ `（なし）` |
| `{{RECENT_THEMES}}` | `data/strategy/` にある、対象日より前の直近 5 日分の①から、1 日 1 行：`- YYYY-MM-DD：見出し「a／b／c」 テーマ：名前（状態・業種／業種）：summary`。なければ `（なし）` |
| `{{DISCLOSURE_LIST}}` | `（なし。手順1のとおり、自分で一覧を確認する）`（Q-S3 が決まるまで） |
| `{{HOLDINGS_CODES}}` | `data/strategy/holdings.csv` のコードを読点でつないだもの。なければ `なし` |
| `{{STAGE1_JSON}}`・`{{STAGE2_JSON}}` | 形式の検査を通った①②の JSON。通らなかったら `（出力なし：理由）` |
| `{{STOCK_DATA}}` | §5.1 の銘柄データ（JSON） |
| `{{HOLDINGS}}` | `holdings.csv` の各行を 1 行ずつの文にしたもの。なければ `なし` |
| `{{BUDGET_PER_STOCK}}` | 環境変数 `STRATEGY_BUDGET`（円）。空なら `100万円` |

## 4. 形式の検査

- `prompts/*.schema.json`（JSON Schema 2020-12）で検査する。`jsonschema` を requirements に足す
- 形式のほかに次を確かめる
  - ①②③の `date` が対象の営業日と同じ
  - ③の picks のコードが②の materials にある。`material_ids` が②に、`theme_id` が①にある
  - ②の銘柄コードが `listed_latest.csv` にない（上場していない）ものは警告にする
- 結果は `meta.json` に残す。出力そのものは直さない

## 5. 銘柄データ

### 5.1 銘柄ごと（③に渡す）

②の materials の銘柄と保有銘柄について作る。数字はすべて前営業日の引けまでのもの。

| 項目 | 作り方 |
|---|---|
| name・sector33 | `listed_latest.csv` |
| close・as_of | 前営業日の終値と、その日付 |
| ma5・ma25・ma75 | 終値の単純平均 |
| rsi14 | 直近 14 営業日の値上がり幅の合計 ÷（値上がり幅の合計＋値下がり幅の合計）× 100 |
| atr14 | 直近 14 営業日の真の値幅（高値と安値の差、高値と前日終値の差、前日終値と安値の差の、いちばん大きいもの）の平均 |
| high20・low20 | 直近 20 営業日の高値・安値 |
| ytd_high | 年初来高値 |
| all_time_high | 上場来高値（yfinance の全期間を as_of までで切ったもの。取れなければ null） |
| rs20 | その銘柄の 20 営業日の騰落率 − TOPIX の同じ期間の騰落率（%pt）。起点と終点の日付を銘柄と指数でそろえる。指数は保存データの `__IDX__`（`data-daily` が `INDEX_CANDIDATES` の順で取ったもの） |
| turnover_prev・turnover_avg20 | 前営業日の売買代金と、20 営業日の平均（円） |
| next_earnings_date | `earnings_schedule.csv`。なければ null（③が自分で確かめる） |
| tick_size | 東証の「その他の銘柄」の呼値の表を全銘柄に使う。TOPIX500 の銘柄は本来もっと細かいが、粗い刻みの値段もそのまま有効な値段になる（`listed_latest.csv` に規模区分が入っていないため）。Q-S2 も見る |

- 保存データ（`data/store`）にない銘柄は、yfinance でその銘柄だけ取る（遅延 import）
- 利益予想・株式数・予想 PER・信用倍率・前年の決算発表日は作らない（③が出典で確かめる）
- 式は③の「言葉の決まり」と同じにする。**再計算一致テスト**（CLAUDE.md）を当てる

### 5.2 業種別データ（①に渡す）

ユニバース（`data/universe/latest.csv` の passes）の銘柄から、東証 33 業種ごとに次を作り、1 業種 1 行で渡す。

- 前営業日の騰落率：構成銘柄の騰落率の単純平均（%）
- 5 日の相対強度：構成銘柄の 5 営業日の騰落率の単純平均 − TOPIX の 5 営業日の騰落率（%pt）

## 6. 計算の検算（③）

③の picks ごとに、③のプロンプトの「売買の目安の決め方」をコードでなぞり、③の値と比べる。

- 使う値：§5.1 の銘柄データと、③が出した基本の目標株価（`target_12m.base`）と `is_fresh`
- 比べるもの：損切りライン、仮の上限（新着）、目標①、買う上限（新着）、目標②、リスクリワード、上値余地、保有の目安、エントリー帯、8% の決まり、目標①の上限（前日終値＋ATR×4）
- 切り下げは、それぞれの価格の水準の呼値で行う（終値が 2,990 円でも、3,000 円を超える目標は 5 円刻み）
- ずれの許し幅：価格は呼値 1 つ分（③の値とコードの値の、刻みの大きい方）、リスクリワードは 0.05、上値余地は 0.5%pt。1.5 との比較は丸める前の値で行う
- 数字が足りずに検算できない銘柄は「未検算」として LINE に示す
- 結果は `check.json` に残し、ずれた銘柄は LINE で「計算違い」と示す。**③の出力は書き換えない**

## 7. 審査役（モードB）

- `prompts/judge.md` に、`【プロンプト③】`（③の文面）・`【出力①】`・`【出力②】`・`【出力③】` を付けて渡す
- 最後に次の 1 文を足す：「最後に、次の形のJSONを1つだけ付けてください。{"verdict": "合格|条件付き合格|不合格", "total": 0〜20, "scores": [10個の0〜2], "cutoff": true|false, "facts_checked": 件数, "facts_wrong": 件数, "facts_unverified": 件数}」
- 文面の全体を `judge.md`、JSON を `judge.json` に保存する（JSON が決まりに合わないときは `judge_invalid.json` にし、LINE と eval_log には使わない）。`data/strategy/eval_log.csv` への 1 行の追記は publish で行う（日付、①②③と審査役の版、判定、合計、足切り、各項目の点、計算違いの件数）
- 版は各プロンプトの 1 行目から読む（AI には書かせない）
- 試験のあいだは毎日動かす。そのあとは `STRATEGY_JUDGE`（`daily`／`off`）で決める（Q-S5）

## 8. 保存・コミット・LINE

### 8.1 保存先

```
data/strategy/
  holdings.csv                 保有銘柄（設計責任者が手で更新する。§9）
  eval_log.csv                 審査の記録（1 日 1 行）
  YYYY-MM-DD/                  対象の営業日
    stage1.json  stage2.json  stage3.json
    stock_data.json  sector_data.txt
    check.json  judge.md  judge.json
    meta.json                  版・モデル・時刻・時間・回数・使用量・検査の結果・出し直しの有無
```

DRYRUN の書き込み先は `data-dryrun/strategy/`（CLAUDE.md「よくある落とし穴」）。

### 8.2 LINE の文面（試験中）

テキスト 1 通（4,900 字まで。超えたら末尾を切る）。中身はコードが JSON から組み立てる。

```
【朝の戦略・試験中】YYYY-MM-DD（曜）
見出し：…／…／…
優先
1. コード 銘柄名　注文の仕方
   損切り ◯円／目標① ◯円／上値余地 +◯%
材料枠・リバウンドも同じ形
保有：コード 継続｜利確検討｜撤退検討
審査：判定 ◯／20（足切りあり／なし）　計算違い ◯件
※試験中です。売買の判断には使わないでください
```

- 候補が 0 件の日も送る（動いているか分かるように）
- 失敗した日は、どの段で止まったかを送る

## 9. 保有銘柄

`data/strategy/holdings.csv`（UTF-8、見出しあり）

```
code,name,buy_date,buy_price,shares,reason,exit_if,t1,stop,horizon_end
```

- 当面は設計責任者が GitHub で直接書き換える。朝の戦略で選んだ銘柄なら、その日の③の目標①・損切りライン・保有の目安の最終日を写す
- LINE の返信で登録する仕組みは、試験に合格してから決める（Q-S1）

## 10. ワークフロー（`.github/workflows/strategy.yml`）

- 予約：`cron: "37 21 * * 0-4"`（平日 06:37 JST）。手動実行（`workflow_dispatch`：dryrun、judge）も付ける
- `concurrency: strategy`
- publish は、research が今回書いた `meta.json`（開始時刻が一致するもの）だけを使う。同じ日の古い結果を送らないため
- artifact に入れるのは `data/strategy/<対象日>/` だけ。`holdings.csv` と `eval_log.csv` は入れない（publish がリポジトリの新しい版を上書きしないように）
- **調べる仕事（research）**：`permissions: contents: read`。checkout は `persist-credentials: false`。渡す Secrets は `CLAUDE_CODE_OAUTH_TOKEN` だけ。保存データは `actions/cache/restore` で読むだけ（キーは `data.yml` と同じ `store-v2-`）。Node と Claude Code の CLI を入れ、`python -m stockbot.cli strategy-run` を動かす。`data/strategy/<対象日>/` を artifact にする
- **送る仕事（publish）**：research のあと、失敗しても動かす（`if: always()`）。`permissions: contents: write`。artifact を受け取り、`python -m stockbot.cli strategy-publish` で `eval_log.csv` への追記、コミット、LINE 送信をする。渡す Secrets は `WORKER_URL`・`WORKER_AUTH_TOKEN` だけ。**ここでは Claude を動かさない**
- 時間の上限：research 150 分、publish 15 分
- コミットは `data.yml` と同じく `git pull --rebase` してから push し、失敗は赤にする

## 11. 試験と、その先

- 試験：5 営業日。合格基準は `docs/prompt_eval_rules.md`。LINE には「試験中」と書いて送る（D-S2）
- 合格したら：AI トムの画像カード（`render/` の作りを流用）、保有銘柄の LINE 返信登録（Q-S1）
- 利用枠：`meta.json` の使用量を見て、モデルと審査の頻度を決める（Q-S5）

## 12. 実装タスク（Claude Code 用）

CLAUDE.md の規約（テストを先に書く、型ヒント、docstring にこの文書の節番号、ネットワークなしのテスト、DRYRUN）に従う。

ファイル配置：

```
src/stockbot/strategy/
  inputs.py     差し込み（§3）
  runner.py     Claude の実行（§2）
  validate.py   形式の検査（§4）
  stockdata.py  銘柄データ・業種別データ（§5）
  check.py      計算の検算（§6）
  judge.py      審査役と eval_log（§7）
  message.py    LINE の文面（§8.2）
  flow.py       毎朝の流れと publish（§1・§8・§10）
tests/test_strategy_*.py
tests/fixtures/strategy/   DRYRUN とテストで使う①②③と審査役の出力
```
**この文書に書いていない判断が要るときは、実装せず §13 に質問を書いて止まる。**

| ID | 内容 | 受け入れ条件 |
|---|---|---|
| T-S1 | 差し込み（§3）：休日判定、対象の営業日、直近のテーマ、保有銘柄、予算 | テスト：15:00 の前後、金曜の夕方、連休、残る `{{` が 0 個 |
| T-S2 | Claude の実行（§2）：時間の上限、出し直し、JSON の取り出し、メタ情報 | 偽の CLI でテスト：前後に文がある JSON、壊れた JSON → 出し直し 1 回、時間切れ |
| T-S3 | 形式の検査（§4） | 各プロンプトの出力例（差し込みを埋めたもの）が通る。項目の抜け・選択肢外・日付違いが落ちる |
| T-S4 | 銘柄データと業種別データ（§5） | 手で計算した小さな表と一致（MA・RSI・ATR・高値安値・相対強度）。再計算一致テスト |
| T-S5 | 計算の検算（§6） | ③の出力例（2,530 円の例）でずれ 0。数字を 1 つずつ崩すと、その項目だけ「計算違い」になる |
| T-S6 | 審査役（§7）と eval_log | 末尾の JSON の取り出し、版の読み取り、1 日 1 行の追記 |
| T-S7 | LINE の文面と送信（§8.2） | 4,900 字で切れる。候補 0 件の日、失敗の日の文面。`push_text` は変更しない |
| T-S8 | `cli` の `strategy-run`・`strategy-publish` と DRYRUN | `STRATEGY_DRYRUN=1` で Claude を呼ばず `tests/fixtures/strategy/` の出力を使い、最後まで通る（送信なし） |
| T-S9 | `strategy.yml`（§10） | research に書き込みの権限と LINE の Secrets がない。publish に `CLAUDE_CODE_OAUTH_TOKEN` がない |

環境変数（ワークフローでは Secrets と Variables から渡す）：

| 名前 | 中身 |
|---|---|
| `CLAUDE_CODE_OAUTH_TOKEN` | Secrets。research だけに渡す |
| `WORKER_URL`・`WORKER_AUTH_TOKEN` | Secrets。publish だけに渡す（既存と同じ） |
| `STRATEGY_MODEL_S1`・`_S2`・`_S3`・`_JUDGE` | Variables。空なら CLI の既定のモデル |
| `STRATEGY_BUDGET` | Variables。1 銘柄あたりの予算（円）。空なら 100 万円 |
| `STRATEGY_DRYRUN`・`STRATEGY_JUDGE`・`STRATEGY_FORCE` | 手動実行の入力から |
| `STRATEGY_TIMEOUT_MIN`・`STRATEGY_TOTAL_MIN`・`STRATEGY_MAX_TURNS` | 段ごとの時間（既定 40 分）、全体の締切（既定 135 分）、段ごとの回数（既定 150）の上限 |
| `STRATEGY_NOW`・`STRATEGY_TARGET_DATE` | テストと手動のやり直し用。時刻と対象の営業日を決め打ちする |

実装：2026-12-12。テスト 89 件（`tests/test_strategy_*.py`）。独立したレビューの指摘（同じ作業フォルダでの出し直し、未検算の表示、全体の締切、例外時の記録、価格ごとの呼値、審査の JSON の検査、送信失敗の扱い、上場来高値と相対強度の日付）を反映済み。

共通の受け入れ条件：既存のテストも全件通る。`data/daily/`・`src/stockbot/notify/`・`src/worker.js`・`wrangler.toml`・`data.yml` に差分がない。

## 13. 質問ログ

- **Q-S1（未決）** 保有銘柄を LINE の返信で登録する受け口。今の Worker は「LINE 経路を変えない」決まりで変えられないので、別の受け口（別の Worker、Google Apps Script など）を作るかを決める
- **Q-S2（未決）** 呼値は 2027-03-01 から、銘柄ごとの流動性で決まる制度に変わる予定（審査役が JPX のページで確かめた。こちらでも要確認）。それまでに切り替え方を決める。今は「その他の銘柄」の表で代用している（§5.1）
- **Q-S3（未決）** 適時開示の一覧をコードで取って②に渡すか。TDnet の利用条件の確認が要る
- **Q-S4（未決）** 売買の目安の計算を AI からコードに移すか。試験中の「計算違い」の件数を見て決める
- **Q-S5（未決）** 段ごとのモデルと、審査を毎日続けるか。1 回の実行で使う量（`meta.json`）を見て決める

## 14. 決定ログ

- **D-S1（2026-12-11）** 朝の戦略を stockbotTOM の別ワークフローとして追加し、既存の LINE 経路（`push_text`）で送る
- **D-S2（2026-12-11）** 試験のあいだも LINE に送る。文面に「試験中」と書く
- **D-S3（2026-12-11）** Claude には WebSearch と WebFetch だけを使わせる。Claude を動かす仕事には書き込みの権限と LINE の Secrets を渡さない
- **D-S4（2026-12-11）** プロンプト v1.0（①②③・審査役）で試験を始める。株価と指標は最初からコードが渡す（利益予想・PER などは③が出典で確かめる）
