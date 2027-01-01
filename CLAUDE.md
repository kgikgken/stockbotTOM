# stockbotTOM 運用メモ（このリポジトリで作業する Claude 向け）

会話をまたいで記憶は残らないので、作業の前にこれを読む。状況は `data/runs/`（毎回の記録）と
`data/outcomes.csv`（答え合わせ）、Actions のログで確かめる。

## これは何か

- 日本株の日報を毎朝 LINE に3通送るボット（ユーザー: kgikgken）。**1つの枠に考え方は1つ**（2026-12-23 に組み直した）。
  - 1通目: まとめ（地合い・TOPセクター・3行まとめ）＋ **Core = 1年きれいに上がってきた強い株の浅い休み**（25日線まで休んで
    下げ止まった。買う目安を出す）
  - 2通目: **Watch = Core の一歩手前**（まだ下げ止まっていない。見張り）＋ **フィボナッチ23.6% = 大きく上げた株の売られすぎ**
    （止まった＝買う目安、来た・来そう＝見張り。`stockbot/fib.py`）
  - 3通目: **新天地流 = 長い底や、長く抜けなかった高値を抜けた直後を、長く持つ**（`docs/shintenchi.md`）
- 買う目安（IN・TP・SL）を出すのは Core・止まった・新天地流だけで、答え合わせもこの3つだけ。
- Core/Watch は「右肩上がりの足切り」（`stockbot/trend_quality.py`）で、1年ずっときれいな右肩上がりの銘柄だけにする。
  新天地流とフィボナッチには入れない（考え方が違うため）。
- 枠の決めごとと数字は `docs/rebuild_plan_2026-12-23.md` と `config.toml`。**枠の中に、別の考え方の条件や点数を足さない。**
- 2026-12-12 に、リポジトリを 2025-11-26 版（main.py 1本）へ全部戻した。それより前のチャートパターン版・
  口座シミュレーション・朝の戦略（AI）は外した（履歴とブランチ `archive/before-revert-2026-12-12` に残る）。
- 2026-12-17 に、Claude が運用を続ける前提で作り替えた（下の「変更の記録」）。

## 決まりごと（ユーザーとの約束）

- **作るのは 2026-12-17 にユーザーが決めた1つの会話だけ**（「他のことは気にせずこの会話だけでストックbotトム作り上げる」）。
  別の会話から出てきた変更や PR は入れない。
- **LINE に送る操作はユーザーの了承を得てから**（本番の手動実行・Worker の設定変更など）。確かめるだけなら
  お試し実行（dryrun。送らない）を使う。
- **判定の中身（条件・しきい値）を変えるときは、根拠を見せて了承を得てから。** 根拠は答え合わせ
  （`python -m stockbot.outcomes`）や検証。過去の検証では、チャートの形だけのスクリーニングは指数
  （TOPIX）に勝てなかった（2026-10 と 2026-12-11 の口座検証）。
- 変更は PR で出す。PR を出すと `stockbot-dryrun` が自動で動く（テスト＋本番と同じ流れで送らない）。
  ログの文面と件数を確かめてからマージする。
- トークン・パスワードをチャットで尋ねない。秘密はユーザーが GitHub の Secrets・Cloudflare の Secret に入れる。
- 投資の助言はしない（特定の銘柄の売買を勧めない）。
- ユーザーへの返事は日本語・短く。次にやってもらう作業は、説明を省いて手順だけ書く。

## 毎朝の流れ

1. 8:27 JST、Cloudflare の Worker「stockbot-cron」が `main.yml` を workflow_dispatch で起動する
   （inputs: `source=worker`、`token_expires`）。コードは `cloudflare/stockbot-cron.js`（テストは
   `node --test cloudflare/stockbot-cron.test.mjs`）。動いているのはユーザーの Cloudflare にある写しで、ここを直しても
   反映されない（下の「Worker を置き直す・確かめる」）。
2. GitHub の定期実行（`27 23 * * 0-4`）は予備。何時間も遅れる。遅れの中央値は 2026-04 が約0.5時間、10月が3時間、
   12月は11時間（最大23時間）と延び続けている（`gh api '...actions/runs?event=schedule'` の220回から計算）。
3. `stockbot/run.py`: 送るかどうか決める → 参照データの更新 → 日報を作る → 株価が取れていなければ止める →
   送る → 記録 → 答え合わせ。
4. 記録（`data/`）をコミットする（`run: ...` のコミット）。

### 送らない・止めるとき（`run.skip_reason` と `run.main`）

- その取引日向けの日報を送信済み（`data/runs/<日付>.json` の status が sent）。
- Worker からの起動で、今日が東証の休業日（`data/reference/tse_holidays.csv`、土日）。
- GitHub の定期実行からの起動で、Worker の起動が3日以内にあるとき。ただし、8:27 を過ぎても今日の分がまだ送られて
  いなければ（Worker の起動が失敗した日）、引けの前（16:00 まで）に来た予備が送る。
  Worker の起動が3日以上ないとき（Worker が止まったとき）は、いつ来ても送る。
- 株価を取れた銘柄が8割未満（Yahoo の不調）→ 日報は送らず「停止しました」の一言だけ（同じ日に1回だけ）。
  日報を作る途中のエラーも同じ。どちらも Actions は失敗（赤）になる。
- 日報の日付は「向けた取引日」。引けの後（16:00 以降）に動いたら翌営業日向けになり、1通目に
  「遅れて実行。データは◯日の終値まで」と出る。取引時間中に動いても、未確定の今日の足は使わない。

## ファイル

| 場所 | 中身 |
|---|---|
| `main.py` | 入口だけ（`python main.py`） |
| `config.toml` | しきい値・売買の目安・急落の除外・右肩上がりの足切り・フィボナッチ・高βの一覧・TOPIX-17 ETF・実行の設定 |
| `stockbot/run.py` | いつ送るか・止めるか・記録 |
| `stockbot/pipeline.py` | 日報を作る流れ（日足1年分を1回だけ取り、新天地流とフィボナッチに渡す） |
| `stockbot/screen.py` | 足切り（2025-11 版のまま）・浅い押し目と下げ止まりの判定・売買の目安・右肩上がりの足切りの適用 |
| `stockbot/trend_quality.py` | 右肩上がりの指標と合否（mode: off/log/mark/filter、tier: loose/standard/strict） |
| `stockbot/fib.py` | フィボナッチ23.6%の枠（ジグザグ15%・RSI 30以下・来た・来そう・止まった。mode: off/log/show） |
| `stockbot/market.py` | 地合いスコア・TOPIX-17 の強いセクター |
| `stockbot/report.py` | LINE の文面 |
| `stockbot/notify.py` | 送信（`WORKER_URL` の Worker 経由。無ければ `LINE_TOKEN` で一斉送信） |
| `stockbot/clock.py` | 日本時間・営業日・どの取引日向けか |
| `stockbot/data.py`・`indicators.py` | 銘柄リスト・決算日の読み込み、株価の取得、指標（RSI は Wilder 式・大商いの急落） |
| `stockbot/jpx.py`・`references.py` | JPX の上場銘柄一覧・決算発表予定日の取得と更新 |
| `stockbot/record.py`・`outcomes.py` | 記録・候補の一覧・答え合わせ |
| `stockbot/backtest.py`・`backtest_fib.py`・`backtest_summary.py` | 過去の答え合わせ: Core/Watch・フィボナッチ・前の版との比べ（`.github/workflows/backtest.yml`） |
| `stockbot/backtest_sh.py` | 新天地流の過去の答え合わせ（`.github/workflows/backtest_sh.yml`） |
| `stockbot/backtest_big.py`・`backtest_events.py`・`backtest_check.py` | 確かめの4回目（`.github/workflows/verify_two.yml`）。始める日を20通り全部試す数え方と、TOPIX の分配金の直しもここ |
| `shintenchi/` | 新天地流（3通目）。`docs/shintenchi.md` |
| `bnf/` | B・N・F の判断を写す（**本番の日報では使っていない**）。指示文 `prompt.md`、本人の記録 `records/`、場面を作る `scene.py`、テスト `quiz.py`、当時の株価との突き合わせ `study.py`・`rule.py`、ほかの年への当てはめ `backtest.py`・`up.py`、5分足での予行演習 `rehearsal.py`。`docs/bnf_2027-01-01.md` |
| `data/universe_jpx.csv` | 銘柄リスト（JPX から7日ごとに自動更新） |
| `data/reference/earnings_schedule.csv` | 決算発表予定日（毎回更新。直近1〜2か月分） |
| `data/reference/tse_holidays.csv` | 東証の休業日（2030年まで） |
| `data/reference/updated.json` | 参照データを最後に更新した日 |
| `data/runs/<取引日>.json` | その日の記録（文面・候補・右肩上がりの足切りで外した銘柄と理由・地合い・取れた銘柄数・送信結果） |
| `data/runs/triggers.csv` | 起動のたびに1行（いつ・何から・どうしたか） |
| `data/picks.csv`・`data/outcomes.csv` | 配信した候補と答え合わせ |
| `cloudflare/stockbot-cron.js`・`.test.mjs` | Worker のコード（写し）とテスト |

答え合わせのルールは `stockbot/record.py` の先頭（IN目安の指値・目標・損切り・20営業日など。数字は `config.toml` の [run]）。

## よく使う操作

- お試し実行（送らない）: `gh api -X POST repos/kgikgken/stockbotTOM/actions/workflows/dryrun.yml/dispatches -f ref=main`
  銘柄を指定すると、Core・Watch・フィボナッチの条件のどこで落ちたかもログに出る（「この銘柄はなぜ出ない？」を調べるとき）:
  `-f 'inputs[tickers]=7203.T 9768.T'`（`scripts/check_tickers.py`）
- 本番のワークフローを送らずに通す（記録のコミットまで確かめる。銘柄リスト・決算日の更新はコミットされる）:
  `... /workflows/main.yml/dispatches -f ref=main -f 'inputs[dry_run]=true'`
- 本番を手で動かす（**ユーザーの了承が要る**）: `... /workflows/main.yml/dispatches -f ref=main -f 'inputs[source]=manual'`
  （送信済みなら送らない。送り直すときは `-f 'inputs[force]=true'`）
- 実行の一覧とログ: `gh api 'repos/kgikgken/stockbotTOM/actions/runs?per_page=10'`、
  `gh api repos/kgikgken/stockbotTOM/actions/jobs/<job_id>/logs`（ジョブが終わってから読める）
- 答え合わせのまとめ: `python -m stockbot.outcomes`
- 過去の答え合わせ（バックテスト）: `... /workflows/backtest.yml/dispatches -f ref=main`。約10年分の日足を取り（キャッシュ）、
  今の判定（Core/Watch・フィボナッチの「止まった」）を過去の毎日に当てはめ、前の版（12-22 まで）と TOPIX に比べて、結果を
  ブランチ `backtest-results` に置く（`git show origin/backtest-results:rebuild_picks.csv.gz`。`rebuild_*`）。数え方と合格の
  目安は `docs/rebuild_plan_2026-12-23.md`。前の版の結果は `tq_*`・`fib_*`、足切りを入れる前（ShortTerm 込み）は `picks.csv.gz`。
  判定は本番と同じ（`tests/test_backtest.py`・`test_backtest_fib.py` で同じ候補になることを確かめている）。決算の除外なし・
  今の銘柄リストだけ（上場廃止の銘柄は入らない）。2026-02〜07 は取っておく期間なので使わない。
- 新天地流の過去の答え合わせ: `... /workflows/backtest_sh.yml/dispatches -f ref=main`。本番と同じ範囲の日足（1年）・
  週足（10年。途中の週は日足から作る）を作って `shintenchi.screen` をそのまま呼ぶ。8組に分けて同時に動かし、
  `backtest-results` に `rebuild_sh_*` を置く（`stockbot/backtest_sh.py`。前の版は `sh_picks.csv.gz`、それを120営業日でも
  採点し直したものが `sh_picks_long.csv.gz`）。
- 別の選び方（株価だけの4つ）の確かめ: `... /workflows/backtest_factors.yml/dispatches -f ref=main`。ルールは
  `docs/factor_test_plan.md`（結果を見る前に決めた。あとから変えない）。結果は `backtest-results` の `factor_*.csv`。
- 思いつく限りの15個（大型株・配当・業種の乗り換え・買う時期）の確かめ: `... /workflows/backtest_ideas.yml/dispatches -f ref=main`。
  ルールは `docs/ideas_plan_2026-12-17.md`（t値3以上などの厳しい目安）。結果は `backtest-results` の `ideas_*.csv`。
- 確かめの3回目（地合いスコアと200日線の向き〔2006〜2017〕・急騰の後追い・月末月初・権利取りの前）:
  `... /workflows/backtest_ideas2.yml/dispatches -f ref=main`。ルールは `docs/ideas2_plan_2026-12-17.md`。
  結果は `backtest-results` の `ideas2_*.csv`。
- 確かめの4回目（割安で強い大型株を月1回〔2009〜2017〕・自社株買いと増配の発表のあと）:
  `... /workflows/verify_two.yml/dispatches -f ref=main`。ルールは `docs/verify_plan_2027-01-01.md`。結果は `backtest-results` の
  `verify_*.csv`。発表の一覧（TDnet の非公式 WEB-API）は Actions のキャッシュだけに置き、リポジトリには入れない。
- B・N・F の突き合わせと当てはめ: `... /workflows/bnf.yml/dispatches -f ref=main`（`bnf/STEP` の1行目の段を動かし、2行目のブランチに結果を置く。
  段は check・export・crash・quiz・rule・diag・recent〔直近の日足と5分足をキャッシュに残すだけ。Yahoo の5分足は直近60日しか取れない〕・
  rehearsal check／build・regime・rule-up）。足のキャッシュは作ったブランチからしか見えない（昔の足は `bnf-2027-01-01`、5分足は `bnf-exam-2027-01-02`）。決めごとは `docs/bnf_plan_2027-01-01.md`。結果は `backtest-results` の `bnf_*`。
- テスト: `pip install -r requirements.txt -c constraints.txt pytest==9.2.0 && python -m pytest tests -q`
- 文面や判定を意図して変えたら、スナップショットを作り直す（差を確かめてから）:
  `UPDATE_SNAPSHOT=1 python -m pytest tests/test_snapshot.py`
- この作業環境からは Yahoo・JPX に届かない。実データで確かめるのは dryrun（GitHub Actions）で。

### Worker を置き直す・確かめる（Cloudflare のコネクタがある会話で）

- いまの状態を見る: `GET /accounts/{account_id}/workers/scripts/stockbot-cron/schedules`・`/settings`（Secret は名前だけ見える）。
- 置き直す: `PUT /accounts/{account_id}/workers/scripts/stockbot-cron` に multipart で `worker.js` と metadata
  （`main_module`・`compatibility_date`・`observability`・**`keep_bindings: ["secret_text"]`**。付けないと GH_TOKEN が消える）。
- トークンを入れ替えたら確かめる: Cron Trigger を一時的に足す（`PUT .../schedules` に `27 23 * * *` と、15分ほど先の時刻の
  2つ。反映に最大15分）→ Worker が `dry_run` で `main.yml` を起動する（LINE には送らない）→ Actions に
  workflow_dispatch の実行が出たら、Cron Trigger を `27 23 * * *` だけに戻す。
- トークンの値は見ない・聞かない。古い Worker `kgikbot` の変数にも手を付けない（ユーザーのもの）。

## 時々やること

- **東証の休業日の表**は 2030 年まで。日報に「⚠️ 東証の休業日の表を…」が出たら `scripts/make_tse_holidays.py` で伸ばす。
- **Worker のトークンの期限**: 14日前から日報の1通目に警告が出る。ユーザーに作り直しを頼む（GitHub → Settings →
  Developer settings → Fine-grained tokens、stockbotTOM だけ、Actions: Read and write → Cloudflare の Worker の
  Secret `GH_TOKEN` を差し替え）。
- **ライブラリ**は本番で動いた版に固定（`requirements.txt`・`constraints.txt`）。上げるときは PR の dryrun で確かめる。
  yfinance は仕様がよく変わる（ニュースの形が変わって、ニュース判定が常に0点になっていた）。

## 知っておくこと

- **過去の答え合わせ（2026-12-17）: 1〜4通目の候補（Core・Watch・ShortTerm）は TOPIX に勝てなかった**
  （2017-04〜2025-12。日報のルールで1回あたり Core −0.04%・Watch +0.10%・ShortTerm −0.23%、同じ日数の TOPIX
  +0.22%・+0.17%・+0.05%）。**6通目（新天地流）の買い候補・底打ち候補も勝てなかった**（2018-01〜2025-12、
  1回あたり +0.06%・+0.01%、同じ日数の TOPIX +0.17%・+0.42%）。「3日続けてプラスなら撤退を同値に」も効かなかった
  （どの一覧も差は ±0.15pt 以内）。**毎日のトップ3（Core→Watch の上から3つ）だけでも同じ**（1回あたり −0.03%、
  TOPIX +0.11%。1位だけでも同じ）。詳しくは `docs/backtest_2026-12-17.md`。
- **株価だけの別の選び方4つ（52週高値の近く・中期の上昇・値動きの小ささ・1か月の下げすぎ）も TOPIX に勝てなかった**
  （2018〜2025、毎月入れ替え。`docs/factor_test_2026-12-17.md`）。対象の銘柄を全部同じ額ずつ持っても TOPIX に負けた
  （この8年は大きな会社が強かった）。
- **思いつく限りの15個（大型株の中で選ぶ5つ・高配当2つ・業種の乗り換え4つ・TOPIX を持つ時期4つ）も合格なし**
  （2018〜2025、配当込みでも。`docs/ideas_2026-12-17.md`）。地合いスコアで TOPIX を持つか休むかを決めると、
  ずっと持つより悪かった。
- **確かめの3回目も合格なし**（`docs/ideas2_2026-12-17.md`）。**日報の地合いスコアには、その後の TOPIX を当てる力が
  見つからない**（「やや強め」の後の TOPIX は 2009〜2017 は強め、2018〜2025 は弱めで、向きが定まらない。区切りを
  1日ずらすだけで数字が大きく動く）。200日線も同じ。**出来高を伴う急騰・急落の翌日に買うと、20営業日で TOPIX に
  平均 1.3・2.4 ポイント負けた**（t −3.0・−5.6。どの年も負け）。月末月初・配当の権利取りの前は差なし。
- **右肩上がりの足切りとフィボナッチ23.6%の枠も合格なし**（2018〜2025。`docs/trend_fib_2026-12-22.md`）。足切り（標準）は
  Core/Watch が出る日を 62%→15% に減らすが、1回あたりの成績は通した候補も外した候補も同じ。フィボナッチの上位5は1回 +0.37%、
  同じ日数の TOPIX +0.33%。どちらも本番には入れたまま（ユーザーが当てはめの前に入れると決めた。変えるときは了承を得る）。
- **組み直した枠（2026-12-23）も合格なし**（`docs/rebuild_2026-12-23.md`）。矛盾は消え、目標が損切りより遠い形になったが、TOPIX に
  勝てるとも、前の版よりはっきり良いとも言えない（1回の平均は Core +0.52%・フィボナッチ +0.49%・新天地流の買い +0.65%、同じ日数の
  TOPIX +0.27%・+0.40%・+0.82%）。Core は勝率 33% で、勝ち +6.8%・負け −2.6%。
- **割安で強い大型株（月1回）も、自社株買い・増配の発表のあとも、合格なし**（`docs/verify_2027-01-01.md`）。前者は、まだ使って
  いなかった 2009〜2017 年で TOPIX に年3%ほど負けた。後者は発表のあと最初の取引日に2%ほど上がって、その後は1か月横ばい。
- **B・N・F の型は「もう上がっている株を引けで買い、翌朝の寄りで売る」**（本人の持ち越し一覧5日分と当時の日足の突き合わせ。
  `docs/bnf_2027-01-01.md`）。6つの条件で本人の銘柄の8割を言い当てられるが、**骨組みだけの機械は 2009-07〜2025-12 で不合格**（往復0.1%の費用で
  年 −1.1%、TOPIX +10.5%。条件に合う株の一晩の平均は、市場の株ぜんぶと同じ）。
  指示文 `bnf/prompt.md` は、別の AI に過去の14問を解かせて合格（銘柄 25/35・判断 9/11。外した2問は、本人が大きく賭けた場面）。勝てるかは別。
  **AI に、知らない期間（2026-11-04〜12-29 の39晩）の引け前の場面で選ばせた予行演習は不合格**（市場の平均に1晩 −0.07%、t −0.4。
  `docs/bnf_rehearsal_2027-01-02.md`）。**骨組みの機械は、「上げ」（日経平均が25日線より上・60日の高値から3%以内・線が上向き）の晩だけ、
  25年の3つの時期すべてで市場の平均を上回る**が、差は1晩 +0.04% で、往復の費用が0.06%を超えると TOPIX に勝てない。本番には入れない。
  夜の上がりを比べる相手は 1306.T（日経平均の始値は、寄っていない株を前日の値で数えるので使わない）。
- **Yahoo の出来高は、分割・併合の割り直しの桁が違う銘柄がある**（りそな・みずほ・JT・NTT など。2009年1月の株券電子化の前に多い）。売買代金を使う
  古い期間の計算では `bnf/features.py` の `fix_volume` を通す。Yahoo は続けて取ると断ることがある（`bnf/prices.py` は休みながら取り直す）。
- **月1回の入れ替えは、始める日が何日かずれるだけで数字が大きく動く**（いちばん良い始め方と悪い始め方で、年3〜8%違う）。1通りの
  始め方の数字を信じず、始める日を20通り全部試した平均で見る（`stockbot/backtest_check.py`）。2018〜2025 年の「大型株・52週高値の
  近く」が良く見えていたのは、始める日の運だった。
- **過去の答え合わせは、配当を含めていない**（`auto_adjust=False` の終値。TOPIX 側も同じ）。高配当の選び方を比べる
  ときは配当込みも見る（`stockbot/backtest_ideas.py` の `_tr` の列）。
- **yfinance の日足の癖**: 2017-07〜2018-12 に東証の休業日の行（値が動かず出来高0）が20日ほど入っている。1306.T は
  2009-01 からしか無く、2014 年末の分割（1口→10口）が反映されていない。`stockbot/backtest_ideas2.py` の
  `drop_holidays`・`topix_series` で直している（それより前の確かめは直していない）。1306.T の分配金は 2015-07-10 が10倍で、
  2009〜2012 年の分が無い（`backtest_big.index_series` で直す）。個別の銘柄の配当にも、単位の間違いがまれにある（`load_prices`）。
- 株価は yfinance だけ（ユーザーの方針。J-Quants は使わない）。
- 信用残のデータは無い（`passes_credit_risk` は何もしない）。
- 決算日は JPX の決算発表予定日。載っていない会社は除外されない。発表日の前後3日（暦日）を外す。
- 日足は100銘柄ずつまとめて取る（`config.toml` の history.batch。1銘柄ずつ取るのと同じ足になることを確認済み。0 にすると1銘柄ずつ）。
- RSI は 2026-12-23 から Wilder 式（TradingView などと同じ平滑化。直近75本だけで計算）。それまでは単純平均の式で、Wilder 式とは
  値が大きくずれる（単純平均で 36〜40 のとき、Wilder 式ではだいたい 48〜56）。証券会社のアプリには単純平均の式のものもある。
- 強い株が25日線まで休んだときの RSI（Wilder 式）は 44〜60（2018〜2025 年に条件に合った 3,875 件。95% が 47〜56）。Core の
  「40 以上」は、ほとんどの押し目を通す確認用で、選ぶ条件ではない。
- 地合いスコアは 2026-12-17 の修正まで、ほぼ毎日「やや強め・攻め寄り」だった（記録を見比べるときの注意）。
- `WORKER_AUTH_TOKEN` の Secret は空（Worker は認証なしで受けている）。
- Artifact のダウンロードは、この作業環境のプロキシで失敗しやすい。ログは REST で読む。

- **右肩上がりの足切りの日足**は、絞る前の Core/Watch 候補だけ2年分を別に取る。候補の8割未満しか取れなければその日は
  足切りを休み（外さない）、1通目の頭に一言出る。外した日は Core・Watch の欄に「※右肩上がりの条件で◯銘柄を外した」。
- **フィボナッチの枠**は、上げの波（下値と高値の組）ごとに「来た」「来そう」「止まった」へ条件がそろって初めて入った日だけ
  出す。同じ銘柄が「来そう」→「来た」→「止まった」と続けて出ることはある。買う目安は「止まった」だけ。
- **新天地流の買い候補の答え合わせは最長120営業日**（2026-12-24 の日報から。それより前の候補は20営業日のまま）。4か月分の日足では
  足りないので、1年分の日足で数える（`record.update_outcomes` の long_frames）。
- 答え合わせのまとめ（`python -m stockbot.outcomes`）は、組み直した枠と前の版（`config.toml` の rules_since より前）を分けて出す。

## 変更の記録

- 2026-12-23: 3つの枠を「1つの枠に考え方は1つ」に組み直した（ユーザーが案を見て「本番も変えてください」と了承）。Core/Watch は
  点数（Edge・Theme・Fit）をやめて条件だけにし、RSI を 25〜40 → 40 以上（Wilder 式）、目標を直近20日の高値、損益比 1.5 以上に。
  フィボナッチは RSI 30 以下と「止まった」を足し、損切りを近くした。新天地流は天井圏・下降を先に決め、上げすぎ（半年の安値から
  50%超）を外し、右側のピンポイントを右側だけにし、買い候補の採点を120営業日にした。比べた結果は `docs/rebuild_2026-12-23.md`。
- 2026-12-22: Cloudflare に Worker「stockbot-cron」を置いた（それまで存在せず、8:27 の起動は一度も無かった）。12-23 の朝に
  初めて自動で起動し、3通とも送れた。予備の定期実行は、
  Worker が失敗した日だけその日のうちに送るようにした。
- 2026-12-22（決めたのは 12-18）: 右肩上がりの足切り（filter・standard）とフィボナッチ23.6%の枠（show）を追加。配信を
  6通から3通にし、ShortTerm と X投稿用メモをやめた。**過去の当てはめの前に入れた**（ユーザーの了承済み）。答え合わせは
  この日の前後で分けて見る。12-21 までの日報は足切りなし。当てはめの結果は `docs/trend_fib_2026-12-22.md`（合格なし）。
- 2026-12-17: 日足をまとめて取るようにした（3,700 銘柄で約15分→数分。文面は同じ）。PR #127（別の会話で作った新天地流の修正）は入れずに閉じた。
- 2026-12-17: `stockbot/` パッケージに分割（分割前の main.py と同じ文面になることを保存データ＋合成データで確認）。
  地合いスコアを修正（VIX・米10年金利を前日比ではなく水準で見る）。ニュース判定を外した（yfinance のニュースは
  英語で形も変わり、常に0点だった）。銘柄リストと決算発表予定日を JPX から自動更新。記録・答え合わせ・
  取得不足での停止・Cloudflare からの起動・休業日と送信済みの判定・ライブラリの固定を追加。
- 2026-12-12: 6通目（相場の一生チェック・新天地流）を追加。お試し実行（dryrun）を追加。
- 2026-12-12: 2025-11-26 版に全部戻した（送信は今と同じ Worker 経由、平日 8:27 の1回）。
