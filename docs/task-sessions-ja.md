# Kaggle で複数の推論と Git 作業をまとめて行う

2026年12月26日 UTC に、Kaggle 無料枠の非公開環境で試した。
Muse Glimmer 30B は T4 2台の**同じ対話セッションで1回ロードし、7件に正解**した。
同じ事前入力の[バッチも全6問に正解](glimmer-t4.md#6問のバッチ実行と対話の比較)し、
対話での6回答と終了理由がすべて一致した。モデル準備と最初の生成に大半の時間がかかった。
あらかじめ依頼と入力をまとめておくと、2件目以降は1件約4〜5秒で処理できた。

[バッチと対話の選び方](experiments.md#choosing-compute)、
[GPU と TPU の記録](accelerator-runs-ja.md)、
[モデルとランタイムの固定方法](glimmer-t4.md)も参照。
MCP からは `local_experiment_guide` の `topic=workflow` または
`topic=measurements`、Skills over MCP からは
`skill://kaggle-experiments/SKILL.md` を参照できる。
古いツール一覧を保持している接続では、モデルの固定版を確認した
`local_model_catalog`、自分のバッチの `local_batch_lookup`、
または `local_sessions_list` の応答内にある `experiment_guide` を探す。
0.3.13以降では、この項目の `repository_url` から
[リポジトリの手順](../skills/kaggle-experiments/SKILL.md)にも移動できる。
リンク先は main の最新版で、実際に使えるツールと引数は接続ごとに確認する。

## 実行経路

| 用途 | 入口 | 確認と終了 |
| --- | --- | --- |
| 無人で固定したタスク一覧を処理 | `--prepare-batch` でローカルに引数を保存し、`local_batch_submit` に1回送る | `local_batch_lookup` と版指定のログ、結果ファイルを照合する |
| モデルを保ったまま複数の入力を処理 | `create_notebook_session` と信頼できる Jupyter クライアントを使う | 結果回収後にカーネルを削除し、該当 ID を `cancel_notebook_session` へ渡す |
| 事前に多数のファイルを置く | 非公開 Dataset を作成、処理完了後にモデルと一緒にマウントする | 保存版とワーカー上で件数、ファイル名、サイズ、SHA-256 を確認する |
| セッション開始後に追加する | `--live-file` で1件の短い UTF-8 タスクを送る | PUT の HTTP 201、ワーカー内の SHA-256、回答の ID `live` を照合する |
| リポジトリで成果物を作る | Internet を有効にし、公開リポジトリを clone して固定版をチェックアウトする | 作業ブランチでテスト、差分検査とコミット後、承認された範囲で回収または提出する |

MCP はセッション管理を行う。対話のクライアントは Jupyter の HTTPS でファイル転送と
カーネル管理、WebSocket でコード実行を行う。CLI 2.2.5 と隔離環境の2.2.6で
`kernels push`、`--no-run`、`logs -f` を確認した。これらはそれぞれバッチ、
保存のみ、ログ追跡に使う。公式 CLI 単独の対話セル送信コマンドは確認していない。

## データの準備

[サンプル](../examples/task_inputs/) は合成データだけで構成した。
`tasks.jsonl` の各行は次の形式を取る。

```json
{"id":"lookup","source":"inventory.csv","prompt":"Which item has the largest quantity? Return its item code only."}
```

- 1〜12タスク、重複しない ID、同じディレクトリの入力、空でない指示文を用意する。
  `live` は追加用に予約される。通常の入力は UTF-8、拡張子 `.bin` は
  符号なしバイトの十進リストとしてモデルに渡す。画像や音声の理解は対象外。
- このサンプルでは平坦な ASCII ファイル名、1ファイル64 KiB以内、
  指示文と展開済みデータを合わせた1問2,048バイト以内とした。
  トークン数は別に確認する。Glimmer のコンテキスト設定は1,024。
- 解答キーは入力フォルダの外に置く。`{"lookup":["Q42"]}` のようにタスク ID を
  受理する文字列のリストに対応付ける。キーは採点用コードに含まれるため、
  ホストだけで採点する場合は [外部採点](#host-grading)の手順を使う。
  タスクと回答は実行命令に変換しない。
- 大きなモデルは Kaggle Models の固定版を参照する。
  データは小さければ `local_dataset_create` に渡せる。合計1 MiB、
  32ファイルまで。これを超える場合は
  [CLI と metadata による準備](experiments.md#stage-private-inputs-before-requesting-compute)
  を使う。機密情報をコード、Dataset、URL、モデル入力に含めない。

## ホストでの再現例

リポジトリ直下から実行する。この例のクライアントはホストのループバックに接続する。
事前にツール、利用残枠、実行中のジョブ、モデルアクセスを確認する。
各 ID は使い回さず、呼び出し前に保存する。出力先は非公開の既存ディレクトリを用意する。
`stage_tasks.py` は Dataset と新しい非公開 Python スクリプトを作る。
`QuickSave` で入力を設定し、GPU と TPU を無効のまま保存する。

```sh
umask 077
RUN_DIR=$(mktemp -d)
ENGINE=glimmer-t4
UPLOAD_ID="inputs-$(date -u +%Y%m%d-%H%M%S)"
RUN_ID="tasks-$(date -u +%Y%m%d-%H%M%S)"
uv run examples/stage_tasks.py "$ENGINE" --owner "$KAGGLE_USERNAME" \
  --upload-id "$UPLOAD_ID" --output "$RUN_DIR/stage"
```

既存の非公開 Dataset バージョン1を使うときは、`--upload-id` の箇所を
`--dataset "$DATASET"` にする。入力元は両コマンドで同じ `--inputs DIR` を指定する。
既定では同梱サンプルを使う。作成に失敗した場合は先に `intent.json`、
`upload.json`、`events.jsonl`、`script.json` の有無と内容を確認する。
`local_dataset_lookup` で参照を回収し、準備完了、非公開設定、版を確認する。
`script.json` があれば保存済みの slug を照合する。書き込みは自動再送しない。
同じ引数と出力先で `--resume` を付けると、既存の受付記録と入力を読み戻せる。
スクリプト作成前なら新規保存に進む。保存要求の記録がある場合は同じ参照の
v1 とソース、設定を読み取って照合する。応答不明で版を検証できない場合は停止する。

```sh
WORKSPACE="$RUN_DIR/stage/workspace.json"
NOTEBOOK=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["notebook"])' "$WORKSPACE")
DATASET=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["dataset"])' "$WORKSPACE")
uv run examples/run_tasks.py "$ENGINE" --run-id "$RUN_ID" --output "$RUN_DIR" \
  --notebook "$NOTEBOOK" --dataset "$DATASET" --startup-seconds 600
```

- CPU 用は準備と実行の両方に `qwen-cpu` を指定する。モデル入力は
  `qwen-lm/qwen-3/transformers/0.6b/1`。通常 Internet 無効で動く。
  Glimmer と Git 例では Internet が必要になる。
- カスタム依頼を実行するときは `--inputs DIR` を指定し、必要に応じて
  `--key KEY.json` と `--live-file EXTRA.txt` を実行側に追加する。
  追加タスクはセッション準備後、モデル実行前に Jupyter へ1回送る。
  同梱例には追加コードを読み出す検査がある。`--no-note` で省略できる。
- 処理上限は CPU 900秒、T4 1,500秒。接続待ちの上限は別に指定する。
  終了コード0は手順完了かつ採点した範囲で誤答なし、1は不合格、
  2は処理または照合が未確定。未採点なら `answers_correct` は null になり得る。
  `result.json` の `workflow_completed`、`generation_completed`、`results`、
  `answers_correct`、`git.stage` を個別に読む。
  `events.jsonl` の終了処理とセッション記録も突合する。

バッチ用の次のコマンドは送信せず、MCP に渡す引数だけを作る。
対話用ファイルと Git の操作はこのバッチ例には含めない。

```sh
python3 examples/run_tasks.py "$ENGINE" --prepare-batch --dataset "$DATASET" \
  --run-id "batch-$(date -u +%Y%m%d-%H%M%S)" --output "$RUN_DIR/batch.request.json"
```

<a id="host-grading"></a>
## ホストで正解表を管理して採点する

`run_tasks.py` に `--withhold-key` を付けると、サンプルと追加の依頼を含む
タスクの正解表をワーカーに渡さない。`--key` は送信側には指定しない。
正解表は入力ディレクトリの外に置く。指示や入力データ自体に含まれる情報は
ワーカーに送信される。作業ブランチの直接公開やドラフト PR の例とは併用しない。

対話実行の後は手元のディレクトリを指定する。

```sh
python3 examples/score_tasks.py --interactive "$RUN_DIR/$RUN_ID" \
  --output "$RUN_DIR/$RUN_ID/score.json"
```

バッチ用には次のように引数を生成する。

```sh
python3 examples/run_tasks.py qwen-cpu --prepare-batch --withhold-key \
  --dataset "$DATASET" --run-id "grade-$(date -u +%Y%m%d-%H%M%S)" \
  --output "$RUN_DIR/grade.request.json"
```

同じ5ファイルを含む非公開 Dataset を使う。この JSON を
`local_batch_submit` に1回だけ渡す。結果の照合とホスト採点は次の順で実施する。

```sh
python3 examples/record_runs.py --history "$RUN_DIR/grade.history.jsonl" \
  --interval 120 --watch-seconds 7200 "$RUN_DIR/grade.request.json"
python3 examples/score_tasks.py --batch "$RUN_DIR/grade.request.json" \
  --history "$RUN_DIR/grade.history.jsonl" --output "$RUN_DIR/score.json"
```

- カスタム入力は採点時にも `--inputs DIR`、加えて `--key KEY.json` を指定する。
  追加ファイルを使った場合は `live` も採点対象に含める。
- [採点スクリプト](../examples/score_tasks.py) はネットワークを使わず、
  保存したコードも実行しない。入力ファイルと結果の SHA-256、依頼 ID と順序、
  対話の終了処理またはバッチの版とログに由来する照合記録を確認する。
  元ファイルと履歴は信頼できる場所で保管する。
- 終了コードは0が全問合格、1が不合格を含む、2が照合不能。
  出力先は新規ファイルを指定する。各タスクの判定、ホストとワーカーの
  採点差、結果と採点キーのハッシュを保存する。実際の回答は元の結果に残る。
  判定は文字列と終了理由による。自由記述の品質までは評価しない。
- MCP 0.3.14以降では結果の `reported_grading` にワーカーの採点状況が入る。
  `completed` は処理数、`graded` は採点数、`correct` はそのうちの正解数。
  `status=ungraded` のときはワーカー側の正解率は未定義。
  `status=inconsistent` のときは集計を使う前に回答と記録を再確認する。

12月26日に正解表を送った5対話、計32件をホストで再採点し、ワーカーの判定と全件一致した。
さらに同日06:05:42.508 UTC、CPU バッチに Qwen3-0.6B、同じ6問、追加ファイルなし、
正解表なし、Internet 無効、上限900秒を指定した。コード開始まで7.492秒、
実行68秒。ワーカーは処理成功、採点0件、`answers_correct=null`。
ホストでは時刻、分類、翻訳の3件が正解で **3/6**。初回の対話での共通6問と
回答、終了理由がすべて一致した。[各回答と判定の JSON](results/task-batches-20261226.json)
に実行条件と処理時間を収録した。ログと結果ファイルで照合した SHA-256 は
`e8890ae52d1566c169d1f35465c870a3c23ac5ea80b1d6d7a47d30bbce69a743`。

06:16:23.837 UTC 受付の対話でも、同じ5ファイルと Qwen3-0.6B を指定し、
Internet 無効、`--withhold-key`、`--live-file`、接続待ち上限300秒で試した。
コードの生成後に正解表が空であることを確認し、ホストの採点キーには
同梱6問に加えて `"live": ["X73M"]` を設定した。
次の UTF-8 データを改行1つ、末尾改行なしの121バイトで用意し、
接続後にファイルを転送した。PUT は HTTP 201。ワーカーの入力ハッシュも一致した。

```text
次の文にある注文番号だけを出力してください。説明は不要です。
注文番号は X73M です。
```

追加の回答は `X73M` で正解。事前に置いた6問の回答と終了理由は
同日の CPU バッチとすべて一致した。ワーカーでの採点は0件、ホストは **4/7**。
06:18:06 にカーネル削除 HTTP 204 とセッション取り消しの受付を確認した。
結果 SHA-256 は `c5c4bd39f004b7e8be43f9218b5d594ce8bece5b0e0784dca7857032bdc76073`。

## Git での回収と提出

`run_tasks.py` に `--git-demo` を追加したときだけ有効。
認証情報を使わず [公開リポジトリ](https://github.com/TakashiSasaki/kaggle-mcp-proxy)
を取得し、レビュー済みの `3e17177e4fccb4772ffb34d4d1fa4cda49350084` から
`kaggle/<run_id>` を作る。ホストの Git 設定から氏名とメールアドレスを渡す。
テストは固定版の `examples/test_glimmer_cpu.py` を指定。
スクリプトが作る `kaggle-task-summary.json` の内容は処理件数、採点結果、
入力ファイル名とハッシュ。モデルが任意のコードを作成して実行する仕組みは含まない。

| モード | データの行き先 | 実証範囲 |
| --- | --- | --- |
| `--submit bundle`（既定） | 親コミットを除いた Git bundle を結果 JSON で回収。サンプル上限16 KiB | CPU と T4 で回収と独立照合に成功 |
| `--submit rehearse` | Kaggle 内の一時 bare リポジトリ。2 MiB の乱数ファイルも一緒に新規ブランチへ送る | 転送先の HEAD、サイズ、main 不変を確認。実験後に一時リモートは消える |
| `--submit branch` | Kaggle から GitHub の新規作業ブランチへ直接 push。結果には識別子だけを残す | 送信制御をローカルテスト。GitHub 認証を使った実送信は未検証 |
| `--submit draft-pr` | リモート HEAD 一致後、Kaggle から GitHub REST API でドラフト PR を1件作成 | 成功、通信断、既存ブランチ、返信不一致を模擬。GitHub 実作成は未検証 |

小さい bundle は元の履歴を持つチェックアウトから次で検証できる。
オブジェクトの展開には使い捨ての bare リポジトリを使う。
親、作者、コミッター、ファイル名、モード、内容、結果の SHA-256 を照合する。

```sh
python3 examples/verify_task_commit.py "$RUN_DIR/$RUN_ID" \
  --output "$RUN_DIR/$RUN_ID/verified.json"
```

### GitHub へ直接送る場合

実際の公開には、公開してよいデータ、提出先、権限の確認が必要。
この例の送信先は上記の公開リポジトリに固定し、同梱サンプルのファイルと
ハッシュが一致するときだけ外部送信を選択できる。
実務に転用するときは送信先、ベース、変更ファイルの許可範囲、テストを
レビューし、出力物の機密性とサイズを確認する。大きな成果物や重みは
非公開ストレージ側に置き、必要に応じてその識別情報をコミットする。

1. 専用の非公開ノートブックに、対象リポジトリだけを選んだ期限の短い
   [fine-grained token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens)
   を Kaggle Secrets の `KAGGLE_MCP_GITHUB` として設定する。
   [ブランチ作成](https://docs.github.com/en/rest/git/refs#create-a-reference)用に
   Contents の書き込み、[ドラフト PR](https://docs.github.com/en/rest/pulls/pulls#create-a-pull-request)
   を作る場合は Pull requests の書き込みが必要。
   ホストの既存トークンは転送しない。シークレットにアクセスできるコード全体を
   信頼できる場合に限る。モデル回答をそのまま実行しない。
2. 認可された動作に応じて `--git-demo --submit branch` または
   `--git-demo --submit draft-pr` を対話コマンドに加える。
   [Kaggle の UserSecretsClient](https://github.com/Kaggle/docker-python/blob/main/patches/kaggle_secrets.py)
   で取得した値は URL、Git 設定ファイル、ログに出さない。
3. [Git の空の期待値を使う lease](https://git-scm.com/docs/git-push) で、
   既存ブランチの更新を拒否する。`git.stage=push_unconfirmed` では対象の参照と
   コミット SHA を調べる。`pr_unconfirmed` では同じ head と base の PR を先に検索する。
   投稿を自動再送しない。PR 作成が不明でもブランチが残っている場合がある。
   本例に main への push、既存ブランチの上書き、自動マージは含まれない。

## 対話試験の実測

[機械可読の記録](results/task-sessions-20261226.json) に6試行、合計39件の回答、
終了理由、処理時間、各入力ファイルと結果の SHA-256、CPU・GPU 情報、終了処理を収録した。
合成入力を使い、個別のアカウント、ノートブック、セッション ID、
Git bundle 本体は公開記録から除外した。時刻は UTC。
接続待ちは作成受付からクライアントが接続可能と観測するまで。ワーカー時間には
セットアップ、モデル生成と必要な Git 操作を含む。

| 試行 | 接続待ち | ワーカー | Internet | 回答合格 | Git |
| --- | ---: | ---: | --- | ---: | --- |
| Qwen 初回 | 22.373秒 | 153秒 | 有効 | 4/7 | 812 B の bundle を検証 |
| Glimmer T4 | 14.676秒 | 525秒 | 有効 | 7/7 | 811 B の bundle を検証 |
| Qwen 同じ入力を再試行 | 22.427秒 | 79秒 | 有効 | 4/7 | 作業ブランチ転送2 MiB |
| Qwen 指示3件変更 | 21.853秒 | 54秒 | 無効 | 4/7 | なし |
| Qwen 別の入力と追加ファイル | 21.849秒 | 65秒 | 有効 | 2/4 | 作業ブランチ転送2 MiB |
| Qwen 正解表をホストのみに置き、日本語の依頼を追加 | 30.585秒 | 67秒 | 無効 | 4/7 | なし |

Qwen は 0.6B、Python 3.13.18、PyTorch 2.11.0+cpu、Transformers 5.20.2、
FP32、4スレッド、思考モード無効、greedy、最大32トークン。
Glimmer は第三者による 30B Q4_K_M、llama.cpp b13718、
温度0、推論強度 low、推論予算48、最大96トークン。
入力と採点方法をそろえた初回同士も、モデル規模、精度、生成上限、
ランタイムが異なる。機種別の性能差や一般的な正解率の推定には使えない。

### 初回の共通タスク

| ID | 依頼 | Glimmer | Qwen |
| --- | --- | --- | --- |
| extract | 日本語の会議案内から開始時刻を抽出 | 14:30 | 14:30 |
| lookup | CSV の最大数量の商品コード | Q42 | K17 と誤答、説明付き |
| sum | CSV の3件の数量の合計 | 31 | 生成上限に到達 |
| classify | サポート依頼を3分類 | refund | refund |
| translate | 都市名だけ英訳 | Osaka | Osaka |
| binary | 8バイトを十進数で提示し最大値を選ぶ | 255 | 生成上限に到達 |
| live | 追加ファイルからコードを抽出 | K9Z7 | K9Z7 |

先頭末尾の空白と末尾の句点・ピリオドを除き、大文字小文字を無視して
許容回答と照合した。終了理由が `stop` のときだけ合格する。
Qwen の指示変更試験では合計31が回答に含まれたものの、説明付きで不合格となった。
別入力試験は作業中に指定した追加ファイルの `Z8Q3` と分類が正解、
参照コード `P4KM` は一部欠落、時刻は説明付きで不合格となった。

### Glimmer でモデルを再利用した効果

- 05:14:02.778 受付、05:14:17.454 接続可能、05:14:20〜05:23:05 実行。
  CUDA アーカイブ準備19.86秒、重みコピー245.97秒を含む起動407.13秒。
  [固定したモデル](glimmer-t4.md)の SHA-256 を照合した。
- Tesla T4 2台、53/53層オフロード。モデルバッファー7,622.43と8,148.23 MiB。
  生成中は各452点を採取し、VRAM 最大7,959と8,481 MiB、
  GPU 稼働率最大85%と74%を記録した。
- 初回の入力処理66.889秒、生成19.855秒。2件目以降はそれぞれ
  49トークンを再利用し、入力と生成の合計は約4.13〜4.75秒、
  生成速度は約13.60〜13.65 tok/s。1台のサーバーで順番に処理した。
- 05:23:06.512 カーネル削除 HTTP 204、05:23:07.095 セッション取り消し受付。
  結果 SHA-256 は
  `49ed277453434ac307152d0a51fab271e6954a6ce2d5f01364bdd56705025bfe`。

### データ準備で見つけた問題

1. 公式 MCP の `upload_dataset_file` はバイト列を渡せないため、初回の
   5ファイル計1,002バイトは CLI 2.2.5 で非公開作成した。各モデルの
   `QuickSave` で同じ Dataset を参照。起動後の検査用に19バイトも送った。
2. 追加実装した `local_dataset_create` で6ファイル計66,619バイトを約15秒で作成。
   64 KiB のバイナリも含めた。再起動後の再送では `dispatched=false`、
   変更を加えた同じ ID では `upload_id_conflict`。Internet 無効でも
   すべてのハッシュをワーカーで照合できた。
3. 別の4ファイル計474バイトの登録直後に読み取りで JSON 解析エラーが発生。
   どの読み取り呼び出しかは当時のログでは特定できなかった。
   `local_dataset_lookup` で受付記録を回収し、状態、版、全ファイルの一致を確認した。
   既存の Dataset に対しスクリプトを1回保存して実験を完走。
   [準備クライアント](../examples/stage_tasks.py)に読み取りごとの記録と
   上限付きの再照会を追加した。非公開設定や版の不一致では停止する。
   作成した作業ディレクトリに `--resume` を適用して、再保存せずに
   同じ参照、入力、ソースを確認できることも検証した。
