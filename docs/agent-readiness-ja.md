# Kaggle MCP ブリッジを他のエージェントから使うときの評価

2026-12-26 の更新では[事前入力・対話での複数推論・Git 提出](task-sessions-ja.md)と [Skills over MCP 経由の手順配信](experiments.md#read-the-guide-over-mcp)を追加した。12月20日受付の TPU の E5 推論は完了し、T4 と同じ3問に正解した。[再検証の条件と監視手順](accelerator-runs-ja.md)を参照。

## 最初に確認すること

このホストでは Kaggle MCP を優先する。実行前に接続のツールと引数、
既存ジョブ、利用枠、モデルの固定版とアクセスを確認する。
公式ツールは `request` の内側、`local_*` は直下に引数を置く。
手順は `local_experiment_guide` の `topic=workflow`、実測は
`topic=measurements`。Skills over MCP の入口は `skill://kaggle-experiments/SKILL.md`。

| やりたいこと | 最初の操作 | 見落としやすい点 |
| --- | --- | --- |
| [バッチで処理する](experiments.md#submitting-and-checking-a-run) | ソースと固有の `run_id` を保存して `local_batch_submit` | 応答が途切れたら `local_batch_lookup`。待機中に重複投入しない |
| [バッチを止める](experiments.md#stopping-a-batch) | `local_batch_lookup` の `cancellation_guidance` で対象を確認し、Kaggle のセッション管理で所有者・ノートブック・版を照合する | 監視を止めても後から実行され得る。ID は推測しない。`CANCEL_REQUESTED` は処理中。`CANCEL_ACKNOWLEDGED` を確認する |
| [対話で複数の依頼を処理する](task-sessions-ja.md) | 非公開スクリプトに `create_notebook_session`、`local_sessions_list` と `local_session_recover` で接続準備を照合 | セル実行は Jupyter。自分のカーネルを削除し、照合済みセッションをキャンセルする |
| [入力を事前に置く](experiments.md#stage-private-inputs-before-requesting-compute) | 非公開 Dataset。1 MiB・32ファイル以内なら `local_dataset_create` | READY、非公開、版、件数と実行側 SHA-256 を照合。追加の短い依頼には Jupyter でファイルを渡せる |
| [実機を選ぶ](accelerator-runs-ja.md) | CPU バッチは文字列 `"None"`。GPU・TPU は `get_accelerator_quota` | 週の残枠と即時の割当は別。T4 の FP16、TPU の JAX 等で実機と計算先を確認する |
| [正解率を調べる](task-sessions-ja.md#host-grading) | 保存版、ログ、結果ハッシュの一致を確認し、処理数と採点数を読む | `COMPLETE` や `success=true` だけでは判定不能。正解表をホストに保持する方式も使える |
| [Git で提出する](task-sessions-ja.md) | 固定版を取得し、差分とテストを確認する | 小さい bundle は隔離して検証。実際の GitHub 公開には承認と専用の権限が必要。ホストの資格情報は渡さない |

署名付き URL、トークン、生の入力や非公開 ID を公開ログに含めない。
CLI を併用した場合は経路を記録する。CLI の `kernels push` はバッチ、
`logs -f` はログ追跡に使う。

### 古いツール一覧から参照する場合

12月26日 05:56 UTC、ホストの 0.3.12 は90ツール。新しい Codex app-server で
`app/read` と `mcpServerStatus/list` を確認すると、各87ツールだった。
`local_dataset_create`、`local_dataset_lookup`、`local_experiment_guide` がなく、
22件の説明も異なった。`app/list` に `forceRefetch` を指定した後も、
06:00 の新規プロセスで同じ差を確認した。

06:02、0.3.13 で古い一覧にある3件を同じクラウド接続から呼んだ。
モデルの固定版を指定した `local_model_catalog`、`local_sessions_list`、
`refresh=false` の `local_batch_lookup` のすべてで、応答内の
`experiment_guide` にスキル URI、トピック、公開リポジトリへのリンクが入った。
テキストと構造化データの両方で一致を確認した。この方法で手順を参照できる。
実行前には接続に公開されている引数、実行後には返された内容を確認する。
[ホスト採点](task-sessions-ja.md#host-grading)では、バッチが成功しても
回答は未採点のことがある。

## 12月21日当時の記録

2026-12-21 UTC、Go 版 `0.3.1` までの実験記録。

**同じ Kaggle アカウントを使う信頼済みのエージェントに、小規模な非公開バッチ実験を任せられる。** 投入前に依頼を保存し、結果の判定条件を決め、応答が不明なときに再投入を止められることが前提になる。別々の利用者への権限分離、消費時間の強制制限、開始時刻保証が必要な用途は現状の評価範囲を超える。

06:07 UTC 時点で、非公開・インターネット無効の15件のうち CPU 10件と T4 4件が終了した。14件すべてで版、実行 ID、ログに残したハッシュと出力を照合できた。11件はスクリプトの合格条件を満たし、Qwen3 の3件は厳密な回答形式を含む採点で不合格となった。残る TPU 1件は `QUEUED` で、今回の E5 推論の評価は保留。週の残枠があっても開始を保証できない。

## 呼び方

| 呼称 | 対象 |
| --- | --- |
| Kaggle 公式 MCP サーバー | Kaggle が提供する [リモート MCP](https://www.kaggle.com/docs/mcp)。調査時に公式76ツール。 |
| Kaggle MCP ブリッジ | このホストの Go 製 `kaggle-mcp-proxy`。公式 MCP に接続し、独自の11ツールと応答の補正を追加する。 |
| Kaggle CLI | このホストの Python 製コマンド `kaggle`。確認した2.2.5ではノートブックなどの操作と診断に使用。 |
| Kaggle Models | [モデルの保管・配布機能](https://www.kaggle.com/docs/models)。MCP や CLI から参照できる。 |

外部からの接続には既存の Secure MCP Tunnel を使う。ホスト内は `http://127.0.0.1:8791/mcp` で同じブリッジに接続できる。接続先の表示名だけでは、どちらの MCP を使っているか判断できない。`local_batch_lookup` などの独自ツールの有無を確認する。

## 実運用で確認したこと

| 観点 | 判定 | 観測と制約 |
| --- | --- | --- |
| 他のエージェントからの利用 | 実証済み | 別の Codex エージェントが CPU と T4 に投入。新しい Codex のクラウド経路で集計を依頼し、別のスレッドで回収した。agy はこのホストで Python MCP クライアントを使って読めた。agy に組み込みの Kaggle 接続はなかった。 |
| 依頼の重複防止 | 同じ ID と台帳で有効 | プロキシ再起動後とクラウド経由の再送で、完了済み CPU ジョブの同じ受付記録と第1版を確認。並行12件とプロセス中断は模擬環境で検証した。公式の `save_notebook` への直接送信、新規 ID、台帳消失は対象外。 |
| 成否の判定 | スクリプトの判定が必要 | 実行終了の `COMPLETE` と `report.success=false` が両立する例が3件。採点条件、実デバイス、出力を確認する。モデルの誤答とブリッジの故障を区別する。 |
| 入力の再現性 | ファイル単位で確認可能 | モデル参照の順序とフレームワークの大文字小文字は異なっても照合できた。ノートブックの入力版が省略された3件は `metadata_verified=false` のまま。子が読んだ実行 ID と SHA-256 を `--input-record` で照合できた。同じ内容を持つ別版の区別はつかない。 |
| 結果の受け渡し | 小さな JSON に適する | `local_kernel_result` で版、実行 ID、SHA-256 を照合。署名付き URL をエージェントに渡さずに取得できた。最大64 KiB。大きな重みや埋め込みは Kaggle に残し、識別子と要約を渡す。 |
| 同時読み取り | 3接続で実証 | ホスト内の MCP SDK 2.3.0 で3クライアントを同時に接続。各クライアントの台帳のみの照会は4.8～6.8 ms、保存内容と状態の再照会は1.30～2.18秒、結果取得は0.42～0.56秒。計9回の読み取りはすべて再試行なしで一致。試験は1回で、継続的な負荷や稼働率は未測定。 |
| 状態とログ | 一時的な欠落あり | クラウド経由の状態照会が1回不明になり、読み直しで確認した。スケジューラーが `RUNNING` でも実行前の時間がある。CLI が保存ログの欠落時に出す改行だけの応答は0.2.3で空・不完全として扱う。 |
| ツールの反映 | クライアント側も要確認 | ChatGPT のツール更新後も Codex の一覧に旧83個が残った。`app/list` の `forceRefetch` 後の新規スレッドでは86個、元の会話も後から86個となり、3個の追加ツールを呼べた。再取得だけの効果や固定の反映時間は未確認。 |

エージェントが別の接続から作業を再開する場合は、[実験の手順](experiments.md#submitting-and-checking-a-run)と[読み取り専用クライアント](../examples/check_run.py)を使う。ログと出力は同じスクリプトが生成するため、ハッシュ一致は計算自体の正しさまで保証しない。

## 無人運用に広げる前の優先課題

1. **権限の範囲を絞る。** ホスト内の接続では呼び出し元ごとの認可を行わず、このホストの Kaggle 資格情報を使う。読み取り役には読み取り専用の接続を用意し、実験役には必要なツールだけを許可するのが次の課題。削除、キャンセル、公開、外部通信の有効化を個別に制御する。現状は公式ツールへの直接送信やノートブック全体を削除する `local_kernel_delete` もある。[MCP のツール注釈](https://blog.modelcontextprotocol.io/posts/2026-03-16-tool-annotations/)は認可機能を持たない。
2. **複数の依頼による計算枠の競合に備える。** ID の重複防止は、異なる ID の同時実行を制御しない。現状ではオーケストレーターで同時投入数と実行時間を管理する。将来は受付時の残枠確認、最大要求時間、実験ごとの予算を一か所で制御し、同時に2件が来た場合に検証する。
3. **不明な状態を後から調べられるようにする。** [読み取り用クライアント](experiments.md#read-only-handoff)の JSON に実行 ID、状態、照会時刻と入手済みの結果の要約が含まれる。現状では呼び出し側で各回の JSON を保存する。今後は複数の依頼の履歴をたどり、接続断、ログ未反映、ワーカーでの失敗を区別できるようにする。署名付き URL、ノートブックのコード、認証情報は共有ログに残さない。長時間待ちが起きても勝手に再送や取り消しを行わない。

これらの権限制御や予算制限は今後の提案で、現在のブリッジには導入していない。ホスト再起動、台帳の紛失からの復旧、全公式ツールの動作は今回の検証範囲外。

### 役割に応じたツール選択の例

| 役割 | 必要なツール | 判断基準 |
| --- | --- | --- |
| 進捗確認・回収 | `local_batch_lookup`、`local_kernel_status`、`local_kernel_logs`、`local_kernel_result` | 実行 ID を引き継ぎ、同じ版のログと出力を照合する。照会失敗時は読み取りだけを再試行する。 |
| モデル選定 | `local_model_catalog`。旧版の確認には `list_model_variation_versions` | 公開元、版、必要なファイル、利用条件、サイズを確認する。 |
| 実験の投入 | 進捗確認・回収の4個と `get_accelerator_quota`、`local_batch_submit` | 計算枠、非公開設定、実行時間、コードを確認し、投入前に一意の ID と依頼を保存する。 |
| 対話で実機を確認して実行 | `get_accelerator_quota`、`create_notebook_session`、`local_sessions_list`、`local_session_recover`、`cancel_notebook_session` | 信頼できる Jupyter クライアントから実行し、カーネル削除とセッションのキャンセルまで担当する。[対話の実測と手順](glimmer-t4.md) |

これはクライアントで扱うツールを選ぶための例。サーバー側の権限制御を必要とする場合、ホストに直接接続できる端末やシェルを含めて経路ごとに制限を確認する。

### ツール説明を使うときの注意

ローカルツールの引数は直接渡し、公式ツールは `request` に入れる。
0.3.8 以降は両方の実行経路を `local_batch_submit` と `create_notebook_session` の
`description` に明示した。12月26日、同じ87ツールを検出した Codex 接続でも
17件の説明に差があり、旧スキーマでは `include_result` が省略された。
`result_requested` と `next_read` を確認する。最新の説明はこのホストの
`tools/list` からも読める。0.3.9 では対話の作成処理でも `next` を返し、
待機中は秘密情報を含まない `next_read` を返す。取得結果に
`operation_error` がある場合やキャンセルを依頼済みの場合は接続しない。

## 計算資源の選び方

0.2.4 では接続時の共通説明と `tools/list` に次の判断基準を追加した。公式の5ツールには元の文の後に `[Kaggle MCP bridge]` を付けて補足した。ブリッジ独自の5ツールと機種・実行時間の引数にも説明を加えた。機種の自動切り替え、再投入、キャンセルは行わない。

| 判断する場面 | エージェントが確認すること |
| --- | --- |
| CPU で処理できる検証や集計 | `local_batch_submit` の `machine_shape` を文字列 `"None"` にする。GPU・TPU の週枠を消費しない。 |
| GPU・TPU が必要 | 利用者の機種指定を優先する。CUDA は `NvidiaTeslaT4`、TPU 対応の JAX/XLA などは `TpuV5E8` が候補。どちらでも動き開始を急ぐ場合は T4 を優先候補とする。 |
| アクセラレーター投入前 | `get_accelerator_quota` で使用・予約・上限・更新時刻を確認する。同時実行枠やワーカーの空きは別に考える。 |
| 応答不明・キュー待ち | `local_batch_lookup` で実行 ID を照会し、`local_kernel_status` で同じ版を間隔を広げて確認する。待ち時間だけを理由に別の依頼を投入しない。 |
| 完了後 | `local_kernel_result` の `report.success` に加え、意図したデバイスでの計算と出力を照合する。 |

接続側の更新確認には、ツール数に加えて `get_accelerator_quota` の補足と `machine_shape` の選択基準を確認する。[更新手順](experiments.md#refreshing-the-codex-app-catalog)を参照。

0.2.4 を agy で試したところ、一覧をまとめて表示する途中で説明が省略された。機種選択とキュー待ち中の復旧手順は読み取れたが、引数欄の CPU 数とメモリは見落とした。0.2.5 では CPU の測定値と制限を共通説明、残枠照会、バッチ投入の各説明から読めるようにした。クライアント側でも必要なツールと引数に絞って表示するのが望ましい。

0.2.5 の最終候補で agy に説明を読み直してもらい、CPU・T4・TPU の選択、待機中と応答消失時の対応、実行結果の検証、対話セッションの復旧を含む7場面で期待した判断を確認した。この試験では新しいジョブを実行していない。

### CPU 単独で利用できる範囲

[Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) の CPU 環境は4コア、メモリ30 GB、1セッション最長12時間。GPU や TPU を選ばず無料で実行できる。`local_batch_submit` では `machine_shape` に文字列 `"None"` を指定する。今回の CPU 計測3件の前後で GPU・TPU 使用量の増加はなかった。公式資料とこのアカウントの `get_accelerator_quota` では CPU の週上限は確認できず、無制限とは仮定しない。

| 対象 | 確認できたこと |
| --- | --- |
| 最初の CPU 6件 | 同一の CPU 用イメージ、GPU と TPU はともに無効。最初の1件は x86_64 を記録。機種、周波数、CPU 数、メモリ上限を当時の各ジョブから復元できなかった。PyTorch の2スレッドは実験側の指定。 |
| 同じイメージで後から測った CPU 3件 | 3件とも cgroup の上限は 32,212,254,720 バイト（30 GiB）、CPU 時間は4個分。OS は論理 CPU 4個を利用可能とし、仮想マシン内では2コア×2スレッド。x86_64、Intel Xeon @ 2.20 GHz、表示値は計算前後とも 2,199.998 MHz。 |
| 同意後のモデル3件を同時に確認した CPU 1件 | 先の3件と同じく、実行時に x86_64、Intel Xeon @ 2.20 GHz、論理 CPU 4個、CPU 時間は4個分、メモリ上限30 GiB と記録。 |

ゲストの CPUID は family 6、model 79（0x4F）で、[Intel の対応表](https://github.com/intel/perfmon/blob/main/mapfile.csv)では Broadwell 系に当たる。物理ホストの型番や持続クロックは不明。メモリは OS の総量と cgroup 上限を分けて記録する。後続の実験では[依頼作成の手順](experiments.md#prepare-a-private-request-offline)を使うと、各モデルの実行内で測った値を `result.json` の `cpu_profile` に残せる。

### T4 の混合精度

[Turing の Tensor Core](https://docs.nvidia.com/cuda/archive/13.0.0/turing-tuning-guide/index.html)
は FP16 入力の行列積に FP32 または FP16 の累積を使える。一般的な選択は
FP16 と FP32 の組み合わせ。[PyTorch AMP](https://docs.pytorch.org/docs/2.11/amp.html) では
`torch.autocast("cuda", dtype=torch.float16)` で対象演算を選択できる。
[T4 の対応表](https://docs.nvidia.com/deeplearning/tensorrt/pdf/TensorRT-Support-Matrix-Guide.pdf#page=6)
も参照する。BF16、TF32、FP8 のネイティブ演算を前提にしない。
INT8、INT4 の整数行列積と INT32 の累積も利用できるが、GGUF の Q4_K_M は
重みの保存形式である。実際のカーネルや累積精度は実装次第で変わる。

### T4 と TPU v5e-8 の待ち時間

同じ E5 の実験で T4 は12月20日23:48:17 UTC に受付、約3秒後にスクリプトが開始した。7秒後の23:48:24 UTC に受け付けた TPU は6時間19分後も `QUEUED` だった。12月26日に再照合したところ、[約30時間37分後に開始し、51秒で処理を終えていた](accelerator-runs-ja.md)。T4 全4件の受付記録とスクリプト開始の時刻差は約2.7～3.4秒。ホストと実行環境の時計差や環境準備を含み得る。TPU への実行時間の要求値300秒はキュー待ちを制限しなかった。

この観測では早く始めたい小規模な実験は T4 が有利だった。[2025年9月の Kaggle スタッフの説明](https://www.kaggle.com/discussions/product-announcements/607202#3288685)でも当時は TPU の方に待ちが生じやすかった。[2026年12月9日の案内](https://www.kaggle.com/discussions/product-feedback/766456)ではサービス全体の需要増と容量不足が報告されている。現在の機種別の割り当て確率は不明。依頼を増やす前に既存の版の状態を再照会する。

同じアカウントで12月9日12:50 UTC に `QUEUED` だった3件も、保存したコード・成果物と各版のログを照合した。T4 の2件は16:35と16:38、TPU は翌01:09に最初の処理を記録した。共通の照会からそれぞれ約3時間45分、3時間48分、12時間19分。TPU は12:05の受付から約13時間4分だった。異なる処理を実行した過去の例で、T4 の正確な受付時刻は不明。TPU のジョブは後に `ERROR` となり、推論成功は確認できなかった。

待機中は `check_run.py` の `timing.seconds_at_queued_observation` で受付から照会までの経過時間、出力回収後は `timing.seconds_to_script_start` で受付からスクリプト開始までの時刻差を確認できる。受付台帳がない場合は `--kernel` と `--acknowledged-at` で保存済みの版と受付時刻を渡す。保存した送信予定時刻や Kaggle の `last_run_time` では代用しない。時刻の順序が逆なら所要時間は出さない。実際に10件で照合し、台帳がある8件はコードの SHA-256 も検証した。

過去の実験では12月8日に TPU を8デバイス検出し、JAX と PyTorch/XLA の両方で 2×3=6 を確認した。8台を使った並列計算やモデル推論の完了はこの診断から判断できない。12月7日の Gemma 4 実験でも TPU の事前計算に成功し、その後ジョブは `ERROR` で終了した。

## Kaggle Models の検索と同意確認

0.3.0 では [`local_model_catalog`](experiments.md#finding-and-attaching-kaggle-models) で必要なページだけを取得できる。検索、形式と版の選択、ファイルの確認を同じ読み取り専用ツールで行う。各行が独立した呼び出しの引数になる。

| 操作 | 引数 |
| --- | --- |
| 新着を参照 | `{"sort_by":"PublishTime","page_size":5}` |
| 公開元とキーワードで検索 | `{"owner":"qwen-lm","search":"Qwen","sort_by":"DownloadCount","page_size":4}` |
| 検索結果の `ref` から版を取得 | `{"model":"qwen-lm/qwen-3-embedding","page_size":6}` |
| 版を固定してアクセスとファイルを確認 | `{"model_source":"qwen-lm/qwen-3-embedding/transformers/0.6b/1","page_size":10}` |

ホスト上でシェルを使うエージェントは [読み取り専用の実行例](experiments.md#read-only-catalog-client) も利用できる。1回に1ページの JSON を返す。終了コードは取得成功が0、未同意が4、その他の失敗が2。

1回につき既定5件、最大10件。`has_more` が真なら同じ引数に `next_page_token` の値を `page_token` として渡す。次のページではなく先頭に戻った場合に備えて重複を調べる。検索結果には関連モデルも含まれる。公式の `list_model_variation_versions` では Transformers の 0.6b を指定しても先頭に GGUF の別の種類が並んだ。公開元・モデル・形式・種類を照合する。

12月21日の照会で `qwen-lm` の「Qwen」は28件、`google` の「Gemma」は24件、公開元を絞らない「multilingual-e5-small」は8件。Qwen 3 Embedding は Transformers と GGUF 各3種類で、Transformers の 0.6b 第1版には重みと辞書など8ファイル、計1,207,482,003バイトがあった。必要なメモリは格納サイズだけでは決まらない。

この60件から現在の版を含む参照を727種類取得した。形式は13種類。照会した119ページ中の最大は本文3,496文字。ChatGPT の更新後、`app/read` が87件でもスレッドでは旧86件だった時間がある。新規プロセスでの再確認では87件に揃い、新規スレッドで検索、種類と版の選定、ファイル照会、未同意の判定ができた。

agy は初回に3種類のアクセス結果を区別できた。SDK の属性名と引数エラーの修正に手間取り、6回の照会上限内に埋め込みモデルのサイズまで取得できなかった。Python MCP SDK 2.3.0 ではツール名を完全一致で選び、`tool.input_schema` を読む。並び順は大文字小文字を区別し、ダウンロード数なら `DownloadCount` を指定する。0.3.1 では引数エラーに修正箇所を示し、並び順には選択肢を添える。

2回目は読み取り用クライアントを指定し、意図的に誤った `downloads` から始めた。agy はエラーの候補を見て `DownloadCount` に修正し、計6回の照会で、Qwen 3 Embedding 0.6B の版、サイズ、同意要件と、照会可能・未同意・存在しない版の3通りを正しく判別した。独立に確認した各回の終了コードは順に 2、0、0、0、4、2。クライアントと説明の両方を変えたため、どちらがどれだけ寄与したかは分からない。

### 未同意を判別する

モデルの `agreement_required` はライセンス側の要件。`READY` でもアカウントごとのアクセス状態は `unchecked`。選んだ `model_source` でもう一度照会する。

| 結果 | エージェントの対応 |
| --- | --- |
| `access_status=files_listed` | 必要なファイルがあるか全ページを確認。実験時にはマウント先も検証する。 |
| `error_kind=model_consent_required` | Kaggle が未同意を明示。`model_url` と対象を利用者に示して停止する。利用者本人が内容を確認して同意を選んだ後、同じ版を再照会する。代理同意は行わない。 |
| `access_status=not_found` | 公開範囲と参照先、版を確認する。 |
| `denied`、`authentication_required`、`unknown` | 権限・認証・照会失敗を区別する。403、通信障害、空の応答から同意の有無は判断できない。 |

Gemma 3 は同意後も `agreement_required=true` のままでファイル照会に成功した。Llama 2 の PyTorch 13b 第1版は `READY` でも未同意と通知された。存在しない Gemma 3 の版を指定すると `model_not_found` になった。

新規 `local_batch_submit` は重複を除いた各モデルのファイル一覧を1件ずつ、全体で最長30秒照会する。失敗すると最初の該当入力を `model_source` と0始まりの `model_index` で示す。`stage=model_access_check` と `submitted=false` ならこの呼び出しでは保存前に停止し、新規の実行 ID を消費しない。解決後は他の依頼と重複しないことを確認して同じ ID を使用できる。既存の受付記録の再取得ではアクセス確認を繰り返さない。直接の `save_notebook` も認識できる版付きモデル参照を事前確認する。保存中に `terms_consent_required` が出た場合は対象が特定できず、版が作成された可能性があるため、保存状況を先に確認する。

### 同意後のファイルを実行環境から確認する

0.3.1 の `local_batch_submit` で次の3件を `model_sources` にまとめて渡した。非公開・インターネット無効、CPU、上限180秒、1回の実行で、Kaggle Models の一覧と実際のマウント先で全26ファイルのサイズが一致した。

| 版付き参照 | ファイル数 | サイズ合計（バイト） | 重みのテンソル数 |
| --- | ---: | ---: | ---: |
| `google/gemma-3/transformers/gemma-3-1b-it/1` | 8 | 2,039,043,400 | 340 |
| `qwen-lm/qwen2.5/transformers/0.5b/1` | 10 | 999,602,900 | 290 |
| `qwen-lm/qwen-3-embedding/transformers/0.6b/1` | 8 | 1,207,482,003 | 310 |

受付からスクリプト開始までの時刻差は約4秒、ワーカーでの処理は約1.15秒。設定ファイル、辞書の冒頭、重みのヘッダーを確認し、重みのデータ部から先頭・中央・末尾の各4 KiB を読んだ。重み全体の一致や推論の成否はこの検査の対象外。クラウドとホストの両経路で取得した実行結果は、実行 ID、版、バイト数、SHA-256 が一致した。

### 応答量を抑える

Qwen の先頭4件の本文は従来の経路で約49万文字だった。同じ条件で `local_model_catalog` は738文字、従来の `list_models` をブリッジ経由で呼ぶと783文字。文字数は課金トークン数と異なる。

新ツールの JSON 本文は最大8 KiB。公式モデル関連の読み取り7ツールも、ブリッジ経由では大きな応答を要約するか、上限を超えたことを示すエラーを返す。`fields_omitted=true` は説明文などを省いた印。ページ内の候補を黙って切り捨てない。MCP のテキストと構造化データに同じ内容が入る場合は一方だけを処理する。Kaggle からブリッジまでの通信量や、他のツールにはこの上限は適用されない。

## Kaggle Models を使った計測

[モデルのマウントと CPU 計測の例](../examples/model_mount.py)で `RUN_ID` を固有の値にし、`machine_shape` を文字列 `None`、外部通信を無効にする。`model_sources` には次の参照を配列で渡す。先頭のスラッシュや `/kaggle/input/models/` は付けない。

| 目的 | 設定 | 添付するモデル |
| --- | --- | --- |
| Qwen3 を推論し、Gemma 4 の一部も読む | `INFERENCE_MODEL = "qwen"` | `qwen-lm/qwen-3/transformers/0.6b/1` と `google/gemma-4/transformers/gemma-4-e2b-it/1` |
| Gemma 4 でテキスト推論を行う | `INFERENCE_MODEL = "gemma"` | `google/gemma-4/transformers/gemma-4-e2b-it/1` のみ |

[Kaggle Models](https://www.kaggle.com/docs/models) のファイルは実験環境の `/kaggle/input/models/<参照>` で利用できた。Kaggle の2件の CPU ジョブは外部通信を無効にし、Transformers の `local_files_only=True` を指定した。ホスト側では Hugging Face のファイル情報と小さな設定ファイルを参照し、重み本体は取得していない。実行上限の要求値は順に600秒と1,200秒。

| 測定項目 | [Qwen3-0.6B](https://www.kaggle.com/models/qwen-lm/qwen-3/Transformers/0.6b/1) | [Gemma 4 E2B IT](https://www.kaggle.com/models/google/gemma-4/Transformers/gemma-4-e2b-it/1) |
| --- | ---: | ---: |
| 重みのファイルサイズ（10進） | 1.50 GB | 10.25 GB |
| 受付記録とスクリプト開始の時刻差 | 約223秒 | 約4秒 |
| 重みヘッダー、3か所のサンプル、設定の確認 | 0.12秒 | 0.11秒 |
| ライブラリの読み込み | 37.33秒 | 31.09秒 |
| トークナイザーの準備と入力処理 | 0.93秒 | 3.94秒 |
| モデルの読み込み関数 | 9.00秒 | 4.92秒 |
| 最初の推論 | 4.71秒 | 29.03秒 |
| 同じ入力での2回目の推論 | 0.23秒 | 0.86秒 |
| 推論後のハッシュ計算 | 重み1ファイルで4.77秒 | 重みを含む7ファイルで77.61秒 |

- 各1ジョブ。CPU は PyTorch 2.11.0+cpu、2スレッド、BF16、Transformers 5.20.2。入力「日本の首都は」に対する次トークンの予測を2回行い、有限な出力と各モデル内での最大スコアのトークン ID 一致を確認した。この試験から文章生成の品質やモデル同士の速度の優劣は判断できない。
- 受付はホスト、スクリプト開始はワーカーで記録した。時計差、資源の割り当て、起動、マウントの内訳は不明。処理段階の秒数はワーカー内の単調時計で測った。キャッシュの状態は不明。ロードが完了しても初回推論で追加の読み取りや初期化が起こり得る。
- Qwen3 は先行した2モデル同時マウント版で測定した。後からスクリプトに Gemma の推論を追加した。Qwen3 の重みは [6130ef31](https://huggingface.co/Qwen/Qwen3-0.6B/tree/6130ef31402718485ca4d80a6234f70d9a4cf362) と一致。Gemma の7ファイルは [4742fe84](https://huggingface.co/google/gemma-4-E2B-it/tree/4742fe843cc01b9aed62122f6e0ddd13ea48b3d3) と一致。別のリビジョンでは辞書や会話テンプレートが変わり得る。
- 検証した Gemma 4 と Qwen3 はそのまま使えた。[Gemma 3 1B IT](https://www.kaggle.com/models/google/gemma-3/Transformers/gemma-3-1b-it/1) は `READY` と表示されても、利用条件未同意でファイルの照会が拒否された。利用者本人が [Kaggle の画面で同意](https://ai.google.dev/gemma/docs/setup?hl=ja) した後、同じ接続で重み（1,999,811,208 バイト）と辞書を含む8ファイルを確認できた。Gemma 3 の推論は今回の測定に含まない。

投入前に `local_model_catalog` の `model` と `model_source` でフレームワーク、版、利用条件、ファイル名とサイズを確認する。モデル名だけで同一の重みや辞書とみなさない。時間の見積もりには起動、初回推論、必要な整合性チェックのすべてを含める。
