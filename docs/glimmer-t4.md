# Muse Glimmer 30B を Kaggle の T4 で動かす

2026年12月26日 UTC、このホストの Kaggle MCP と対話セッションの Jupyter で
テキスト生成を確認した。無料の GPU 週枠の表示は 108,000 秒だった。
実験時点で GPU バッチ2件が待機していた。

## 実行経路を選ぶ

| 状況 | 操作 |
| --- | --- |
| 無人実行、保存版と成果物を後から照合したい | `prepare_request.py glimmer-t4` の JSON を `local_batch_submit` に1回渡す。版を固定して追跡する |
| 既存の非公開スクリプトにモデルがあり、信頼できるクライアントから直ちにコードを実行できる | [対話実行例](../examples/run_interactive.py)でセッションを作成し、結果を回収して終了する |
| 保存時にエラーや切断が発生した | 同じ ID の `local_batch_lookup`、対象版のメタデータと状態を照合する。重複を排除できるまで再投入しない |
| 計算枠を確認したい | `get_accelerator_quota` に `{"request":{}}` を渡す。使用・予約・上限・更新時刻を確認し、終了後にも読み直す |

GPU バッチの保存を04:18と04:21に試みた。初回の応答は一般的な保存エラーだった。
正確な参照で版を照合してから、エラーを分類できるようにしたプロキシで再検証した。
2回目は `batch_gpu_session_limit` と上限2件を確認した。いずれも保存版の応答がなく、
版指定の照会、CLI メタデータ、本人の一覧にも該当するジョブは見つからなかった。
一覧1ページだけでは存在を否定できない。Glimmer のバッチ版は実行を確認していない。

## 対話セッションでの再現

[モデル入力](https://www.kaggle.com/models/dangkhoa2016/bartowski-muse-glimmer-30b-gguf/gguf/q4-k-m/1)
を1件だけ設定した、自分の非公開 Python スクリプトを指定する。
使用したのは CPU 実験が完了した既存スクリプトで、保存済みコードを変更せず、
対話セッションに `machineShapeNullable=NvidiaTeslaT4` と
`enableInternetNullable=true` を指定した。常に実機とファイルを確認する。

```sh
# NOTEBOOK は owner/slug。RUN_DIR は手元の非公開ディレクトリ。RUN_ID は毎回固有。
uv run examples/run_interactive.py glimmer-t4 --notebook "$NOTEBOOK" \
  --run-id "$RUN_ID" --output "$RUN_DIR" --startup-seconds 600
```

これは GPU 時間を消費し得る。MCP の接続先はこのホストのループバック。
テンプレートから作ったコードだけを送る。バッチの同じ ID と、既存の出力先の
重複を検査する。他の ID のジョブや別の保存先については事前に確認する。
セッション作成時の待機上限とコード実行の待機上限（Glimmer は1,500秒）を
分けている。各通信の時間は加わり得る。バッチの実行上限とは別のクライアント設定である。

1. 使用するアカウント、モデルの版、残枠と実行予定のスクリプトを確認する。
   `create_notebook_session` の作成操作と `metadata.kernelSessionId` を照合する。
2. `local_sessions_list` の操作名、セッション ID、ノートブックが一致する
   `record_id` を `local_session_recover` に渡す。作成処理にエラーがある場合や
   `local_state=cancellation_requested` のときは接続しない。接続情報を取得するのは
   信頼できるクライアント内に限る。URL のパス、トークン、署名付きリンクを表示・保存しない。
3. HTTPS で Jupyter カーネルを作り、WebSocket でコードを実行する。
   `/kaggle/working/result.json` を回収し、実行 ID、真偽値、SHA-256、バイト数を
   同じワーカーの RESULT 行と照合する。これは整合性の検査である。
   内容は信頼せず、デバイス、層の配置、回答と終了理由を個別に点検する。
4. 自分が作成した Jupyter カーネルを削除し、検証した数値 ID で
   `cancel_notebook_session` を呼ぶ。セッション作成操作の `done` は終了後も
   true になり得る。キャンセル受付と使用量の確定は区別する。
5. `$RUN_DIR/$RUN_ID/` の `request.json`、`events.jsonl`、`result.json` を
   非公開で保管する。終了値0は照合とワーカーの判定が合格、1は照合済みの判定が
   不合格、2は実行または終了処理が未確認。強制終了や切断時には台帳と手元の
   記録を照合して後処理する。識別子を推測して別のセッションを止めない。

## 初回の測定

| 項目 | 観測 |
| --- | --- |
| セッションの受付 | 04:23:00.834 UTC |
| T4 2台とモデル1ファイルを確認 | 04:23:18.069 UTC、受付から約17.2秒 |
| 実機 | Tesla T4 2台、各15,360 MiB、Compute Capability 7.5、ドライバー 580.178.04 |
| ホスト | Intel Xeon 2.00 GHz、4論理 CPU、cgroup 上限30 GiB、Python 3.13.16 |
| モデル | Muse-Glimmer-30B-Q4_K_M.gguf、17,306,324,000 バイト |
| 一時ディスクへのコピー | 390.30秒、8スレッド、8 MiB 単位 |
| スクリプト開始からサーバー準備完了 | 629.05秒、ダウンロード・コピー・ハッシュ照合を含む |
| 開始から終了 | 04:23:18 ～ 04:35:21 UTC、約723秒 |
| GPU 0 / 1 | 生成中に各363点。最大メモリ使用量 7,947 / 8,471 MiB、最大使用率 57 / 61% |
| 後処理 | カーネル削除 HTTP 204、04:35:22 にキャンセル受付。直後の GPU 使用時間 727.127秒 |

`nvidia-smi` は250ミリ秒間隔で採取した。別カーネルからの単発確認でも
生成中に使用率41%と59%を観測し、その確認用カーネルも削除した。
これらは GPU 全体の値であり、プロセス別の測定ではない。

| 質問 | 最終回答 | 停止理由 | プロンプト処理 | 生成 | 生成トークン数 | 生成速度 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 日本の首都 | 東京 | stop | 68.095秒 | 20.117秒 | 59 | 2.88 tok/s |
| 17 + 25 | 42 | stop | 0.341秒 | 3.075秒 | 41 | 13.01 tok/s |

コンテキスト1,024、同時実行1、CPU スレッド4、温度0、推論強度 low、
推論予算48、各最大96トークン。生成数には回答以外のトークンを含む。
ウォームアップ無効。2問目はプロンプト49トークンをキャッシュから再利用した。
[CPU での直接読み込み](glimmer-cpu.md)では準備171.79秒、生成は約1.04 tok/s、
全体316.83秒だった。今回の2問だけでは T4 の準備に要した時間が大きい。
両者でワーカー、読み込み方法、ハッシュ照合の有無が異なる。

### 検証の経緯

初回は `generation_completed=true`、`answers_correct=true` だった。
`-ngl all --split-mode layer --tensor-split 1,1 --device CUDA0,CUDA1` を要求し、
両 GPU の活動を観測したが、層数とモデルバッファーのログを取得できなかった。
初版の `gpu_activity` は活動と配置をまとめて判定したため false になり、
`success=false` も元データのまま残した。
結果の SHA-256 は `a73337d60bb814070e424345082dfc72ec69c8f31aa132f0131905b6cd4891a7`。

[llama.cpp b13718](https://github.com/ggml-org/llama.cpp/releases/tag/b13718) の
[配置ログ](https://github.com/ggml-org/llama.cpp/blob/b13718/src/llama-model.cpp#L2065-L2085)は
[ログ処理](https://github.com/ggml-org/llama.cpp/blob/b13718/common/log.cpp#L514-L521)で
trace に対応する。[修正版](../examples/glimmer_cpu.py)は `--log-verbosity 4` を指定し、
`gpu_activity` と `gpu_placement_verified` を分ける。
2台の場合は両方の活動、両方のモデルバッファー、全層のオフロードを要求する。
初回はコピー後のファイルを読み返した。修正版ではコピー中の入力を順にハッシュする。
参照する [GGUF の固定版](https://huggingface.co/bartowski/Muse-Glimmer-30B-GGUF/blob/01e1b7c30e19e1823ee9a73dec51d12f59ec4857/Muse-Glimmer-30B-Q4_K_M.gguf)の
SHA-256 は `0d3fc85f61d10fdc84072f0bba6005d61c1ac5605a2627b0fd5ea4ff8194c384`。
CUDA 12.8 用の実行ファイルとライブラリ2アーカイブも個別にハッシュ照合する。

04:39:14 に受理された2回目は、当初の接続待ち上限240秒に達し、コード実行前に
キャンセルした。待機中の GPU `time_used` は 727.127秒から919.266秒に増え、
キャンセル受付後には727.127秒に戻った。途中の表示のみで最終消費を推定しない。
