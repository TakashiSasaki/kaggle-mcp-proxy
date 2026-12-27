# Kaggle observations from 2026-12-26 and 27 UTC

These are observations on one account. Check live quotas and capacity.
Receipt to script start includes any queue and environment setup. It does
not measure the exact allocation time.

| Workload | Observations |
| --- | --- |
| CPU only | 4 logical CPUs and about 30 GiB RAM observed. Up to 12 hours per session. Weekly CPU limit unknown. |
| GPU batches | 108,000 s weekly allowance shown. Two occupied batch slots blocked another save. One T4 interactive session could still start. E5 and Qwen batches took about 52 and 51 minutes to start, then 60 s each. |
| TPU v5 lite | 72,000 s weekly allowance shown. One TpuV5E8 batch accepted on Dec 20 took 30 h 37 min 11 s to start. Eight devices were visible. E5 used TPU_0 for a 51 s script, three correct retrievals out of three. Two Dec 26 interactive trials reached their client startup limits of 10 and 30 min without a worker. Both were cancelled. |
| TPU queue | The Dec 26 E5 batch was still QUEUED after 32 h 46 min when periodic observations ended on Dec 27. All 777 checks matched the same version. The receipt and status lacked a cancellation ID. Remote cancellation was unconfirmed at the 12:57 UTC check. |
| Muse Glimmer | Third-party 30B Q4_K_M GGUF, llama.cpp b13718, two Tesla T4s. Confirmed 53/53 layers offloaded and activity on both GPUs. Use log verbosity 4 with this build to capture placement. |
| Task sequence | One model load for six pre-staged tasks and one session file. Glimmer on T4 answered all seven correctly. Preparation took 407 s, the first request about 87 s and the next six about 4–5 s each. Qwen3-0.6B CPU FP32 with thinking disabled and 32 new tokens passed four of seven. The settings differ. |
| Glimmer batch | The same six pre-staged tasks on two T4s matched all six interactive answers and stop reasons. The script started 1 h 23 min 22 s after receipt and ran for 369 s. Preparation took 254 s, the first request 88 s and the next five a median 4.75 s. Both worker and host scored six correct. |
| Offline scoring | A CPU batch ran the same six pre-staged tasks with Qwen3-0.6B and no task key. It reported successful execution and zero graded answers. The host scored three of six correct. All six answers and stop reasons matched the interactive run. |
| Input integrity | Private TXT, CSV, JSON, JSONL and binary inputs worked, including an offline CPU run. A Jupyter Contents API PUT supplied the session file. The bridge created six files totaling 66,619 bytes in approximately 15 s. An identical replay after restart did not dispatch a second upload. |
| Git | Public clone, test, local commit and bundle verification succeeded. A separate 2 MiB push used a temporary bare repository inside Kaggle. That check exercised branch transfer without GitHub credentials. |

For methods and failure cases see the
[accelerator log](https://github.com/TakashiSasaki/kaggle-mcp-proxy/blob/main/docs/accelerator-runs-ja.md)
and [T4 report](https://github.com/TakashiSasaki/kaggle-mcp-proxy/blob/main/docs/glimmer-t4.md).
