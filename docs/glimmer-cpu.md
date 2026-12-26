# Text generation on Kaggle CPU workers

The private runs on 2026-12-26 used the local Kaggle MCP proxy. GPU and TPU
used and reserved time were zero before and after the direct-load run.
A CPU slot and available memory can vary by session.

## Reproduce a short run

Prepare the request in a private directory and use a fresh run ID.

```sh
python3 -B examples/prepare_request.py glimmer-cpu --owner "$OWNER" \
  --run-id "$RUN_ID" --output "$RUN_DIR/request.json"
```

Submit this JSON object once to `local_batch_submit`. The requested runtime
is 1,500 seconds. The worker needs internet for the digest-pinned llama.cpp
b13718 release. It reads the text GGUF from
`dangkhoa2016/bartowski-muse-glimmer-30b-gguf/gguf/q4-k-m/1`. It checks
the file size, not the identity of the weights. No vision encoder or draft
model is loaded. The template writes the report to
`/kaggle/working/result.json` and logs its digest. See the
[verification procedure](experiments.md#submitting-and-checking-a-run).

## Observations

The initial probe used a removed llama.cpp option, `--no-mmap`.
Kaggle reported COMPLETE even though the report recorded a startup
failure. One corrected run used `--load-mode none`, four CPU threads,
zero GPU layers, one slot, 1,024 context tokens, temperature zero,
low reasoning strength, a reasoning budget of 48 and a maximum of
96 generated tokens per question. This was a text-only smoke test.

| Measurement | Direct load |
| --- | ---: |
| Worker memory reported by psutil | 33,658,028,032 bytes |
| Server RSS when ready | 17,498,497,024 bytes |
| Time from script timer start to server ready | 171.79 s |
| First request, including prompt processing | 94.82 s |
| Second request, including prompt processing | 50.22 s |
| Total on worker | 316.83 s |

The first answer was 東京 and the second was 42. The server counted 59
and 41 generated tokens including non-answer tokens. Decode throughput
was about 1.04 tokens/s on both requests. The second reused 49 cached
prompt tokens. About 17 minutes passed between submission and observing
completion. The excess over worker time cannot be assigned to queueing
or any other single cause from these observations.

A separate offline CPU run used `qwen-lm/qwen-3/transformers/0.6b/1`,
Transformers 5.20.2, PyTorch 2.11.0+cpu, float32, four threads, greedy
generation, thinking disabled and a 32-token limit. The same questions
produced 京都 and `17 + 25 = 42.` in a total of 38.79 seconds including
setup. The first answer was wrong and the second broke the number-only
instruction. The original probes checked generation. The reusable
Glimmer template also grades final answers and stop reasons. These two
questions do not establish comparative model quality.

## Temporary copy comparison

A second successful run staged the same model in a worker temporary
directory in 8 MiB blocks with eight readers, then used memory mapping.
The script ran from 04:05:28 to 04:11:08 UTC on 2026-12-26 (340 s).
Acknowledgement was at 03:56:25 UTC. The measured CPU was an x86-64
Intel Xeon at 2.20 GHz with four logical CPUs, two visible cores, a
four-CPU cgroup quota and a 30 GiB cgroup memory limit. Python was 3.13.18.

| Measurement | Temporary copy |
| --- | ---: |
| Copy time, included in readiness | 83.39 s |
| Time until ready | 192.50 s |
| Server RSS when ready | 21,821,034,496 bytes |
| Decode tokens/s for the two prompts | 1.018 and 1.021 |
| Final answers | 東京 and 42 |

Readiness took 20.71 seconds longer than the direct run. Prefer direct
loading as a starting point. There was only one successful run per method,
on separate workers. The direct run did not capture the CPU model. There
is no evidence here of a general speedup from parallel copying.
The staging probe used the temporary copy unconditionally. The template
now selects the path by workload name. Both use a single CPU llama-server
process and the same inference settings.
