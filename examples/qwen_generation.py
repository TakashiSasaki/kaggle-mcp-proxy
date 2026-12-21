"""Single, offline Japanese generation test. See docs/experiments.md."""

import hashlib
import json
import platform
import time
from pathlib import Path

RUN_ID = "replace-with-unique-id"
SOURCE = "qwen-lm/qwen-3/transformers/0.6b/1"
WEIGHTS_REFERENCE = "Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHTS_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
PROMPT = "日本の首都はどこですか。地名だけを日本語で答えてください。"
LIMIT = 32


def now():
    return time.strftime("%FT%TZ", time.gmtime())


def stage(report, label):
    report["stage"] = label
    print(now(), RUN_ID, label, flush=True)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def generate(report):
    check(RUN_ID != "replace-with-unique-id", "Set RUN_ID before submitting")
    stage(report, "probe")
    import torch

    report.update(torch=torch.__version__, cuda=torch.version.cuda)
    check(torch.cuda.is_available(), "CUDA unavailable")
    device = torch.device("cuda:0")
    report["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    v = torch.arange(1, 4, device=device, dtype=torch.float32)
    check(float(v @ v) == 14 and v.is_cuda, "CUDA probe failed")

    stage(report, "verify_inputs")
    root = Path("/kaggle/input/models") / SOURCE
    if not root.is_dir():
        files = list(Path("/kaggle/input").rglob("model.safetensors"))
        check(len(files) == 1, "Expected one Qwen model")
        root = files[0].parent
    report.update(input=str(root), sha256={})
    for name in ("model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "config.json", "generation_config.json", "merges.txt", "vocab.json"):
        with (root / name).open("rb") as f:
            report["sha256"][name] = hashlib.file_digest(f, "sha256").hexdigest()
    check(report["sha256"]["model.safetensors"] == WEIGHTS_SHA256, "Unexpected weights")

    stage(report, "load_cuda")
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    report["transformers"] = transformers.__version__
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        dtype=torch.float16
    ).eval().to(device)
    report["parameter_devices"] = sorted({str(p.device) for p in model.parameters()})
    check(report["parameter_devices"] == [str(device)], "Unexpected model placement")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False
    )
    check("<think>\n\n</think>" in prompt, "Template did not close the thinking block")
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    count = inputs.input_ids.shape[1]
    report.update(rendered_prompt=prompt, input_tokens=count, dtype=str(model.dtype))
    stage(report, "generate")
    torch.cuda.synchronize(device)
    t0 = time.monotonic()
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=LIMIT)
    torch.cuda.synchronize(device)
    report["generate_seconds"] = time.monotonic() - t0
    check(output.device == device and inputs.input_ids.device == device, "Expected CUDA tensors")
    generated = output[0, count:].tolist()
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    report.update(device=str(output.device), output_tokens_including_special=len(generated),
                  output_token_ids=generated, answer=answer, contains_tokyo="東京" in answer)
    check(0 < len(generated) <= LIMIT and answer, "Missing or oversized decoded answer")
    check(report["contains_tokyo"], "Answer did not contain 東京")


def main():
    report = dict(run_id=RUN_ID, success=False, started=now(), python=platform.python_version(),
                  requested_source=SOURCE, weights_reference=WEIGHTS_REFERENCE,
                  target="NvidiaTeslaT4", prompt=PROMPT, max_new_tokens=LIMIT, num_beams=1,
                  enable_thinking=False, do_sample=False, stage="start")
    try:
        generate(report)
        report["success"] = True
        stage(report, "done")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {str(exc)[:320]}"
        print(now(), RUN_ID, report["stage"], report["error"], flush=True)
    report["finished"] = now()
    data = (json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
    Path("/kaggle/working/result.json").write_bytes(data)
    print("RESULT", RUN_ID, report["success"], hashlib.sha256(data).hexdigest(), len(data), flush=True)


if __name__ == "__main__":
    main()
