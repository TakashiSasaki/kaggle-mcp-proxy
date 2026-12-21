"""Offline Japanese generation with optional E5 evidence. See docs/experiments.md."""

import hashlib
import json
import math
import platform
import time
from pathlib import Path

RUN_ID = "replace-with-unique-id"
MODEL_SIZE = "0.6B"
SOURCE = f"qwen-lm/qwen-3/transformers/{MODEL_SIZE.lower()}/1"
# These revisions include the chat templates shipped by the Kaggle mounts.
REVISIONS = {
    "0.6B": "6130ef31402718485ca4d80a6234f70d9a4cf362",
    "1.7B": "d3e258980a49b060055ea9038dad99d75923f7c4",
}
COMMON = {
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
FILES = {
    "0.6B": {
        "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
        "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
        "tokenizer_config.json": "bbc2c089e3bef8753f63348c10595767be8998bc6ca7c7ebcaada346d401fba8",
    },
    "1.7B": {
        "config.json": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
        "model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
        "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
        "model.safetensors.index.json": "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
        "tokenizer_config.json": "5a7303fcb1a27ede63134a2cbd61d5282c247ca6d769ce4746d4ffa124aedd63",
    },
}
PROMPT = "日本の首都はどこですか。地名だけを日本語で答えてください。"
LIMIT = 32
# For the paired test attach the E5 notebook output and set both fields.
E5_RUN_ID = ""
E5_SHA256 = ""


def now():
    return time.strftime("%FT%TZ", time.gmtime())


def stage(report, label):
    report["stage"] = label
    print(now(), RUN_ID, label, flush=True)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def evidence(report, directory):
    check(E5_RUN_ID and len(E5_SHA256) == 64, "Specify both E5_RUN_ID and E5_SHA256")
    candidates = list(directory.rglob("result.json"))
    check(len(candidates) == 1, "Expected one E5 result.json")
    path = candidates[0]
    with path.open("rb") as f:
        data = f.read(65537)
    check(len(data) <= 65536 and hashlib.sha256(data).hexdigest() == E5_SHA256, "E5 digest mismatch")
    source = json.loads(data)
    check(source["run_id"] == E5_RUN_ID and source["success"] is True, "Unexpected E5 run")
    check(source["texts"][0] == "query: 日本の首都はどこですか？", "Unexpected E5 question")
    passages = source["texts"][3:]
    scores = source["scores"][0]
    check(len(scores) == len(passages) == 4 and all(map(math.isfinite, scores)), "Bad E5 scores")
    best = max(range(len(scores)), key=scores.__getitem__)
    worst = min(range(len(scores)), key=scores.__getitem__)
    check(best != worst and source["top"][0] == best, "Inconsistent E5 ranking")
    report["e5"] = dict(run_id=E5_RUN_ID, sha256=E5_SHA256, path=str(path),
                        scores=scores, best=best, worst=worst)
    return {key: f"参考文：{passages[i].removeprefix('passage: ')}\n{PROMPT}"
            for key, i in (("lowest", worst), ("highest", best))}


def correct(answer):
    return answer.strip().rstrip("。") in {"東京", "東京都"}


def file_digest(path):
    # Reading a cold multi-GB Kaggle mount can take longer than inference.
    digest = hashlib.sha256()
    read = 0
    last = time.monotonic()
    with path.open("rb") as f:
        while data := f.read(8 << 20):
            digest.update(data)
            read += len(data)
            if time.monotonic() - last >= 15:
                print(now(), RUN_ID, "hashing", path.name, read, "bytes", flush=True)
                last = time.monotonic()
    return digest.hexdigest()


def verify_model(report, root, expected):
    report.update(input=str(root), sha256={})
    for name, target in expected.items():
        actual = file_digest(root / name)
        report["sha256"][name] = actual
        check(actual == target, f"Unexpected {name} hash")
    check({x.name for x in root.glob("*.safetensors")} ==
          {x for x in expected if x.endswith(".safetensors")}, "Unexpected weight files")
    check(not (root / "chat_template.jinja").exists(), "Unexpected chat template override")


def generate(report):
    check(RUN_ID != "replace-with-unique-id", "Set RUN_ID before submitting")
    report["weights_reference"] = f"Qwen/Qwen3-{MODEL_SIZE}@{REVISIONS[MODEL_SIZE]}"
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
        files = list(Path("/kaggle/input").rglob("tokenizer_config.json"))
        check(len(files) == 1, "Expected one Qwen model")
        root = files[0].parent
    verify_model(report, root, COMMON | FILES[MODEL_SIZE])
    prompts = {"baseline": PROMPT}
    if E5_RUN_ID or E5_SHA256:
        prompts.update(evidence(report, Path("/kaggle/input")))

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
    report["dtype"] = str(model.dtype)
    report["trials"] = {}
    for name, question in prompts.items():
        stage(report, "generate_" + name)
        trial = decode(torch, device, tokenizer, model, question)
        report["trials"][name] = trial
    report["generation_completed"] = True
    stage(report, "evaluate")
    report["evaluated_trial"] = "highest" if "highest" in prompts else "baseline"
    report.update(report["trials"][report["evaluated_trial"]])
    report["success"] = report["answer_correct"]


def decode(torch, device, tokenizer, model, question):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False
    )
    check("<think>\n\n</think>" in prompt, "Template did not close the thinking block")
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    count = inputs.input_ids.shape[1]
    torch.cuda.synchronize(device)
    t0 = time.monotonic()
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=LIMIT)
    torch.cuda.synchronize(device)
    elapsed = time.monotonic() - t0
    check(output.device == device and inputs.input_ids.device == device, "Expected CUDA tensors")
    generated = output[0, count:].tolist()
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    check(0 < len(generated) <= LIMIT and answer, "Missing or oversized decoded answer")
    return dict(rendered_prompt=prompt, input_tokens=count, generate_seconds=elapsed,
                device=str(output.device), output_tokens_including_special=len(generated),
                output_token_ids=generated, answer=answer, answer_correct=correct(answer),
                mentions_tokyo="東京" in answer)


def main():
    report = dict(run_id=RUN_ID, success=False, started=now(), python=platform.python_version(),
                  requested_source=SOURCE, model_size=MODEL_SIZE,
                  target="NvidiaTeslaT4", prompt=PROMPT, max_new_tokens=LIMIT, num_beams=1,
                  enable_thinking=False, do_sample=False, stage="start", generation_completed=False)
    try:
        generate(report)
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
