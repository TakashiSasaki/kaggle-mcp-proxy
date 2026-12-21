"""Measure access to Kaggle Models, CPU model loading and two text forward passes."""

import hashlib
import json
import os
import platform
import time
from contextlib import contextmanager
from pathlib import Path

RUN_ID = "replace-with-unique-id"
# "qwen" uses both mounts, with a sample-only check for Gemma.
# "gemma" needs only the Gemma mount and checks the full model.
INFERENCE_MODEL = "qwen"
QWEN = "qwen-lm/qwen-3/transformers/0.6b/1"
GEMMA = "google/gemma-4/transformers/gemma-4-e2b-it/1"
WEIGHTS = "model.safetensors"
QWEN_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
GEMMA_REFERENCE = "google/gemma-4-E2B-it@4742fe843cc01b9aed62122f6e0ddd13ea48b3d3"
GEMMA_HASHES = {
    "chat_template.jinja": "55572b8d3c8342044e25874c73fe5234b661fa0a57a57f6ef75b58e03d7d959a",
    "config.json": "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330",
    "generation_config.json": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
    "model.safetensors": "2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550",
    "processor_config.json": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "tokenizer_config.json": "97af7f9a43d9c26b4ae9558b39c2d6ffed60b9869f2cf2b9a5282b05c6dac67c",
}


def now():
    return time.strftime("%FT%TZ", time.gmtime())


@contextmanager
def timed(report, stage):
    report["stage"] = stage
    print(now(), RUN_ID, stage, flush=True)
    start = time.perf_counter()
    try:
        yield
    finally:
        report["seconds"][stage] = round(time.perf_counter() - start, 6)


def probe(root, expected_size):
    # Read the safetensors header and small samples. Do not interpret model code.
    path = root / WEIGHTS
    size = path.stat().st_size
    if size != expected_size:
        raise ValueError("Unexpected weight file size")
    sample = hashlib.sha256()
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 2 <= length <= min(16 << 20, size - 8 - 4096):
            raise ValueError("Invalid header length")
        header = json.loads(f.read(length))
        tensors = [v for k, v in header.items() if k != "__metadata__"]
        if not tensors or max(t["data_offsets"][1] for t in tensors) != size - 8 - length:
            raise ValueError("Incomplete safetensors file")
        for offset in (8 + length, (size + 8 + length - 4096) // 2, size - 4096):
            f.seek(offset)
            block = f.read(4096)
            if len(block) != 4096:
                raise ValueError("Short read")
            sample.update(block)
    return dict(path=str(root), weight_bytes=size, header_bytes=length, tensors=len(tensors),
                sample_bytes=3 * 4096, sample_sha256=sample.hexdigest(),
                tokenizer_bytes=(root / "tokenizer.json").stat().st_size,
                model_type=json.loads((root / "config.json").read_text())["model_type"])


def file_digest(path):
    sha = hashlib.sha256()
    count = 0
    with path.open("rb") as f:
        while block := f.read(8 << 20):
            sha.update(block)
            count += len(block)
            if count % (512 << 20) == 0:
                print(now(), RUN_ID, "hashed_bytes", count, flush=True)
    return sha.hexdigest()


def run(report):
    # Worker-side timers start after scheduling and input mounting.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    models = Path("/kaggle/input/models")
    if INFERENCE_MODEL not in {"qwen", "gemma"}:
        raise ValueError("Choose qwen or gemma for CPU inference")
    use_gemma = INFERENCE_MODEL == "gemma"
    root = models / (GEMMA if use_gemma else QWEN)
    if not use_gemma:
        with timed(report, "qwen_probe"):
            report["qwen"] = probe(root, 1503300328)
    with timed(report, "gemma_probe"):
        report["gemma"] = probe(models / GEMMA, 10246621918)
    with timed(report, "imports"):
        import torch
        import transformers
        from transformers import AutoTokenizer
        if use_gemma:
            from transformers import Gemma4ForConditionalGeneration as Loader
        else:
            from transformers import AutoModelForCausalLM as Loader
        torch.set_num_threads(2)
        report.update(torch=torch.__version__, transformers=transformers.__version__,
                      threads=torch.get_num_threads())
    with timed(report, "tokenizer"):
        tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        inputs = tok("日本の首都は", return_tensors="pt")
        report["input_ids"] = inputs["input_ids"][0].tolist()
    with timed(report, "model_load"):
        model = Loader.from_pretrained(root, local_files_only=True, trust_remote_code=False,
                                       use_safetensors=True, dtype="auto").eval()
        report.update(device=str(model.device), dtype=str(model.dtype), loader=type(model).__name__)
        if any(p.device.type != "cpu" for p in model.parameters()):
            raise ValueError("Expected CPU weights")
    # Loading may only map files. Touch the model with a real forward pass.
    ids = []
    with torch.inference_mode():
        for label in ("first_forward", "repeat_forward"):
            with timed(report, label):
                out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                            use_cache=False).logits[0, -1]
                if out.device.type != "cpu" or not torch.isfinite(out).all().item():
                    raise ValueError("Invalid logits")
                ids.append(out.argmax().item())
    report["next_token_ids"] = ids
    report["gemma_inference"] = use_gemma
    # Verify the full file after timing to avoid pre-warming it with a hash pass.
    if use_gemma:
        report["reference"] = GEMMA_REFERENCE
    expected = GEMMA_HASHES if use_gemma else {WEIGHTS: QWEN_SHA256}
    with timed(report, INFERENCE_MODEL + "_full_hash_after_forward"):
        report["sha256"] = {}
        for name in expected:
            report["sha256"][name] = file_digest(root / name)
        report[INFERENCE_MODEL]["weight_sha256"] = report["sha256"][WEIGHTS]
    if ids[0] != ids[1] or report["sha256"] != expected:
        raise ValueError("Inconsistent CPU prediction or unexpected files")
    report.update(stage="done", success=True)


def main():
    report = dict(run_id=RUN_ID, started=now(), python=platform.python_version(),
                  success=False, seconds={}, stage="setup", gemma_inference=False,
                  inference_model=INFERENCE_MODEL)
    try:
        if RUN_ID == "replace-with-unique-id":
            raise ValueError("Set a unique run ID")
        run(report)
    except Exception as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)[:240]
    report["finished"] = now()
    raw = (json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()
    Path("/kaggle/working/result.json").write_bytes(raw)
    print("RESULT", RUN_ID, report["success"], hashlib.sha256(raw).hexdigest(), len(raw), flush=True)


if __name__ == "__main__":
    main()
