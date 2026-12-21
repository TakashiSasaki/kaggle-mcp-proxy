"""Offline Kaggle batch test for CUDA, TPU or a JAX CPU control."""

import hashlib
import json
import platform
import time
from importlib import metadata
from pathlib import Path

# Set both constants before submitting the script as a private notebook.
RUN_ID = "replace-with-unique-id"
TARGET = "NvidiaTeslaT4"
SOURCE = "dangkhoa2016/intfloat-multilingual-e5-small/transformers/default/1"
REFERENCE = "intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3"
HASHES = {
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}
TEXTS = [
    "query: 日本の首都はどこですか？",
    "query: How do bees make honey?",
    "query: 太陽の周りを回る赤い惑星は？",
    "passage: ミツバチは花の蜜を集め、巣の中で蜂蜜に変えます。",
    "passage: Mars is the red planet orbiting the Sun.",
    "passage: Tokyo is the capital of Japan.",
    "passage: The Pacific Ocean is the largest ocean on Earth.",
]
EXPECTED = [2, 0, 1]
# tokenizers 0.22.2, Tokenizer.from_file("tokenizer.json").encode(text).ids
# Fixed IDs let the TPU image run without installing tokenizer dependencies.
TOKENS = [
    [0, 41, 1294, 12, 6, 44554, 84206, 342, 55325, 60369, 32, 2],
    [0, 41, 1294, 12, 11249, 54, 186, 90, 3249, 80493, 32, 2],
    [0, 41, 1294, 12, 6, 63040, 154, 132524, 251, 2490, 2075, 36979, 2111, 128772, 7367, 342, 32, 2],
    [0, 46692, 12, 6, 17628, 22134, 18546, 14760, 342, 2603, 154, 66376, 144444, 37, 243638, 34451, 194362, 327, 105329, 5574, 30, 2],
    [0, 46692, 12, 23342, 83, 70, 4842, 23208, 103173, 214, 70, 7550, 5, 2],
    [0, 46692, 12, 71667, 83, 70, 10323, 111, 15758, 5, 2],
    [0, 46692, 12, 581, 109727, 55609, 83, 70, 142105, 77904, 98, 64883, 5, 2],
]


def now():
    return time.strftime("%FT%TZ", time.gmtime())


def check(value, message):
    if not value:
        raise ValueError(message)


def stage(report, label):
    report["stage"] = label
    print(now(), RUN_ID, label, flush=True)


def check_inputs(report):
    root = Path("/kaggle/input/models") / SOURCE
    if not root.is_dir():
        files = list(Path("/kaggle/input").rglob("model.safetensors"))
        check(len(files) == 1, "Expected one mounted E5 model")
        root = files[0].parent
    report["input"] = str(root)
    report["sha256"] = {}
    for name, expected in HASHES.items():
        with (root / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        report["sha256"][name] = actual
        check(actual == expected, f"Unexpected {name} hash")
    return root


def cuda(report):
    import torch

    check(torch.cuda.is_available(), "CUDA unavailable")
    report["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    report["cuda"] = torch.version.cuda
    device = torch.device("cuda:0")
    probe = torch.arange(1, 4, device=device, dtype=torch.float32)
    check(probe.dot(probe).item() == 14 and probe.is_cuda, "CUDA probe failed")
    stage(report, "verify_inputs")
    root = check_inputs(report)
    from tokenizers import Tokenizer
    from transformers import BertModel

    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    check([tok.encode(x).ids for x in TEXTS] == TOKENS, "Token IDs changed")
    stage(report, "load_cuda")
    model = BertModel.from_pretrained(
        root, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32
    ).eval().to(device)
    check(all(p.device == device for p in model.parameters()), "Model on wrong device")
    ids, mask = batch()
    ids = torch.tensor(ids, device=device)
    mask = torch.tensor(mask, device=device)
    stage(report, "inference_cuda")
    with torch.inference_mode():
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        emb = torch.nn.functional.normalize(pooled)
        scores = emb[:3] @ emb[3:].T
        torch.cuda.synchronize(device)
        check(hidden.is_cuda and scores.is_cuda, "Expected CUDA embeddings and scores")
        report.update(device=str(scores.device), embedding_shape=list(emb.shape))
        return scores.cpu().tolist()


def batch():
    n = max(map(len, TOKENS))
    return (
        [x + [1] * (n - len(x)) for x in TOKENS],
        [[1] * len(x) + [0] * (n - len(x)) for x in TOKENS],
    )


def jax_encoder(report, platform_name):
    import jax
    import jax.numpy as jnp
    import numpy as np

    # Request the specified backend. Missing TPU support must fail the probe.
    devices = jax.devices(platform_name)
    report["devices"] = [str(d) for d in devices]
    device = devices[0]
    report["device_kind"] = device.device_kind
    probe = jax.device_put(np.arange(1, 4, dtype=np.float32), device)
    check(device.platform == platform_name and float(probe @ probe) == 14, "JAX probe failed")
    stage(report, "verify_inputs")
    root = check_inputs(report)
    stage(report, "load_" + platform_name)
    # Read only the pinned FP32 tensors. No pickle or model-supplied Python.
    weights = {}
    with (root / "model.safetensors").open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        for name, info in header.items():
            if info.get("dtype") != "F32" or name.startswith("pooler."):
                continue
            start, end = info["data_offsets"]
            f.seek(8 + size + start)
            array = np.frombuffer(f.read(end - start), "<f4").reshape(info["shape"])
            weights[name] = jax.device_put(array, device)

    ids, mask = [jax.device_put(np.array(x, dtype=np.int32), device) for x in batch()]

    # BERT inference for this pinned 12-layer, 12-head E5 checkpoint only.
    def norm(x, name):
        centered = x - x.mean(-1, keepdims=True)
        var = (centered * centered).mean(-1, keepdims=True)
        y = centered * jax.lax.rsqrt(var + 1e-12)
        return y * weights[name + ".weight"] + weights[name + ".bias"]

    def dense(x, name):
        return x @ weights[name + ".weight"].T + weights[name + ".bias"]

    stage(report, "inference_" + platform_name)
    with jax.default_matmul_precision("highest"):
        x = weights["embeddings.word_embeddings.weight"][ids]
        x += weights["embeddings.token_type_embeddings.weight"][0]
        x += weights["embeddings.position_embeddings.weight"][:ids.shape[1]]
        x = norm(x, "embeddings.LayerNorm")
        for i in range(12):
            layer = f"encoder.layer.{i}."
            att = layer + "attention."
            q, k, v = [
                dense(x, att + "self." + key).reshape(*ids.shape, 12, 32).transpose(0, 2, 1, 3)
                for key in ("query", "key", "value")
            ]
            logits = (q @ k.swapaxes(-2, -1)) / (32 ** 0.5)
            probs = jax.nn.softmax(jnp.where(mask[:, None, None, :], logits, -1e9), axis=-1)
            ctx = (probs @ v).transpose(0, 2, 1, 3).reshape(x.shape)
            x = norm(x + dense(ctx, att + "output.dense"), att + "output.LayerNorm")
            mid = jax.nn.gelu(dense(x, layer + "intermediate.dense"), approximate=False)
            x = norm(x + dense(mid, layer + "output.dense"), layer + "output.LayerNorm")
        pooled = (x * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        emb = pooled / jnp.linalg.norm(pooled, axis=-1, keepdims=True)
        scores = (emb[:3] @ emb[3:].T).block_until_ready()
    check(emb.devices() == scores.devices() == {device}, "Unexpected JAX device placement")
    report.update(device=str(device), platform=device.platform, embedding_shape=list(emb.shape))
    return np.asarray(scores).tolist()


def evaluate(scores):
    import math

    check(len(scores) == 3 and all(len(r) == 4 for r in scores), "Wrong score shape")
    check(all(math.isfinite(x) and abs(x) <= 1.0001 for r in scores for x in r), "Invalid cosine")
    return [max(range(len(r)), key=r.__getitem__) for r in scores]


def main():
    report = dict(run_id=RUN_ID, target=TARGET, requested_source=SOURCE, reference=REFERENCE,
                  python=platform.python_version(), started=now(), success=False, versions={},
                  texts=TEXTS, expected=EXPECTED, dtype="float32")
    try:
        stage(report, "probe")
        check(RUN_ID != "replace-with-unique-id", "Set a unique run ID")
        for name in ("torch", "transformers", "tokenizers", "jax", "jaxlib", "libtpu", "numpy"):
            try:
                report["versions"][name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
        if TARGET == "NvidiaTeslaT4":
            scores = cuda(report)
        else:
            scores = jax_encoder(report, {"TpuV5E8": "tpu", "None": "cpu"}[TARGET])
        stage(report, "validate")
        top = evaluate(scores)
        report.update(scores=scores, top=top)
        check(report["embedding_shape"] == [7, 384] and top == EXPECTED, "Retrieval failed")
        report["success"] = True
        stage(report, "done")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {str(exc)[:320]}"
        print(now(), RUN_ID, report["stage"], report["error"], flush=True)
    report["finished"] = now()
    raw = (json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
    Path("/kaggle/working/result.json").write_bytes(raw)
    print("RESULT", RUN_ID, report["success"], hashlib.sha256(raw).hexdigest(), len(raw), flush=True)


if __name__ == "__main__":
    main()
