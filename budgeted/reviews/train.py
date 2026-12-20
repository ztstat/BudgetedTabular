"""One epoch of causal LoRA SFT on the same 2,048 rows per seed. No test-based selection."""

import argparse
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from ..io import check, dump, fresh, read, sha
from .records import DESIGN, C, Grammar, base_dir, cell, manifest, sample, split, three


def environment():
    return {
        "python": sys.version,
        "libraries": {
            k: version(k)
            for k in (
                "torch",
                "transformers",
                "peft",
                "accelerate",
                "tokenizers",
                "safetensors",
                "numpy",
                "pyarrow",
                "pandas",
                "scikit-learn",
                "scipy",
                "huggingface-hub",
            )
        },
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "vram": torch.cuda.get_device_properties(0).total_memory,
        "bf16": torch.cuda.is_bf16_supported(),
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "design": sha(DESIGN),
    }


def model_from(base):
    check(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Requires a BF16 CUDA device"
    )
    return AutoModelForCausalLM.from_pretrained(
        str(base),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    ).to("cuda")


def tensors(batch, pad, device="cuda"):
    n = max(len(x) for x, _ in batch)
    x = [s + [pad] * (n - len(s)) for s, _ in batch]
    y = [l + [-100] * (n - len(l)) for _, l in batch]
    return torch.tensor(x, device=device), torch.tensor(y, device=device)


def fit(seed, dest, base, grammar, frame, validation):
    dest.mkdir()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = perf_counter()
    frame = frame.sample(frac=1, random_state=seed)
    samples = [grammar.encode(r) for r in frame.itertuples()]
    valid = [grammar.encode(r) for r in validation.itertuples()]
    net = model_from(base)
    model = get_peft_model(
        net,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=C["lora_r"],
            lora_alpha=C["alpha"],
            lora_dropout=C["dropout"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    # Keep the saved adapter portable, without a local path.
    model.peft_config["default"].base_model_name_or_path = C["base"]
    model.peft_config["default"].revision = C["commit"]
    trainable = [p for p in model.parameters() if p.requires_grad]
    check(all(p.dtype == torch.float32 for p in trainable), "Expected FP32 LoRA weights")
    opt = torch.optim.AdamW(trainable, lr=C["lr"], weight_decay=0.01)
    b = C["batch_train"]
    steps = len(samples) // b
    check(steps * b == len(samples), "Incomplete training batch")
    info = {
        "seed": seed,
        "rows": len(samples),
        "n3": len(three(frame)),
        "cell_n3": [len(cell(three(frame), i)) for i in range(4)],
        "steps": steps,
        "params": list(model.get_nb_trainable_parameters()),
        "supervised": sum(j != -100 for _, y in samples for j in y),
        "nonpad": sum(len(x) for x, _ in samples),
        "order": frame.row_id.tolist(),
        "dev_ids": validation.row_id.tolist(),
        "losses": [],
        "checkpoints": [],
    }
    torch.cuda.synchronize()
    start = perf_counter()
    info["setup_s"] = start - t0

    def loss(subset):
        ids, labels = tensors(subset, grammar.bos)
        # Causal mask makes right-pad positions invisible to earlier supervised targets.
        return model(input_ids=ids, labels=labels, use_cache=False).loss

    @torch.no_grad()
    def report(step):
        model.eval()
        tot, n = 0.0, 0
        for j in range(0, len(valid), b):
            part = valid[j : j + b]
            count = sum(t != -100 for _, y in part for t in y)
            tot += count * float(loss(part))
            n += count
        torch.cuda.synchronize()
        info["checkpoints"].append(
            {"step": step, "val_nll": tot / n, "targets": n, "elapsed_s": perf_counter() - start}
        )
        print(seed, info["checkpoints"][-1], flush=True)
        dump(dest / "training.json", info)
        model.train()

    report(0)
    for i in range(1, steps + 1):
        lr = C["lr"] * min(1.0, i / 12) * (1 - 0.7 * (i - 1) / steps)
        for p in opt.param_groups:
            p["lr"] = lr
        opt.zero_grad(set_to_none=True)
        z = loss(samples[(i - 1) * b : i * b])
        z.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        info["losses"].append([i, float(z.detach()), lr, float(norm)])
        if i in {64, 128, 192, steps}:
            report(i)
    info["peak_allocated"] = torch.cuda.max_memory_allocated()
    info["peak_reserved"] = torch.cuda.max_memory_reserved()
    model.save_pretrained(
        str(dest / "adapter"),
        save_embedding_layers=False,
        safe_serialization=True,
        is_main_process=True,
    )
    info["adapter_sha256"] = sha(dest / "adapter/adapter_model.safetensors")
    info["total_s"] = perf_counter() - t0
    dump(dest / "training.json", info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--one", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    check(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "Requires a local BF16 CUDA device",
    )
    base = base_dir(a.base)
    g = Grammar(base)
    parts = split(a.data)
    train = sample(parts["train"])
    val = three(parts["gate"]).sample(n=64, random_state=4127)
    fresh(a.out)
    dump(a.out / "environment.json", environment())
    dump(a.out / "split.json", manifest(parts))
    dump(a.out / "model_config.json", read(base / "config.json"))
    for seed in C["train_seeds"][: 1 if a.one else None]:
        fit(seed, a.out / str(seed), base, g, train, val)
