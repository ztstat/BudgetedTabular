"""A single, resumable BF16 fit. Checkpoints and adapters belong in a private directory."""

import gc
import hashlib
import json
import random
from time import perf_counter

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from ...io import check, dump, read, sha
from ..records import C, manifest, sample, split, three
from ..train import environment, model_from, tensors
from .sources import MODELS

SEED = 3911
ORDER = "cb1f9e3080c811b05d44f5cd2fa6097d1e37021c2c6c88a427d58438cef657c0"
SPLIT = "bde6c4b4dea8557ed12c92d2a77201c55c22031ffdd6fb1dc21af9271a3b6aac"
SAMPLE = "302a344b5ab7a56b4ab081ad95fac522eb1d5d0b043862b51fe3c77cac2caf6c"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    dump(tmp, obj)
    tmp.replace(path)


def dataset(data):
    parts = split(data)
    frame = sample(parts["train"])
    ordered = frame.sample(frac=1, random_state=SEED)
    check(digest(manifest(parts)) == SPLIT, "Product split changed")
    check(len(frame) == 2048 and len(three(frame)) == 675, "Unexpected training sample")
    check(digest(frame.row_id.tolist()) == SAMPLE, "Sample changed")
    check(digest(ordered.row_id.tolist()) == ORDER, "Training order changed")
    return frame, parts["gate"], ordered


def release():
    gc.collect()
    torch.cuda.empty_cache()


def initialize(base, key, checkpointing):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    net = model_from(base)
    check(net.config.model_type == {"q7": "qwen2", "q05": "qwen2", "m7": "mistral",
                                  "olmo": "olmo2"}[key], "Unexpected architecture")
    cfg = LoraConfig(task_type="CAUSAL_LM", r=C["lora_r"], lora_alpha=C["alpha"],
                     lora_dropout=C["dropout"], target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(net, cfg)
    cfg.base_model_name_or_path, cfg.revision = MODELS[key]
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    check(len(params) == 8 * net.config.num_hidden_layers, "Missing attention adapters")
    check(all(p.dtype == torch.float32 for p in params), "Expected FP32 adapters")
    return model.train(), params, torch.optim.AdamW(params, lr=C["lr"], weight_decay=0.01)


def adapter(model):
    return {k: v.detach().cpu().contiguous() for k, v in
            get_peft_model_state_dict(model, save_embedding_layers=False).items()}


def reload_adapter(base, out, meta, merge):
    path = out / "adapter"
    weights = path / "adapter_model.safetensors"
    check(sha(weights) == meta["adapter_sha256"], "Adapter digest mismatch")
    check(sha(path / "adapter_config.json") == meta["config_sha256"], "Adapter config changed")
    net = PeftModel.from_pretrained(model_from(base), str(path), local_files_only=True,
                                    is_trainable=False).eval()
    expected = load_file(str(weights))
    actual = adapter(net)
    check(expected.keys() == actual.keys() and all(torch.equal(actual[k], x)
          for k, x in expected.items()), "Reloaded parameters differ")
    return net.merge_and_unload().eval() if merge else net


def count(batch):
    return sum(token != -100 for _, labels in batch for token in labels[1:])


def update(batch, pad, model, opt, params, step, micro):
    lr = C["lr"] * min(1.0, step / 12) * (1 - 0.7 * (step - 1) / 256)
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    total, loss = count(batch), 0.
    for offset in range(0, len(batch), micro):
        chunk = batch[offset:offset + micro]
        x, y = tensors(chunk, pad)
        value = model(input_ids=x, labels=y, use_cache=False).loss * (count(chunk) / total)
        value.backward()
        loss += float(value.detach())
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    opt.step()
    return [step, loss, lr, float(norm)]


def optimize(key, base, out, g, examples, lock, micro, checkpointing, smoke):
    release()
    torch.cuda.reset_peak_memory_stats()
    model, params, opt = initialize(base, key, checkpointing)
    init = adapter(model)
    ident = dict(key=key, seed=SEED, snapshot=lock, order=ORDER, design=environment()["design"],
                 smoke=smoke, batch=8, micro=micro, checkpointing=checkpointing)
    trace = []
    cp = out / "latest.pt"
    elapsed, peak = 0., 0
    if cp.exists():
        state = torch.load(cp, map_location="cpu", weights_only=True)
        check(ident == state["identity"], "Refuse mismatched checkpoint")
        set_peft_model_state_dict(model, state["adapter"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        trace, elapsed, peak = state["trace"], state["seconds"], state["peak"]
        print(key, "resuming after", len(trace), flush=True)
        del state
    steps = 1 if smoke else 256
    torch.cuda.synchronize()
    start = perf_counter()
    for step in range(len(trace) + 1, steps + 1):
        subset = examples[:2] if smoke else examples[(step - 1) * 8:step * 8]
        trace.append(update(subset, g.bos, model, opt, params, step, micro))
        if step % 16 == 0 or step == steps:
            torch.cuda.synchronize()
            elapsed += perf_counter() - start
            peak = max(peak, torch.cuda.max_memory_allocated())
            print(key, "smoke" if smoke else "fit", step, trace[-1][1], elapsed, peak, flush=True)
            if not smoke:
                tmp = out / "pending.pt"
                torch.save(dict(identity=ident, adapter=adapter(model), optimizer=opt.state_dict(),
                                cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(),
                                trace=trace, seconds=elapsed, peak=peak), tmp)
                tmp.replace(cp)
            start = perf_counter()
    after = adapter(model)
    delta = sum(float((x - init[k]).square().sum()) for k, x in after.items()) ** 0.5
    check(delta > 0 and np.isfinite(delta), "Parameters did not change")
    model.save_pretrained(str(out / "adapter"), save_embedding_layers=False, safe_serialization=True)
    meta = dict(**ident, steps=len(trace), trainable=sum(x.numel() for x in params),
                supervised=count(examples[:2] if smoke else examples), rows=2 if smoke else len(examples),
                n3=None if smoke else 675, update_norm=delta, trace=trace, train_s=elapsed,
                train_peak_bytes=peak, environment=environment(),
                adapter_sha256=sha(out / "adapter/adapter_model.safetensors"),
                config_sha256=sha(out / "adapter/adapter_config.json"))
    save(out / "fit.json", meta)


def train(key, base, out, g, ordered, lock, micro, checkpointing):
    examples = [g.encode(row) for row in ordered.itertuples()]
    for smoke in (True, False):
        dest = out / "smoke" if smoke else out
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / "fit.json"
        if not path.exists():
            optimize(key, base, dest, g, examples, lock, micro, checkpointing, smoke)
        meta = read(path)
        check(meta["snapshot"] == lock and meta["order"] == ORDER and meta["key"] == key
              and meta["steps"] == (1 if smoke else 256) and meta["smoke"] == smoke
              and meta["seed"] == SEED and meta["update_norm"] > 0
              and meta["design"] == environment()["design"], "Fit identity mismatch")
        if smoke and not meta.get("reload_verified"):
            release()
            net = reload_adapter(base, dest, meta, False)
            with torch.inference_mode():
                x, y = tensors(examples[:2], g.bos)
                z = net(input_ids=x, labels=y, use_cache=False).loss
                check(torch.isfinite(z).item(), "Non-finite smoke loss")
            meta.update(reload_verified=True, reload_loss=float(z))
            save(path, meta)
            print(key, "smoke reload passed", flush=True)
            del net, x, y, z
            release()
        if not smoke:
            return meta
