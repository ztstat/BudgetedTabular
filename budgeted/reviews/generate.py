"""Measure an atomic batch from scheduling through screening. Requires local BF16 CUDA."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from peft import PeftModel

from ..allocation import History, plan
from ..io import check, dump, fresh, read, sha
from .decode import Decoder, sync
from .records import DESIGN, C, Grammar, base_dir, manifest, sample, split
from .screen import Verifier
from .train import environment, model_from


def rollout(decoder, screen, arm, seed, pilot=None, *, limit=None, deadline=None):
    """Independent history per policy. Commit or drop a complete batch, even if it runs late."""
    check((limit is None) != (deadline is None), "Choose one stopping rule")
    history = History()
    accepted = set()
    trace = []
    candidates = []
    delivered = history
    start = sync()
    while limit is None or len(trace) < limit:
        before = perf_counter() - start
        if deadline is not None and before >= deadline:
            break
        batch = len(trace)
        rng = np.random.default_rng(seed + batch)
        torch.manual_seed(seed + batch)
        ask = plan(arm, history, pilot)
        ids = rng.permutation(np.repeat(np.arange(4), ask)).tolist()
        ready = sync() - start
        rows, timing = decoder.produce(arm[0], ids, rng)
        generated = sync() - start
        check(len(rows) == sum(ask), "Truncated batch")
        passed = screen.verify(rows, accepted).tolist()
        history = history.advance(ask, passed, broad=arm == "BP")
        for row in rows:
            row.update(batch=batch, synthetic=True)
        candidates.extend(rows)
        finish = sync() - start
        on_time = deadline is None or finish <= deadline
        trace.append(
            dict(
                batch=batch,
                seed=seed + batch,
                ask=ask,
                passed=passed,
                start_s=before,
                finish_s=finish,
                allocation_s=ready - before,
                screening_s=finish - generated,
                on_time=on_time,
                **timing,
            )
        )
        if not on_time:
            break
        delivered = history
    check(bool(trace), "No batches started")
    return {
        "batches": trace,
        "total_s": trace[-1]["finish_s"],
        "counts": delivered.passed,
        "requests": delivered.attempted,
        "N": sum(delivered.passed),
        "Q": delivered.balanced,
    }, candidates


def decoder_for(seed, fit, base, grammar, frame):
    folder = fit / str(seed)
    meta = read(folder / "training.json")
    check(
        meta["seed"] == seed
        and meta["order"] == frame.sample(frac=1, random_state=seed).row_id.tolist(),
        "Adapter trained on unexpected records or seed",
    )
    check(
        sha(folder / "adapter/adapter_model.safetensors") == meta["adapter_sha256"],
        "Adapter integrity failure",
    )
    model = PeftModel.from_pretrained(
        model_from(base), str(folder / "adapter"), local_files_only=True, is_trainable=False
    ).merge_and_unload()
    return Decoder(model, grammar, frame)


def run(args):
    start = perf_counter()
    torch.set_num_threads(2)
    base = base_dir(args.base)
    grammar = Grammar(base)
    parts = split(args.data)
    check(read(args.fit / "split.json") == manifest(parts), "Split changed")
    check(
        sha(DESIGN) == read(args.fit / "environment.json")["design"],
        "Training configuration changed",
    )
    train = sample(parts["train"])
    screen = Verifier(grammar, parts["gate"], train)
    out = fresh(args.out)
    metadata = {
        "mode": args.mode,
        "setup_s": perf_counter() - start,
        "environment": environment(),
        "stored_text": args.save_text,
        "calibration": {},
        "warm": {},
        "loads_s": {},
        "streams": [],
    }
    deadline = args.deadline
    for k, seed in enumerate(C["train_seeds"]):
        dest = fresh(out / str(seed))
        tick = sync()
        decoder = decoder_for(seed, args.fit, base, grammar, train)
        metadata.setdefault("adapters", {})[seed] = read(args.fit / str(seed) / "training.json")[
            "adapter_sha256"
        ]
        metadata["loads_s"][seed] = sync() - tick
        warm_seed = C["warm_seed"] + 1000 * k
        pilots = {}
        if args.mode != "sample":
            warm = {}
            for i, (arm, n) in enumerate(zip(("DU", "DU", "HU", "BP"), (1, 2, 2, 2))):
                log, _ = rollout(decoder, screen, arm, warm_seed + 10 * i, limit=n)
                warm["burn" if i == 0 else arm] = log
            metadata["warm"][seed] = warm
            if deadline is None:
                elapsed = [
                    b["finish_s"] - b["start_s"]
                    for a in ("DU", "HU", "BP")
                    for b in warm[a]["batches"]
                ]
                deadline = float(np.ceil(np.median(elapsed) * C["budget_median_factor"] * 10) / 10)
            metadata["deadline_s"] = deadline
            print(f"Fit {seed} | frozen delivery deadline {deadline:g} seconds", flush=True)
        metadata["calibration"][seed] = {}
        for i, family in enumerate("D" if args.mode == "sample" else "DH"):
            log, _ = rollout(
                decoder,
                screen,
                family + "U",
                C["calibration_seed"] + 1000 * k + 100 * i,
                limit=C["calibration_batches"],
            )
            pilots[family] = History(log["requests"], log["counts"])
            metadata["calibration"][seed][family] = log
        dump(out / "run.json", metadata)
        for j in range(3 * k, 3 * k + (3 if args.mode == "full" else 1)):
            decode = C["decode_seeds"][j]
            arms = C["arms"]
            offset = j % len(arms)
            for arm in ["DF"] if args.mode == "sample" else arms[offset:] + arms[:offset]:
                result, rows = rollout(
                    decoder,
                    screen,
                    arm,
                    decode * 100,
                    pilots.get(arm[0]),
                    limit=2 if args.mode == "sample" else None,
                    deadline=deadline,
                )
                stem = f"{decode}-{arm}"
                dump(dest / (stem + ".json"), result)
                if args.save_text:
                    with (dest / (stem + ".jsonl")).open("x", encoding="utf8") as stream:
                        for row in rows:
                            stream.write(json.dumps(row, allow_nan=False) + "\n")
                summary = {key: result[key] for key in ("Q", "N", "total_s", "counts")}
                metadata["streams"].append(dict(fit=seed, decode=decode, arm=arm, **summary))
                print(seed, stem, summary, flush=True)
                dump(out / "run.json", metadata)
        del decoder
        torch.cuda.empty_cache()
        if args.mode != "full":
            break
    metadata["wall_s"] = perf_counter() - start
    metadata["complete"] = True
    dump(out / "run.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "base", "fit", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["sample", "block", "full"],
        default="sample",
        help="Two DF batches, one eight-policy block, or the complete 72-stream comparison",
    )
    parser.add_argument("--deadline", type=float, help="Override warm-up rule in timed modes")
    parser.add_argument(
        "--save-text", action="store_true", help="Private local candidates for transfer evaluation"
    )
    args = parser.parse_args()
    if args.deadline is not None:
        check(args.mode != "sample" and 0 < args.deadline < np.inf, "Invalid timed run")
    run(args)
