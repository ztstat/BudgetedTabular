"""Run one model from verified local inputs, recording private evidence and aggregate counts."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch

from ...io import check, checked, read, sha
from ..generate import rollout
from ..records import C, Grammar
from ..screen import Verifier
from .fit import dataset, digest, release, reload_adapter, save, train
from .native import Direct, Native
from .protocol import PILOT, SCHEDULE, replay
from .sources import MODELS, verify


def check_trace(obj, screen, pilot, adapter):
    policy, seed = obj["policy"], obj["decode"]
    check(obj["adapter"] == adapter, "Wrong adapter for generation")
    log = obj["log"]
    history = replay(policy, seed, log["batches"], pilot)
    check(history.passed == tuple(log["counts"]) and history.attempted == tuple(log["requests"])
          and sum(history.passed) == log["N"] and history.balanced == log["Q"], "Trace mismatch")
    rows = obj["rows"]
    check(len(rows) == sum(history.attempted), "Missing candidates")
    seen = set()
    for j, batch in enumerate(log["batches"]):
        subset = rows[j * 32:(j + 1) * 32]
        rng = np.random.default_rng(batch["seed"])
        ids = rng.permutation(np.repeat(np.arange(4), batch["ask"])).tolist()
        for r, group in zip(subset, ids):
            check(r["batch"] == j and r["group"] == r["request"] == group and r["rating"] == 3
                  and (r["cls"] == 0 if group < 2 else 1 <= r["cls"] <= 4)
                  and 18 <= r["age"] <= 99, "Invalid Direct sample")
        before = [(r["ok"], r["flags"]) for r in subset]
        passed = screen.verify(subset, seen).tolist()
        check(before == [(r["ok"], r["flags"]) for r in subset]
              and passed == list(batch["passed"]), "Screen replay differs")
    return history


def export(path, key, meta, screen_id, traces):
    records = []
    for obj in traces:
        for row in obj["log"]["batches"]:
            entry = dict(model=key, policy=obj["policy"], decode=obj["decode"], batch=row["batch"],
                         seed=row["seed"], seconds=row["finish_s"] - row["start_s"],
                         adapter_sha256=meta["adapter_sha256"], screen_sha256=screen_id,
                         train_steps=meta["steps"], train_s=meta["train_s"],
                         peak_bytes=meta["train_peak_bytes"], trainable=meta["trainable"],
                         reloaded=int(meta["reload_verified"]))
            for field in ("ask", "passed"):
                entry.update({f"{field}{i}": v for i, v in enumerate(row[field])})
            records.append(entry)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def run(args):
    torch.set_num_threads(2)
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Native BF16 required")
    print("device", torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda,
          torch.cuda.is_bf16_supported(), flush=True)
    key, out, base = args.model, args.out, args.models / args.model
    out.mkdir(exist_ok=True, parents=True)
    lock = verify(key, base)
    if key == "q05":
        checked(base / "model.safetensors", C["weights_sha256"])
    reference = args.models / "q05"
    checked(reference / "tokenizer.json", C["tokenizer_sha256"])
    frame, gate, ordered = dataset(args.data)
    g = Native(base, key)
    screen = Verifier(Grammar(reference), gate, frame)
    clf = screen.clf
    screen_id = digest([clf[0].get_feature_names_out().tolist(), clf[0].idf_.tolist(),
                        clf[-1].coef_.tolist(), clf[-1].intercept_.tolist(), C["tokenizer_sha256"]])
    print(key, "input checks passed", lock, screen_id, flush=True)
    meta = train(key, base, out, g, ordered, lock, args.micro, args.checkpointing)
    release()
    torch.cuda.reset_peak_memory_stats()
    decoder = Direct(reload_adapter(base, out, meta, True), g)
    meta.update(reload_verified=True, screen_sha256=screen_id)
    save(out / "fit.json", meta)
    print(key, "adapter reloaded", meta["adapter_sha256"], flush=True)
    warm, _ = rollout(decoder, screen, "DU", C["warm_seed"], limit=1)
    save(out / ("warm-" + str(os.getpid()) + ".json"), warm)
    pilot, traces = None, []
    for seed, policy in SCHEDULE:
        path = out / f"{seed}-{policy}.json"
        if not path.exists():
            is_pilot = seed == PILOT
            log, rows = rollout(decoder, screen, "DU" if is_pilot else policy,
                                seed if is_pilot else 100 * seed,
                                pilot if policy in ("DS", "DF") else None,
                                limit=4 if is_pilot else 5)
            save(path, dict(policy=policy, decode=seed, adapter=meta["adapter_sha256"],
                            screen=screen_id, log=log, rows=rows))
        obj = read(path)
        check((obj["decode"], obj["policy"]) == (seed, policy) and obj["screen"] == screen_id,
              "Mismatched trajectory")
        hist = check_trace(obj, screen, pilot, meta["adapter_sha256"])
        if policy == "pilot":
            pilot = hist
        traces.append(obj)
        export(out / "progress.csv", key, meta, screen_id, traces)
        print(key, seed, policy, hist.passed, hist.balanced, obj["log"]["total_s"], flush=True)
        if len(traces) == 3:
            export(out / "first_pair.csv", key, meta, screen_id, traces)
    check(len(traces) == 10, "Missing trajectories")
    export(out / "batches.csv", key, meta, screen_id, traces)
    save(out / "verified.json", dict(key=key, fit=sha(out / "fit.json"),
         adapter=meta["adapter_sha256"], batches=sha(out / "batches.csv"),
         first_pair=sha(out / "first_pair.csv"), screen=screen_id,
         traces={f"{s}-{p}": sha(out / f"{s}-{p}.json") for s, p in SCHEDULE},
         generation_peak_bytes=torch.cuda.max_memory_allocated(), online=1440, pilot=128))
    print(key, "verified", sha(out / "batches.csv"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    for arg in ("data", "models", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--micro", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--checkpointing", action="store_true")
    run(parser.parse_args())
