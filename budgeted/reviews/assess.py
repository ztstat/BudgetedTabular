"""Audit fresh Qwen streams and, when requested, score matched synthetic sets on real products."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean

from ..allocation import ARMS, History, plan
from ..io import check, dump, read


def inspect_log(log, arm, cal, deadline, seed):
    h = History()
    last = 0.0
    trace = []
    for j, b in enumerate(log["batches"]):
        check(b["seed"] == seed + j and b["batch"] == j, "Batch seed/order mismatch")
        check(
            isfinite(b["finish_s"]) and last <= b["start_s"] < b["finish_s"], "Non-monotone stream"
        )
        check(deadline is None or b["start_s"] < deadline, "Started after deadline")
        check(tuple(b["ask"]) == plan(arm, h, cal), "Unexpected plan")
        last = b["finish_s"]
        check(b["on_time"] == (deadline is None or last <= deadline), "Deadline mismatch")
        next_state = h.advance(b["ask"], b["passed"], broad=arm == "BP")
        if b["on_time"]:
            h = next_state
        trace.append(next_state)
    check(trace and log["total_s"] == last, "Truncated clock")
    check(
        list(h.passed) == log["counts"] and list(h.attempted) == log["requests"],
        "Delivery mismatch",
    )
    check(sum(h.passed) == log["N"] and h.balanced == log["Q"], "Incorrect pooled score")
    return trace


def verify_candidates(path, log, screen, grammar, arm):
    """Refit the screen on real gate products, recheck the private candidate flags in order."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    check(len(rows) == 32 * len(log["batches"]), "Candidate count mismatch")
    seen = set()
    delivered = []
    for b in log["batches"]:
        j = b["batch"] * 32
        batch = rows[j : j + 32]
        requests = Counter(r["request"] for r in batch)
        check(
            all(r["batch"] == b["batch"] and r["synthetic"] is True for r in batch),
            "Unexpected record",
        )
        check([requests[i] for i in range(4)] == b["ask"], "Requested group mismatch")
        for r in batch:
            group = r["group"]
            check(group in range(4) and r["rating"] == 3 and 18 <= r["age"] <= 99, "Invalid header")
            check(
                group // 2 == r["request"] // 2 and (arm == "BP" or group == r["request"]),
                "Mismatched condition",
            )
            check(0 <= r["cls"] < 5 and (r["cls"] == 0) == (group < 2), "Illegal class")
            for field, slots in (("title", 12), ("body", 48)):
                tokens = r[field + "_ids"]
                check(
                    0 < len(tokens) <= slots
                    and r[field] == grammar.t.decode(tokens).split("\n")[0].strip(),
                    "Invalid decoding",
                )
        saved = [(r["ok"], r["flags"]) for r in batch]
        passed = screen.verify(batch, seen).tolist()
        check(
            passed == b["passed"] and saved == [(r["ok"], r["flags"]) for r in batch],
            "Screen drift",
        )
        if b["on_time"]:
            delivered.extend(r for r in batch if r["ok"])
    return delivered


def transfer(parts, train, grammar, sets):
    """Each stream supplies the same number per group within a decode block."""
    from sklearn.metrics import f1_score, roc_auc_score

    from .records import three
    from .screen import classifier

    hold = three(parts["holdout"])
    test = [grammar.excerpt(v) for v in hold.review_text]
    ref = three(parts["train"].loc[parts["train"].row_id.isin(train.row_id)])
    real = [grammar.excerpt(v) for v in ref.review_text]

    def score(x, y):
        model = classifier().fit(x, y)
        z = model.decision_function(test)
        return {
            "n": len(y),
            "macro_f1": f1_score(hold.recommended_ind, z > 0, average="macro"),
            "auc": roc_auc_score(hold.recommended_ind, z),
        }

    k = min(sum(r["group"] == i for r in records) for records in sets.values() for i in range(4))
    results = {"per_group": k, "R3": score(real, ref.recommended_ind.tolist())}
    if k == 0:
        results["skipped"] = "No common complete set"
        return results
    for arm, records in sets.items():
        chosen = [r for i in range(4) for r in [z for z in records if z["group"] == i][:k]]
        x = [r["body"] for r in chosen]
        y = [r["group"] % 2 for r in chosen]
        results[arm] = score(x, y)
        results["R3+" + arm] = score(real + x, ref.recommended_ind.tolist() + y)
    return results


def audit(root, data=None, base=None):
    from ..io import DATA

    cfg = read(DATA / "reviews.json")
    meta = read(root / "run.json")
    check(meta.get("complete"), "Run is unfinished")
    limit = {"full": 9, "block": 1, "sample": 1}[meta["mode"]]
    timed = meta["mode"] != "sample"
    arms = ARMS if timed else ["DF"]
    deadline = meta.get("deadline_s")
    check((deadline is not None) == timed, "Invalid stopping rule")
    if timed:
        check(isfinite(deadline) and deadline > 0, "Invalid deadline")
    if data:
        from .records import Grammar, base_dir, sample, split
        from .screen import Verifier

        check(meta["stored_text"] and base, "Transfer requires --save-text and local inputs")
        grammar = Grammar(base_dir(base))
        parts = split(data)
        train = sample(parts["train"])
        screen = Verifier(grammar, parts["gate"], train)
    streams = []
    metrics = {}
    for j, decode in enumerate(cfg["decode_seeds"][:limit]):
        fit = cfg["train_seeds"][j // 3]
        folder = root / str(fit)
        sets = {}
        for arm in arms:
            prior = None
            cost = 0.0
            if arm[1] in "SIF":
                p = meta["calibration"][str(fit)][arm[0]]
                pi = cfg["calibration_seed"] + 1000 * (j // 3) + (100 if arm[0] == "H" else 0)
                prior = inspect_log(p, arm[0] + "U", None, None, pi)[-1]
                check(prior.attempted == (32,) * 4, "Missing pilot batches")
                cost = p["total_s"]
            path = folder / f"{decode}-{arm}"
            log = read(path.with_suffix(".json"))
            trace = inspect_log(log, arm, prior, deadline, 100 * decode)
            if not timed:
                check(len(trace) == 2, "Incomplete sample run")
            if data:
                sets[arm] = verify_candidates(path.with_suffix(".jsonl"), log, screen, grammar, arm)
            paid = [
                h.balanced
                for h, b in zip(trace, log["batches"])
                if timed and b["finish_s"] + cost <= deadline
            ]
            streams.append(
                {
                    "arm": arm,
                    "fit": fit,
                    "decode": decode,
                    "counts": log["counts"],
                    "Q": log["Q"],
                    "N": log["N"],
                    "seconds": log["total_s"],
                    "Q160": trace[4].balanced if len(trace) >= 5 else None,
                    "paid": (paid or [0])[-1] if timed else None,
                    "generated": 32 * len(trace),
                    "on_time": sum(log["requests"]),
                }
            )
        if data:
            metrics[str(decode)] = transfer(parts, train, grammar, sets)
    check(len(meta["streams"]) == len(streams), "Run inventory mismatch")
    keyed = {(s["fit"], s["decode"], s["arm"]): s for s in meta["streams"]}
    check(set(keyed) == {(r["fit"], r["decode"], r["arm"]) for r in streams}, "Invalid stream keys")
    for r in streams:
        stored = keyed[r["fit"], r["decode"], r["arm"]]
        check(
            stored["N"] == r["N"]
            and stored["Q"] == r["Q"]
            and stored["total_s"] == r["seconds"]
            and stored["counts"] == r["counts"],
            "Invalid stream totals",
        )
    summary = {}
    for arm in arms:
        subset = [s for s in streams if s["arm"] == arm]
        summary[arm] = {
            k: mean(x[k] for x in subset)
            for k in ("Q", "N", "Q160", "paid", "seconds")
            if all(x[k] is not None for x in subset)
        }
    return {
        "mode": meta["mode"],
        "deadline_s": deadline,
        "summary": summary,
        "streams": streams,
        "transfer": metrics,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    check(bool(args.data) == bool(args.base), "Provide both --base and --data for transfer")
    report = audit(args.run, args.data, args.base)
    print(json.dumps(report["summary"], indent=2))
    if args.report:
        check(not args.report.exists(), "Report already exists")
        dump(args.report, report)
