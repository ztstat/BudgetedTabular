"""Offline replay of counts and losses. No model, account, or network calls."""

import csv
from collections import defaultdict
from itertools import product
from math import isfinite, sqrt
from statistics import mean, stdev

from .allocation import ARMS, BATCH, History, plan
from .io import DATA, check, checked, read

DEADLINE = 17.5
TABLE_NAMES = {
    "gain": "Feedback",
    "open": "Swapped",
    "linear": "Linear",
    "sign": "Label only",
    "rms": "Fixed RMS",
    "natural": "Empirical",
    "balance": "Balanced",
    "joint": "Fixed joint",
}


def csv_rows(name):
    with (DATA / name).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def verify_files():
    manifest = read(DATA / "checksums.json")
    check(
        set(manifest) == {p.name for p in DATA.iterdir() if p.name != "checksums.json"},
        "Input inventory changed",
    )
    for name, digest in manifest.items():
        checked(DATA / name, digest)


def history_at(trace, seconds):
    """Stop at the first incomplete batch. A decision never sees a partial screen."""
    history = History()
    for point in trace:
        if point["t"] > seconds:
            break
        history = History(point["tried"], point["counts"])
    return history


def pilot(priors, fit, arm):
    if arm[1] not in "SIF":
        return None
    p = priors[str(fit) + arm[0]]
    return History(p["attempts"], p["passes"])


def pilot_charge(priors, fit, arm):
    return priors[str(fit) + arm[0]]["pilot_seconds"] if arm[1] in "SIF" else 0.0


def replay_series(rows, arm, calibration):
    acc = History()
    trace = []
    last = 0.0
    for j, r in enumerate(rows):
        finish = float(r["finish_s"])
        check(
            int(r["batch"]) == j and last < finish and isfinite(finish) and last < DEADLINE,
            "Invalid batch order or clock",
        )
        ask = tuple(int(r[f"ask{i}"]) for i in range(4))
        check(plan(arm, acc, calibration) == ask, f"Request mismatch in {arm} batch {j}")
        passed = tuple(int(r[f"passed{i}"]) for i in range(4))
        acc = acc.advance(ask, passed, broad=arm == "BP")
        trace.append(
            {
                "t": finish,
                "ask": ask,
                "passed": passed,
                "tried": acc.attempted,
                "counts": acc.passed,
            }
        )
        last = finish
    check(last >= DEADLINE, "Truncated archived stream")
    return trace


def review_metrics(rows, priors, cfg, *, expected=(696, 19968)):
    streams = defaultdict(list)
    for r in rows:
        streams[int(r["fit"]), int(r["decode"]), r["policy"]].append(r)
    pairs = [(cfg["train_seeds"][i // 3], d) for i, d in enumerate(cfg["decode_seeds"])]
    check(
        set(streams) == {(s, d, a) for s, d in pairs for a in ARMS},
        "Missing or unexpected paired stream",
    )
    check(set(priors) == {f"{s}{f}" for s, _ in pairs for f in "DH"}, "Missing pilot")
    for p in priors.values():
        check(p["attempts"] == [32] * 4 and 0 < p["pilot_seconds"] < float("inf"), "Invalid pilot")
    runs = []
    for fit, decode in pairs:
        arms = {}
        for arm in ARMS:
            trace = replay_series(streams[fit, decode, arm], arm, pilot(priors, fit, arm))
            h = history_at(trace, DEADLINE)
            after = history_at(trace, DEADLINE - pilot_charge(priors, fit, arm))
            arms[arm] = {
                "trace": trace,
                "counts": h.passed,
                "N": sum(h.passed),
                "Q": h.balanced,
                "slots": sum(h.attempted),
                "fixed": 4 * min(trace[4]["counts"]) if len(trace) >= 5 else None,
                "seconds": trace[-1]["t"],
                "once": after.balanced,
                "surplus": sum(h.passed) - h.balanced,
            }
        runs.append({"fit": fit, "decode": decode, "arms": arms})
    stats = {
        a: {
            key: mean(r["arms"][a][key] for r in runs)
            for key in ("N", "Q", "slots", "fixed", "once", "seconds", "surplus")
            if all(r["arms"][a][key] is not None for r in runs)
        }
        for a in ARMS
    }
    n = sum(len(rows) for rows in streams.values())
    slots = sum(a["slots"] for r in runs for a in r["arms"].values())
    if expected is not None:
        check(
            (n, slots) == expected and all("fixed" in s for s in stats.values()),
            "Incomplete batch accounting",
        )
    return {"runs": runs, "stats": stats, "priors": priors, "total": n * BATCH, "on_time": slots}


def table_metrics(rows, cfg):
    """Aggregate within each block first. A trial is not an independent dataset."""
    cells = defaultdict(dict)
    for r in rows:
        key = (r["task"], int(r["n"]), r["arm"], int(r["block"]))
        j = int(r["trial"])
        values = float(r["risk"]), float(r["transfer"]), int(r["k"])
        check(j not in cells[key], "Repeated table trial")
        check(
            0 < values[2] <= min(cfg["k"], key[1]) and all(v >= 0 and isfinite(v) for v in values),
            "Invalid table result",
        )
        cells[key][j] = values
    blocks = range(1, 9)
    expected = set(product(cfg["tasks"], cfg["budgets"], cfg["arms"], blocks))
    check(
        set(cells) == expected and all(set(v) == set(range(cfg["reps"])) for v in cells.values()),
        "Missing cell or trial",
    )
    result = {}
    for task, n in product(cfg["tasks"], cfg["budgets"]):
        group = {}
        for arm in cfg["arms"]:
            obs = [list(cells[task, n, arm, b].values()) for b in blocks]
            risks = [mean(r[0] for r in block) for block in obs]
            group[arm] = {
                "blocks": risks,
                "mse": mean(risks),
                "worst": max(r[0] for block in obs for r in block),
                "transfer": mean(r[1] for block in obs for r in block),
                "k": max(r[2] for block in obs for r in block),
            }
        result[task + str(n)] = group
    return result


def contrast(group, arm="open"):
    g, o = group["gain"], group[arm]
    diff = [x - y for x, y in zip(g["blocks"], o["blocks"], strict=True)]
    check(len(diff) == 8, "Expected eight paired blocks")
    half = 2.364624251592785 * stdev(diff) / sqrt(8)
    return {
        "deltas": diff,
        "delta": mean(diff),
        "low": mean(diff) - half,
        "high": mean(diff) + half,
        "wins": sum(d < 0 for d in diff),
        "reduction": 100 * (1 - g["mse"] / o["mse"]),
    }


def training_diagnostics(rows, original, repeated, cfg):
    """Compare aligned optimizer steps. Each norm was measured before clipping."""
    steps = cfg["sft_n"] // cfg["batch_train"]
    seeds = cfg["train_seeds"]
    check([f["seed"] for f in original] == seeds == [f["seed"] for f in repeated], "Fit order")
    series = defaultdict(list)
    for row in rows:
        series[int(row["seed"])].append(row)
    check(set(series) == set(seeds), "Missing training seed")
    diagnostics = []
    for a, b in zip(original, repeated, strict=True):
        seed = a["seed"]
        points = a["checkpoints"]
        check(
            a["rows"] == cfg["sft_n"]
            and a["steps"] == steps
            and [x["step"] for x in points] == list(range(0, steps + 1, 64))
            and all(x["targets"] == 4207 for x in points)
            and a["params"][0] == 1081344
            and a["supervised"] == 132299
            and len(b["nll"]) == len(points),
            "Incomplete training checkpoints",
        )
        nll = [x["val_nll"] for x in points]
        check(all(isfinite(x) and x > 0 for x in nll + b["nll"]), "Invalid NLL")
        check(len(series[seed]) == steps, "Missing training steps")
        first = {"grad_norm": None, "loss": None}
        for i, row in enumerate(series[seed], 1):
            lr = cfg["lr"] * min(1.0, i / 12) * (1 - 0.7 * (i - 1) / steps)
            check(int(row["step"]) == i and float(row["lr"]) == lr, "Invalid optimizer step")
            for metric, prior in first.items():
                x, y = float(row[metric]), float(row["repeat_" + metric])
                check(all(isfinite(z) and z >= 0 for z in (x, y)), "Invalid training value")
                if x != y and prior is None:
                    first[metric] = i
        diagnostics.append(
            {
                "seed": seed,
                "first": first,
                "nll": nll[-1],
                "repeat_nll": b["nll"][-1],
                "same_digest": a["adapter_sha256"] == b["sha256"],
            }
        )
    return diagnostics


def collect():
    verify_files()
    cfg = read(DATA / "reviews.json")
    repeat = read(DATA / "repeat.json")
    check(repeat["deadline_s"] == DEADLINE, "Unexpected repeat deadline")
    original = review_metrics(csv_rows("review_batches.csv"), read(DATA / "review_prior.json"), cfg)
    second = review_metrics(repeat["batches"], repeat["pilots"], cfg, expected=(724, 20864))
    diagnostics = training_diagnostics(
        csv_rows("training.csv"), read(DATA / "review_training.json"), repeat["training"], cfg
    )
    return {
        "review": original,
        "repeat": second,
        "training": diagnostics,
        "table": table_metrics(csv_rows("table_runs.csv"), read(DATA / "tables.json")),
    }
