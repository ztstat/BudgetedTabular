"""Train and sample from scratch on a fictional CPU fixture or UCI 468."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from ..io import DATA, check, dump, fresh, read, sha
from .data import fields, groups, header, toy
from .geometry import evaluate, geometry, project, setup, validate
from .model import draw, fit
from .policy import distribution, proposals

CFG = read(DATA / "tables.json")


def swap(requests):
    """Exchange request sequences while retaining each trial's continuation noise."""
    n = len(requests)
    check(n > 0 and n % 2 == 0, "Paired trials require a positive even count")
    return requests[np.arange(n) ^ 1].copy()


def random_inputs(seed, trials, n):
    rng = np.random.default_rng(seed)
    return rng.random((trials, n)), rng.random((trials, n, 13, 2))


def sample(model, source, catalog, cloud, arm, randomness, tape=None, before=None):
    """Choose four headers, log that decision, then reveal their 13 remaining fields."""
    u, noise = randomness
    reps, n = u.shape
    check(np.all((u >= 0) & (u < 1)), "Request draws must be in [0,1)")
    check(n > 0 and n % 4 == 0 and noise.shape == (reps, n, 13, 2), "Use complete four-row batches")
    check(arm in CFG["arms"] and (arm == "open") == (tape is not None), "Invalid intervention")
    types, mass, fixed, nearest = catalog
    if tape is not None:
        check(
            tape.shape == u.shape and np.all((tape >= 0) & (tape < len(types))),
            "Invalid donor tape",
        )
    ids = np.empty((reps, n), dtype=int)
    rows = np.empty((reps, n, 17))
    timing = {"plan_s": 0.0, "draw_s": 0.0}
    for pos in range(0, n, 4):
        start = perf_counter()
        step = slice(pos, pos + 4)
        if tape is not None:
            ids[:, step] = tape[:, step]
        else:
            if arm in fixed or pos == 0:
                p = np.tile(fixed.get(arm, fixed["balance"]), (reps, 1))
            else:
                _, residual, _ = project(geometry(rows[:, :pos], source))
                p = distribution(residual, cloud, nearest, mass, types, arm)
            check((p > 0).all() and np.allclose(p.sum(1), 1.0), "Invalid action distribution")
            cdf = np.cumsum(p, axis=1)
            cdf[:, -1] = 1.0
            ids[:, step] = (u[:, step, None] >= cdf[:, None, :]).sum(-1)
        timing["plan_s"] += perf_counter() - start
        if before is not None:
            before(pos, ids[:, step].copy())
        tick = perf_counter()
        rows[:, step] = draw(*model, types[ids[:, step]], noise[:, step])
        timing["draw_s"] += perf_counter() - tick
    check(np.array_equal(header(rows.reshape(-1, 17)), types[ids].reshape(-1, 5)), "Header changed")
    return ids, rows, timing


def one_block(out, block, archive, trials, epochs):
    overall = perf_counter()
    dest = fresh(out / f"block-{block}")
    train, test, partition = groups(archive, block) if archive else toy()
    fit_seed = CFG["train"][block - 1] if archive else 501
    seed = CFG["draw"][block - 1] if archive else 85331
    model, bins, trace = fit(train, fit_seed, epochs)
    dump(dest / "fit.json", dict(**trace, draw_seed=seed, fields=fields, partition=partition))
    print(
        f"Block {block} | {trace['params']:,} parameters | train NLL {trace['nll'][0]:.3f} -> {trace['nll'][-1]:.3f}",
        flush=True,
    )
    with (dest / "units.csv").open("x", newline="", encoding="utf8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("block", "task", "n", "arm", "trial", "risk", "k", "transfer"))
        for task in CFG["tasks"]:
            start = perf_counter()
            aux = "time" if task == "buy" else "buy"
            source, alt = setup(train, task), setup(train, aux)
            catalog = proposals(train, source)
            cloud = geometry(train, source)
            setup_s = perf_counter() - start
            times = {}
            random = random_inputs(seed, trials, CFG["n"])
            partner = None
            for arm in CFG["arms"]:
                event = []
                ids, rows, timing = sample(
                    (model, bins),
                    source,
                    catalog,
                    cloud,
                    arm,
                    random,
                    partner if arm == "open" else None,
                    lambda pos, v, recorded=event: recorded.append(v),
                )
                check(np.array_equal(np.concatenate(event, 1), ids), "Decisions diverged")
                if arm == "gain":
                    partner = swap(ids)
                if arm == "open":
                    check(np.array_equal(ids, partner), "Partner substitution failed")
                t0 = perf_counter()
                values = {"ids": ids, "rows": rows}
                for n in CFG["budgets"]:
                    candidates = rows[:, :n]
                    weights, _, gap = project(geometry(candidates, source))
                    validate(weights, CFG["k"])
                    values[f"w{n}"] = weights
                    losses, _ = evaluate(candidates, weights, source, test)
                    transfer, _ = evaluate(candidates, weights, alt, test)
                    support = (weights > 0).sum(1)
                    for j in range(trials):
                        writer.writerow(
                            [block, task, n, arm, j, losses[j], support[j], transfer[j]]
                        )
                times[arm] = dict(
                    **timing, scoring_s=perf_counter() - t0, max_gap_40=float(gap.max())
                )
                np.savez_compressed(dest / f"{task}-{arm}.npz", **values)
                if arm == "gain" and task == "time":
                    # A human-readable delivery for trial zero, separate from the 40 candidates.
                    with (dest / "synthetic.csv").open(
                        "x", newline="", encoding="utf8"
                    ) as sample_file:
                        table = csv.writer(sample_file, lineterminator="\n")
                        table.writerow(["weight", *fields])
                        for w, row in zip(weights[0], rows[0]):
                            if w > 0:
                                table.writerow([w, *row])
                if arm in ("open", "gain", "linear"):
                    print(
                        f"  {task:<4} | {arm:<6} | MSE@40 {losses.mean():.6f} | max support {support.max()}",
                        flush=True,
                    )
            real, _, _ = project(cloud[None])
            reference = evaluate(train[None], real, source, test)[0][0]
            dump(
                dest / f"{task}.json",
                {
                    "types": catalog[0],
                    "weighted_real": reference,
                    "source_setup_s": setup_s,
                    "timings": times,
                    "source": source,
                },
            )
    return perf_counter() - overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--uci", type=Path, help="Checksum-pinned UCI zip. Omit for fictional data."
    )
    parser.add_argument(
        "--block", type=int, choices=range(1, 9), help="Default all eight UCI blocks"
    )
    parser.add_argument("--trials", type=int, help="Positive even number of streams per arm")
    args = parser.parse_args()
    trials = args.trials if args.trials is not None else (CFG["reps"] if args.uci else 4)
    check(trials > 0 and trials % 2 == 0, "Trials must be positive and even")
    check(args.block is None or args.uci, "--block requires --uci")
    epochs = CFG["epochs"] if args.uci else 3
    blocks = ([args.block] if args.block else list(range(1, 9))) if args.uci else [0]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out = fresh(args.out)
    config = {
        "kind": "UCI 468" if args.uci else "Fictional smoke test",
        "trials": trials,
        "epochs": epochs,
        "blocks": blocks,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "config_sha256": sha(DATA / "tables.json"),
    }
    print(config["kind"])
    timings = {b: one_block(out, b, args.uci, trials, epochs) for b in blocks}
    dump(out / "run.json", dict(**config, wall_s=timings))
    print("Saved request IDs, candidates, both prefix weight vectors and held-out scores.")


if __name__ == "__main__":
    main()
