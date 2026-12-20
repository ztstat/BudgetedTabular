"""Exploratory service-time comparison at a fixed batch of 100 synthetic tables."""

import argparse
import csv
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from ..io import dump, fresh
from .data import groups
from .geometry import evaluate, geometry, project, setup, validate
from .model import draw, fit
from .policy import proposals
from .run import CFG, sample

CONDITIONS = [("gain", 40), ("linear", 40)] + [
    (a, n) for a in ("natural", "rms") for n in (40, 56, 72, 96, 128)
]


def timed_block(archive, block):
    train, test, _ = groups(archive, block)
    net, bins, _ = fit(train, CFG["train"][block - 1], CFG["epochs"])
    source = setup(train, "time")
    catalog = proposals(train, source)
    types, _, fixed, _ = catalog
    cloud = geometry(train, source)
    rng = np.random.default_rng(881139 + block)
    u = rng.random((100, 128))
    noise = rng.random((100, 128, 13, 2))

    def measure(arm, n):
        t = perf_counter()
        if arm in fixed:
            # Static methods can batch every row in one request.
            cdf = fixed[arm].cumsum()
            cdf[-1] = 1.0
            ids = np.searchsorted(cdf, u[:, :n], side="right")
            rows = draw(net, bins, types[ids], noise[:, :n])
        else:
            _, rows, _ = sample((net, bins), source, catalog, cloud, arm, (u[:, :n], noise[:, :n]))
        weights, _, _ = project(geometry(rows, source))
        validate(weights)
        return perf_counter() - t, rows, weights

    measure("natural", 40)
    raw = []
    for rep in range(3):
        for order, idx in enumerate(rng.permutation(len(CONDITIONS))):
            arm, n = CONDITIONS[idx]
            seconds, rows, weights = measure(arm, n)
            mse = evaluate(rows, weights, source, test)[0].mean() if rep == 0 else None
            raw.append(
                {
                    "arm": arm,
                    "n": n,
                    "block": block,
                    "order": order,
                    "rep": rep,
                    "seconds": seconds,
                    "mse": mse,
                }
            )
    return raw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--uci", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out = fresh(args.out)
    raw = []
    for block in range(1, 9):
        raw.extend(timed_block(args.uci, block))
        print("Measured block", block, flush=True)
    dump(out / "measurements.json", raw)
    with (out / "summary.csv").open("x", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "n", "loss", "seconds"])
        for arm, n in CONDITIONS:
            records = [r for r in raw if r["arm"] == arm and r["n"] == n]
            sec = mean(
                median(r["seconds"] for r in records if r["block"] == b) for b in range(1, 9)
            )
            risk = mean(float(r["mse"]) for r in records if r["rep"] == 0)
            w.writerow([arm, n, risk, sec])
            print(f"{arm:8} {n:3}   MSE {risk:.6f}   {sec:.4f} s per 100 tables")


if __name__ == "__main__":
    main()
