"""Compare a complete fresh run against recorded scores by exact experimental key."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..archive import collect, csv_rows, table_metrics
from ..io import DATA, check, read, sha
from .data import header
from .geometry import validate


def indexed(rows):
    out = {}
    for row in rows:
        k = tuple(row[col] for col in ("task", "n", "block", "arm", "trial"))
        check(k not in out, "Duplicate score")
        out[k] = (float(row["risk"]), float(row["transfer"]), int(row["k"]))
    return out


def compare(root):
    reference = collect()
    cfg = read(DATA / "tables.json")
    log = read(root / "run.json")
    check(
        log["kind"] == "UCI 468"
        and log["blocks"] == list(range(1, 9))
        and log["trials"] == 100
        and log["epochs"] == 16
        and log["config_sha256"] == sha(DATA / "tables.json"),
        "Use the full UCI training run",
    )
    fresh = []
    for block in log["blocks"]:
        folder = root / f"block-{block}"
        with (folder / "units.csv").open(encoding="utf8", newline="") as f:
            fresh.extend(csv.DictReader(f))
        for task in cfg["tasks"]:
            types = np.array(read(folder / (task + ".json"))["types"])
            for arm in cfg["arms"]:
                with np.load(folder / f"{task}-{arm}.npz") as f:
                    ids, rows = f["ids"], f["rows"]
                    check(
                        ids.shape == (100, 40)
                        and rows.shape == (100, 40, 17)
                        and np.issubdtype(ids.dtype, np.integer)
                        and np.all((ids >= 0) & (ids < len(types)))
                        and np.isfinite(rows).all(),
                        "Invalid trajectory",
                    )
                    np.testing.assert_array_equal(
                        header(rows.reshape(-1, 17)), types[ids].reshape(-1, 5)
                    )
                    for n in cfg["budgets"]:
                        weights = f["w" + str(n)]
                        check(weights.shape == (100, n), "Incorrect prefix length")
                        validate(weights)
                    if arm == "gain":
                        gain = ids.copy()
                    if arm == "open":
                        np.testing.assert_array_equal(ids, gain[np.arange(len(ids)) ^ 1])
    scores = table_metrics(fresh, cfg)
    a = indexed(csv_rows("table_runs.csv"))
    b = indexed(fresh)
    check(a.keys() == b.keys(), "Unexpected trial set")
    drift = np.max([np.abs(np.subtract(a[k], b[k])) for k in a], axis=0)
    print(
        f"{len(a):,} matched trials | max absolute changes: risk {drift[0]:.3g}, transfer {drift[1]:.3g}, support {drift[2]:.0f}"
    )
    for code, group in scores.items():
        for arm in ("gain", "open", "linear", "rms"):
            print(
                f"{code:7} {arm:7} archived {reference['table'][code][arm]['mse']:.6f}   fresh {group[arm]['mse']:.6f}"
            )
    if np.any(drift):
        print("Numerical differences detected. Inspect versions and seed logs before interpreting.")
    return drift


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    compare(p.parse_args().root)
