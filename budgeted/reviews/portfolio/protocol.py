"""Replay the pilot and each paired trajectory using only per-batch counts."""

from ...allocation import History, plan
from ...io import check

SEEDS = (41101, 41111, 41121)
POLICIES = ("DU", "DS", "DF")
PILOT = 151600
SCHEDULE = [(PILOT, "pilot")] + [
    (seed, policy) for seed, order in zip(SEEDS, (("DS", "DF", "DU"), ("DF", "DU", "DS"),
                                                 ("DU", "DS", "DF"))) for policy in order
]


def replay(policy, seed, batches, pilot=None):
    history = History()
    calibration = policy == "pilot"
    check((seed, policy) in SCHEDULE, "Unknown trajectory")
    check(len(batches) == (4 if calibration else 5), "Incomplete trajectory")
    for j, row in enumerate(batches):
        actual = tuple(row["ask"])
        expected = plan("DU" if calibration else policy, history,
                        None if policy in ("DU", "pilot") else pilot)
        check(actual == expected, "Allocation does not match preceding observations")
        check(row["batch"] == j and row["seed"] == (seed if calibration else 100 * seed) + j,
              "Wrong batch order or random stream")
        history = history.advance(actual, row["passed"])
    if calibration:
        check(history.attempted == (32,) * 4, "Unbalanced calibration")
    return history
