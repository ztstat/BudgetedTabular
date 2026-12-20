"""Input isolation and a deterministic fictional session fixture."""

import numpy as np

from ..io import DATA, check, checked, read

source = read(DATA / "sources.json")["shoppers"]["sha256"]
fields = [
    "Revenue",
    "Month",
    "VisitorType",
    "Weekend",
    "ProductRelated",
    "ProductRelated_Duration",
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ExitRates",
    "BounceRates",
    "SpecialDay",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]
months = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
visitors = ["Returning_Visitor", "New_Visitor", "Other"]


def groups(path, block):
    """Reserve development identities before creating the eight disjoint test blocks."""
    import pandas as pd

    check(1 <= block <= 8, "Block must be in 1..8")
    frame = pd.read_csv(checked(path, source), compression="zip").drop(columns="PageValues")
    ids = pd.util.hash_pandas_object(frame.drop(columns="Revenue"), index=False).to_numpy()
    keys = np.random.default_rng(263030).permutation(np.unique(ids))
    check(len(keys) == 12205 and len(frame) == 12330, "Unexpected UCI groups")
    part = np.array_split(keys[1800:], 8)[block - 1]
    tr, te = [np.flatnonzero(np.isin(ids, k)) for k in np.split(part, [len(part) * 3 // 4])]
    check(set(ids[tr]).isdisjoint(ids[te]), "Overlapping input groups")
    frame["Month"] = frame.Month.map(months.index)
    frame["VisitorType"] = frame.VisitorType.map(visitors.index)
    raw = frame[fields].to_numpy(float)
    return raw[tr], raw[te], {"train": tr, "test": te}


def toy(seed=43):
    """Construct 512 independent fictional sessions without fitting to real records."""
    rng = np.random.default_rng(seed)
    n = 512
    x = np.zeros((n, 17))
    x[:, 1] = rng.integers(0, 10, n)
    x[:, 2] = rng.integers(0, 3, n)
    x[:, 3] = rng.integers(0, 2, n)
    interest = rng.normal(size=n)
    x[:, 4] = rng.poisson(np.exp(2.9 + 0.8 * interest))
    x[:, 0] = rng.random(n) < 1 / (1 + np.exp(0.7 - interest - 0.5 * (x[:, 1] == 8)))
    x[:, 6] = rng.poisson(2, n)
    x[:, 8] = rng.poisson(0.5, n)
    for j in [4, 6, 8]:
        x[:, j + 1] = x[:, j] * rng.lognormal(3 + 0.2 * x[:, 0], 0.7, n)
    x[:, 10] = rng.beta(1, 12, n)
    x[:, 11] = x[:, 10] * rng.random(n)
    x[:, 12] = rng.integers(0, 6, n) / 5
    x[:, 13:] = rng.integers(1, 7, (n, 4))
    return x[:384], x[384:], {"seed": seed}


def category(x):
    return np.searchsorted([10.0, 40.0], x, side="right")


def header(x):
    return np.column_stack((x[:, :4], category(x[:, 4]))).astype(int)
