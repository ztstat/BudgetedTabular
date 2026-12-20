"""All proposal statistics are computed on the training side."""

import numpy as np

from ..io import check
from .data import header
from .geometry import score, xy


def joint_factor(d, w):
    """Numerical fixed proposal at half retention. Normalize on empirical head mass."""
    n = d.shape[1]
    prefix = np.cumsum(np.sort(d * d, axis=1)[:, ::-1], axis=1)

    def trial(offset):
        level = np.sqrt((prefix / (np.arange(1, n + 1) + offset * n)).max(axis=1))
        scale = np.sum(w * level)
        factor = level / scale
        return factor, w @ np.minimum(factor[:, None], d / scale).mean(1)

    if trial(0.0)[1] >= 0.5 - 1e-13:
        mass = d / (2 * np.sum(w * d.mean(1)))
        high = mass.max(1)
        return high + (1 - w @ high)
    lo, hi = 0.0, 1.0
    while trial(hi)[1] < 0.5:
        hi *= 2
    for _ in range(48):
        mid = (lo + hi) / 2
        if trial(mid)[1] < 0.5:
            lo = mid
        else:
            hi = mid
    return trial(hi)[0]


def proposals(x, m):
    h = header(x)
    types, count = np.unique(h, axis=0, return_counts=True)
    w = count / len(x)
    X, y = xy(x, m)
    d = score(X, y, m)
    # A seeded permutation defines the tie order for nearest training examples.
    order = np.random.default_rng(331).permutation(len(h))
    distances = ((types[:, None] != h[order]) * [16, 1, 2, 1, 4]).sum(-1)
    nn = order[np.argsort(distances, axis=-1, kind="stable")[:, :32]]
    check(
        (np.bincount(h[:, 0], minlength=2) >= 32).all() and (types[:, 0, None] == h[nn, 0]).all(),
        "Need 32 examples per class",
    )
    label = types[:, 0]
    plans = {"natural": w, "balance": w * 0.5 / np.bincount(label, weights=w)[label]}
    for key, value in [("rms", np.sqrt((d[nn] ** 2).mean(1))), ("joint", joint_factor(d[nn], w))]:
        plans[key] = w * (0.95 * (value / (value @ w)) + 0.05)
    return types, w, plans, nn


def values(v, U, mode):
    # The gain policy optimizes along the segment from v to u. Keeping the old
    # weights proportional gives a lower bound on the gain from full reweighting.
    vv = (v * v).sum(1, keepdims=True)
    dot = v @ U.T
    a = vv - dot
    if mode == "linear":
        return np.maximum(a, 0.0)
    length = vv - 2 * dot + (U * U).sum(1)
    rate = np.clip(a / np.maximum(length, 1.0e-18), 0.0, 1.0)
    return np.maximum(0.0, 2 * rate * a - rate**2 * length)


def distribution(v, U, nn, w, types, arm):
    raw = values(v, U, arm)
    # For the gain policy, 32 real neighbors approximate the expected gain
    # under each request before the generator reveals the next batch.
    pred = raw[:, nn].mean(-1)
    if arm == "sign":
        # label-only feedback, full heterogeneous group order removed
        y = types[:, 0]
        for k in [0, 1]:
            ix = y == k
            pred[:, ix] = (pred[:, ix] @ (w[ix] / w[ix].sum()))[:, None]
    # Weight empirical frequencies by the fourth power of the estimates.
    # Explore at the empirical frequencies 10% of the time, or always if gains vanish.
    norm = pred.max(1, keepdims=True)
    z = np.where(norm > 1.0e-11, pred / np.maximum(norm, 1.0e-15), 1.0) ** 4
    row = w * z
    return 0.10 * w + 0.90 * row / row.sum(1, keepdims=True)
