"""Ridge source fit, gradient coordinates and sparse simplex projection."""

import numpy as np
from scipy.optimize import nnls

from ..io import check


def desc(x, task):
    check(task in ("time", "buy"), "Unknown task")
    # No PageValues in either task. Integer-coded factors are not ordinal learners' inputs.
    y = x[..., 0] if task == "buy" else np.log1p(x[..., 5])
    f = [np.log1p(x[..., i]) for i in [4, 6, 7, 8, 9]]
    if task == "buy":
        f.append(np.log1p(x[..., 5]))
    f += [
        np.sqrt(x[..., 10]),
        np.sqrt(x[..., 11]),
        x[..., 12],
        x[..., 3],
        (x[..., 2] == 0) * 1.0,
        (x[..., 1] == 8) * 1.0,
        (x[..., 1] == 3) * 1.0,
        (x[..., 16] == 2) * 1.0,
        (x[..., 13] == 2) * 1.0,
        (x[..., 14] == 2) * 1.0,
        (x[..., 15] == 1) * 1.0,
    ]
    return np.stack(f, axis=-1), y


def xy(x, info):
    raw, y = desc(x, info["task"])
    z = np.clip((raw - info["mean"]) / info["sd"], -4.0, 4.0)
    return np.concatenate([np.ones((*y.shape, 1)), z], -1), y


def solve(X, y, w, pen):
    # Ridge on a declared, fixed total mass. The intercept is unpenalized.
    S = np.swapaxes(X, -1, -2) * w[..., None, :]
    return np.linalg.solve(S @ X + pen, (S @ y[..., None]))[..., 0]


def score(X, y, m):
    e = y - X @ m["theta"]
    return np.sqrt(e**2 * np.sum((X @ m["geom"]) * X, axis=-1) + m["delta"] ** 2)


def setup(x, task):
    raw, _ = desc(x, task)
    m = {"task": task, "mean": raw.mean(0), "sd": np.maximum(raw.std(0), 1e-5)}
    X, y = xy(x, m)
    pen = np.diag([0.0] + [0.12] * (X.shape[1] - 1))
    th = solve(X, y, np.full(len(x), 1 / len(x)), pen)
    G = X.T @ X / len(X)
    ih = np.linalg.inv(G + pen)
    m.update(pen=pen, theta=th, geom=ih @ G @ ih, ih=ih, delta=0.01)
    return m


def geometry(x, m):
    X, y = xy(x, m)
    # REAL-Syn measures scores with the inverse score covariance V_p^{-1}.
    # Here L @ L.T = H_R^{-1} is the inverse penalized Hessian, so
    # ||g @ L||^2 = g @ H_R^{-1} @ g.T for a row gradient g.
    return (X * (X @ m["theta"] - y)[..., None] + m["pen"] @ m["theta"]) @ np.linalg.cholesky(
        m["ih"]
    )


def project(G):
    check(
        G.ndim == 3 and min(G.shape) > 0 and np.isfinite(G).all(),
        "Expected finite, nonempty batches of gradients",
    )
    W = []
    gap = []
    for z in G:
        n, d = z.shape
        # NNLS with an appended constant followed by normalization solves simplex projection.
        C = np.vstack([z.T, np.ones(n)])
        target = np.r_[np.zeros(d), 1.0]
        b, _ = nnls(C, target, maxiter=n * 30)
        w = b / b.sum()
        a = w @ z
        g = a @ a - (z @ a).min()
        W.append(w)
        gap.append(g)
    W = np.stack(W)
    v = (W[:, None, :] @ G).squeeze(1)
    check(max(gap) < 1e-6, "Projection optimality gap exceeds tolerance")
    validate(W, G.shape[-1] + 1)
    return W, v, np.asarray(gap)


def validate(w, max_support=20):
    check(
        w.ndim == 2
        and w.shape[0] > 0
        and w.shape[1] > 0
        and np.isfinite(w).all()
        and (w >= 0).all(),
        "Invalid weights",
    )
    check(np.allclose(w.sum(-1), 1.0, rtol=0, atol=1e-10), "Weights must sum to one")
    check(((w > 0).sum(-1) <= max_support).all(), "Support exceeds delivery budget")


def evaluate(rows, weights, source, test):
    validate(weights)
    check(rows.shape[:2] == weights.shape, "One weight per candidate required")
    X, y = xy(rows, source)
    coef = solve(X, y, weights, source["pen"])
    xt, yt = xy(test, source)
    return np.mean((xt @ coef.T - yt[:, None]) ** 2, axis=0), coef
