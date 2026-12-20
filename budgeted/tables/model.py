"""Autoregressive continuation with a masked first column and empirical dequantization."""

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..io import check
from .data import category, header


def code(values, i):
    unique = np.unique(values)
    if i >= 12 or len(unique) <= 15:
        return np.searchsorted(unique, values)
    cuts = np.quantile(values[values > 0], np.linspace(0, 1, 13)[1:-1])
    bins = np.where(values == 0, 0, 1 + np.searchsorted(cuts, values))
    if i == 4:
        bins = bins + category(values) * 20
    return np.unique(bins, return_inverse=True)[1]


class Generator(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.start = nn.Sequential(nn.Linear(20, 56), nn.Tanh())
        self.cell = nn.GRUCell(36, 56)
        self.emb = nn.ModuleList(nn.Embedding(k, 24) for k in size)
        self.head = nn.ModuleList(nn.Linear(56 + 20, k) for k in size)
        self.cond = nn.Linear(20, 12)

    def features(self, h):
        return F.one_hot(h + torch.tensor([0, 2, 12, 15, 17]), 20).sum(1).float()

    def teacher(self, h, y):
        f = self.features(h)
        r = self.start(f)
        c = self.cond(f)
        total = 0.0
        for j, g in enumerate(self.head):
            z = g(torch.cat([r, f], 1))
            total = total + F.cross_entropy(z, y[:, j])
            r = self.cell(torch.cat([self.emb[j](y[:, j]), c], 1), r)
        return total


def encoding(x):
    codes = np.column_stack([code(x[:, j], j) for j in range(4, 17)])
    values = [
        [np.sort(x[c == j, i + 4]) for j in range(c.max() + 1)] for i, c in enumerate(codes.T)
    ]
    return codes, values


def fit(x, seed, epochs):
    t = time.perf_counter()
    torch.manual_seed(seed)
    codes, values = encoding(x)
    x1, y = torch.tensor(header(x), dtype=torch.long), torch.tensor(codes, dtype=torch.long)
    net = Generator([len(c) for c in values])
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.003)
    log = []
    for epoch in range(epochs):
        loss = 0.0
        for ii in torch.randperm(len(x)).split(128):
            z = net.teacher(x1[ii], y[ii])
            opt.zero_grad()
            z.backward()
            opt.step()
            loss += len(ii) * float(z.detach())
        log.append(loss / len(x))
    return (
        net.eval(),
        values,
        {
            "seed": seed,
            "epochs": epochs,
            "fit_s": time.perf_counter() - t,
            "nll": log,
            "alphabet": [len(c) for c in values],
            "params": sum(v.numel() for v in net.parameters()),
        },
    )


@torch.inference_mode()
def draw(net, values, headers, u):
    # inverse sampling, two independent uniforms per field, common across methods
    check(
        headers.shape[-1] == 5 and u.shape == (*headers.shape[:-1], 13, 2),
        "Invalid noise or request shape",
    )
    check(np.all((u >= 0) & (u < 1)), "Noise outside [0, 1)")
    h = headers.reshape(-1, 5)
    u = u.reshape(len(h), 13, 2)
    check(
        np.issubdtype(h.dtype, np.integer) and np.all((h >= 0) & (h < [2, 10, 3, 2, 3])),
        "Invalid request",
    )
    check(
        np.isin(h[:, 4], [category(a[0]) for a in values[0]]).all(), "Unobserved product-count bin"
    )
    out = np.empty((len(h), 17))
    out[:, :4] = h[:, :4]
    for left in range(0, len(h), 4096):
        t = slice(left, left + 4096)
        hh = torch.tensor(h[t], dtype=torch.long)
        f = net.features(hh)
        r = net.start(f)
        c = net.cond(f)
        for j, g in enumerate(net.head):
            z = g(torch.cat([r, f], 1))
            if j == 0:
                groups = torch.tensor([int(category(a[0])) for a in values[0]])
                z = z.masked_fill(hh[:, 4, None] != groups, -torch.inf)
            p = z.double().softmax(dim=1).numpy()
            cum = np.cumsum(p, axis=1)
            cum[:, -1] = 1.0
            ids = (u[t, j, 0, None] >= cum).sum(axis=1)
            # Roundoff at the final positive bin must not leak into a masked bin.
            if j == 0:
                for i in np.flatnonzero(groups.numpy()[ids] != h[t, 4]):
                    ids[i] = np.flatnonzero(p[i])[-1]
            flat = np.concatenate(values[j])
            num = np.array(list(map(len, values[j])))
            out[t, j + 4] = flat[
                np.r_[0, np.cumsum(num)[:-1]][ids] + (num[ids] * u[t, j, 1]).astype(int)
            ]
            r = net.cell(torch.cat([net.emb[j](torch.tensor(ids)), c], 1), r)
    for j in [4, 6, 8]:
        out[out[:, j] == 0, j + 1] = 0.0
    check(np.array_equal(header(out), h), "Request constraint violated")
    return out.reshape(*headers.shape[:-1], 17)
