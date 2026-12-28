"""Recompute all fixed-budget results from per-batch aggregate CSVs on a CPU."""

import argparse
import csv
import math
import re
from pathlib import Path
from statistics import mean

from ...io import check
from .protocol import PILOT, POLICIES, SCHEDULE, SEEDS, replay

NAMES = {"q7": "Qwen2.5 7B", "q05": "Qwen2.5 0.5B", "m7": "Mistral 7B v0.3",
         "olmo": "OLMo 2 7B"}
GROUPS = ("Dresses/No", "Dresses/Yes", "Tops/No", "Tops/Yes")
FIELDS = ("model", "policy", "decode", "batch", "seed", "seconds", "adapter_sha256",
          "screen_sha256", "train_steps", "train_s", "peak_bytes", "trainable", "reloaded",
          "ask0", "ask1", "ask2", "ask3", "passed0", "passed1", "passed2", "passed3")


def evaluate(records):
    check(len(records) == 49, "Expected four pilot and 45 online batches")
    head = records[0]
    key = head["model"]
    check(key in NAMES, "Unknown model")
    for k in ("adapter_sha256", "screen_sha256"):
        check(re.fullmatch("[0-9a-f]{64}", head[k]), "Invalid identity")
    check(int(head["train_steps"]) == 256 and int(head["reloaded"]) == 1, "Incomplete training")
    check(0 < float(head["train_s"]) < math.inf and int(head["peak_bytes"]) > 0
          and int(head["trainable"]) > 0, "Missing fit metrics")
    batches = {pair: [] for pair in SCHEDULE}
    for r in records:
        check(tuple(r) == FIELDS, "Unexpected CSV schema")
        check(all(head[k] == r[k] for k in ("model", *FIELDS[6:13])), "Mixed fit or screen")
        pair = (int(r["decode"]), r["policy"])
        check(pair in batches, "Unknown policy or seed")
        item = {f: tuple(int(r[f"{f}{j}"]) for j in range(4)) for f in ("ask", "passed")}
        t = float(r["seconds"])
        check(0 < t < math.inf, "Invalid batch duration")
        item.update(seconds=t, batch=int(r["batch"]), seed=int(r["seed"]))
        batches[pair].append(item)
    stats, pilot = {}, None
    for (seed, policy), rows in batches.items():
        history = replay(policy, seed, rows, pilot)
        if policy == "pilot":
            pilot = history
        stats[seed, policy] = dict(model=key, decode=seed, policy=policy,
                                   **dict(zip(GROUPS, history.passed)), N=sum(history.passed),
                                   Q=history.balanced, seconds=sum(x["seconds"] for x in rows))
    for seed in SEEDS:
        for k in ("ask", "seed"):
            check(batches[seed, "DS"][0][k] == batches[seed, "DF"][0][k], "Unpaired first batch")
    values = {p: [stats[s, p]["Q"] for s in SEEDS] for p in POLICIES}
    delta = [f - s for f, s in zip(values["DF"], values["DS"])]
    pct = 100 * sum(delta) / sum(values["DS"]) if sum(values["DS"]) else None
    return dict(model=key, metadata=head, scores=values, delta=delta, pct=pct, stats=stats,
                means={p: mean(v) for p, v in values.items()}, batches=batches)


def load(folder):
    paths = sorted(folder.glob("*.csv"))
    check(paths, "No completed model CSVs")
    results = {}
    for path in paths:
        with path.open(encoding="utf8", newline="") as f:
            result = evaluate(list(csv.DictReader(f)))
        key = result["model"]
        check(key == path.stem and key not in results, "Mislabeled model")
        results[key] = result
    check(len({r["metadata"]["screen_sha256"] for r in results.values()}) == 1,
          "Screen identity changed")
    check(len({r["metadata"]["adapter_sha256"] for r in results.values()}) == len(results),
          "Unexpected adapter reuse")
    return [results[k] for k in NAMES if k in results]


def table(results):
    lines = ["| Model | Fit | DU | DS | DF | DF - DS | Relative | Peak GiB | Fit s | Pilot s | Online s |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        meta = r["metadata"]
        q = r["means"]
        stats = r["stats"]
        rel = f"{r['pct']:+.1f}%" if r["pct"] is not None else "NA"
        online = sum(stats[s, p]["seconds"] for s in SEEDS for p in POLICIES)
        lines.append(f"| {NAMES[r['model']]} | BF16 LoRA | {q['DU']:.1f} | {q['DS']:.1f} | "
                     f"{q['DF']:.1f} | {mean(r['delta']):+.1f} | {rel} | "
                     f"{int(meta['peak_bytes']) / 2**30:.1f} | {float(meta['train_s']):.1f} | "
                     f"{stats[PILOT, 'pilot']['seconds']:.1f} | {online:.1f} |")
    return "\n".join(lines)


def plot(results, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    labels = ["Uniform (DU)", "Calibrated static (DS)", "Feedback (DF)"]
    colors = ["#a1adbd", "#526c9d", "#078076"]
    fig, ax = plt.subplots(figsize=(11, 5.15))
    fig.subplots_adjust(left=.083, bottom=.15, right=.982, top=.74)
    ink = "#1a293a"
    fig.text(.038, .918, "Balanced reviews from 160 online requests", color=ink,
             fontsize=18, fontweight="bold")
    handles = [Patch(color=c, label=k) for c, k in zip(colors, labels)]
    handles.extend(Line2D([], [], marker=m, markersize=6, markerfacecolor="white",
                          markeredgecolor=ink, linestyle="none", label=str(s))
                   for s, m in zip(SEEDS, ["o", "s", "^"]))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.027, .874),
               ncol=6, frameon=False, columnspacing=1.55, handlelength=1.45, fontsize=10)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color="#e4e9ed", linewidth=.8)
    highest = max(max(v) for r in results for v in r["scores"].values())
    top = 20 * math.ceil((highest + 26) / 20)
    for j, result in enumerate(results):
        pct = result["pct"]
        label = f"{pct:+.1f}%" if pct is not None else "NA"
        ax.text(j, top - 6, f"DF vs DS  {label}", color=ink, ha="center", va="center",
                fontsize=10.5, fontweight="bold")
        for i, policy in enumerate(POLICIES):
            x = j + .26 * (i - 1)
            y = result["means"][policy]
            scores = result["scores"][policy]
            ax.bar(x, y, width=.224, color=colors[i], zorder=2)
            for dx, v, m in zip((-.055, 0, .055), scores, ("o", "s", "^")):
                ax.scatter(x + dx, v, marker=m, s=29, facecolor="white", edgecolor=ink,
                           linewidth=.95, zorder=3, clip_on=False)
            ax.text(x, max(scores) + 4.5, f"{y:.1f}", ha="center", fontsize=10,
                    fontweight="bold", color=ink,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.35))
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, min(top, 161), 20))
    ax.set_ylabel("Balanced yield (Q@160)", fontsize=11, color=ink)
    ax.set_xticks(range(len(results)), [NAMES[r["model"]] for r in results])
    ax.set_xlim(-.5, len(results) - .5)
    ax.tick_params(length=0, pad=9, labelsize=10, colors=ink)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cbd2d8")
    fig.text(.038, .022, "Bars show means. Symbols mark paired decoding seeds from one fit per model. "
             "DS and DF share 128 additional pilot requests.", fontsize=9.4, color="#465969")
    fig.savefig(dest, dpi=180, facecolor="white")
    plt.close(fig)


def build(folder, out):
    results = load(folder)
    out.mkdir(parents=True, exist_ok=True)
    markdown = table(results)
    (out / "summary.md").write_text(markdown + "\n", encoding="utf8", newline="\n")
    rows = [r["stats"][s, p] for r in results for s in SEEDS for p in POLICIES]
    with (out / "trajectories.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(results, out / "balanced.png")
    print(markdown)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batches", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    build(args.batches, args.out)
