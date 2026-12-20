"""Recompute the reported comparisons from numeric records."""

import argparse
from statistics import mean

from .allocation import ARMS, BATCH
from .archive import TABLE_NAMES, collect, contrast, csv_rows


def review_results(data):
    for key in ("review", "repeat"):
        log = data[key]
        stats = log["stats"]
        gain = 100 * (stats["DF"]["Q"] / stats["DS"]["Q"] - 1)
        name = "Original" if key == "review" else "Repeat"
        print(f"{name}: {log['total'] // BATCH} batches, {log['on_time']:,} on-time requests")
        print("Arm   Passes   Yield   Q@160  Q paid   Elapsed (s)")
        for arm in ARMS:
            row = stats[arm]
            print(
                f"{arm}   {row['N']:7.1f} {row['Q']:7.1f} {row['fixed']:7.1f} "
                f"{row['once']:7.1f} {row['seconds']:12.2f}"
            )
        print(f"Direct feedback vs calibrated static: {gain:+.2f}% balanced yield\n")

    print("Fit    Final validation NLL    First differing step     Same adapter")
    print("        Original    Repeat     Grad norm    Loss        digest")
    for fit in data["training"]:
        diff = fit["first"]
        print(
            f"{fit['seed']}    {fit['nll']:.6f}  {fit['repeat_nll']:.6f}"
            f"     {diff['grad_norm'] or '-':>9}   {diff['loss'] or '-':>5}        {fit['same_digest']}"
        )

    print("\nRecommendation macro F1 on held-out three-star reviews")
    original = {r["tag"]: float(r["f1"]) for r in csv_rows("review_transfer.csv")}
    repeat = list(csv_rows("transfer_repeat.csv"))
    for tag in ("R3", "R3+DS", "R3+DF"):
        score = mean(float(r["macro_f1"]) for r in repeat if r["set"] == tag)
        print(f"{tag:6}  original {original[tag]:.5f}  repeat {score:.5f}")


def table_results(tables):
    for key, group in tables.items():
        print(f"\n{key}  Feedback MSE {group['gain']['mse']:.5f}")
        print("Control         MSE    Reduction    Paired MSE difference (95% t interval)")
        for arm in ("open", "linear", "rms", "natural"):
            c = contrast(group, arm)
            print(
                f"{TABLE_NAMES[arm]:12} {group[arm]['mse']:.5f}    {c['reduction']:+6.2f}%   "
                f"   {c['delta']:+.5f} [{c['low']:+.5f}, {c['high']:+.5f}]"
            )
    support = max(arm["k"] for group in tables.values() for arm in group.values())
    real = mean(float(r["exact_real"]) for r in csv_rows("table_real.csv") if r["task"] == "time")
    print(f"\nMaximum support {support}. Weighted real subset duration MSE {real:.5f}.")
    print("Separate timing study (100 tables per measurement)")
    for r in csv_rows("table_timing.csv"):
        if (r["arm"], r["n"]) in (("gain", "40"), ("rms", "56")):
            print(
                f"{TABLE_NAMES[r['arm']]} {r['n']}: MSE {float(r['loss']):.5f}, {float(r['seconds']):.4f} s"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify"], help="Check the recorded experiments")
    parser.parse_args()
    data = collect()
    review_results(data)
    table_results(data["table"])


if __name__ == "__main__":
    main()
