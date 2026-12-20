"""Export a numeric full-run replication and replay it without importing ML libraries."""

from argparse import ArgumentParser
from pathlib import Path

from .archive import DEADLINE, review_metrics
from .io import DATA, check, dump, read, sha
from .reviews.assess import audit


def summarize(packet):
    check(packet["deadline_s"] == DEADLINE, "This comparison requires the recorded 17.5 s cap")
    return review_metrics(
        packet["batches"], packet["pilots"], read(DATA / "reviews.json"), expected=None
    )


def check_adapter(raw, seed, digest):
    check(
        raw.get("adapters", {}).get(str(seed)) == digest,
        "Missing or mismatched adapter digest in generation log",
    )


def export(run, fit):
    """Export only aggregate observations and adapter digests."""
    info = audit(run)
    check(
        info["mode"] == "full" and info["deadline_s"] == DEADLINE, "Expected a complete 17.5 s run"
    )
    raw = read(run / "run.json")
    cfg = read(DATA / "reviews.json")
    check(
        read(fit / "environment.json")["design"] == sha(DATA / "reviews.json"),
        "Configuration mismatch",
    )
    pilots = {}
    fits = []
    for seed in cfg["train_seeds"]:
        for family in ("D", "H"):
            log = raw["calibration"][str(seed)][family]
            pilots[str(seed) + family] = {
                "passes": log["counts"],
                "attempts": log["requests"],
                "pilot_seconds": log["total_s"],
            }
        folder = fit / str(seed)
        train = read(folder / "training.json")
        digest = sha(folder / "adapter/adapter_model.safetensors")
        check(
            train["adapter_sha256"] == digest and train["seed"] == seed and train["steps"] == 256,
            "Fit metadata mismatch",
        )
        check_adapter(raw, seed, digest)
        fits.append(
            {
                "seed": seed,
                "sha256": digest,
                "nll": [float(x["val_nll"]) for x in train["checkpoints"]],
            }
        )
    batches = []
    for s in info["streams"]:
        policy = s["arm"]
        path = run / str(s["fit"]) / f"{s['decode']}-{policy}.json"
        for b in read(path)["batches"]:
            batches.append(
                {
                    "fit": s["fit"],
                    "decode": s["decode"],
                    "policy": policy,
                    "batch": b["batch"],
                    "finish_s": b["finish_s"],
                    **{f"ask{i}": v for i, v in enumerate(b["ask"])},
                    **{f"passed{i}": v for i, v in enumerate(b["passed"])},
                }
            )
    packet = {
        "deadline_s": info["deadline_s"],
        "training": fits,
        "pilots": pilots,
        "batches": batches,
    }
    replay = summarize(packet)
    for arm, r in replay["stats"].items():
        check(
            r["Q"] == info["summary"][arm]["Q"] and r["N"] == info["summary"][arm]["N"],
            "Replay mismatch",
        )
    return packet


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    check(not args.out.exists(), "Choose a new filename")
    dump(args.out, export(args.run, args.fit))
