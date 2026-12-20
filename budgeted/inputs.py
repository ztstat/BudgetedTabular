"""Validate local research inputs. Only --download contacts the public sources."""

import argparse
import shutil
from pathlib import Path
from urllib.request import urlopen

from .io import DATA, check, checked, read


def entries():
    cfg = read(DATA / "reviews.json")
    url = f"https://huggingface.co/{cfg['base']}/resolve/{cfg['commit']}"
    tab = read(DATA / "sources.json")
    yield "tables", "shoppers.zip", tab["shoppers"]["url"], tab["shoppers"]["sha256"]
    yield (
        "reviews",
        "reviews.parquet",
        f"https://huggingface.co/datasets/{cfg['data_repo']}/resolve/{cfg['data_rev']}/data/train-00000-of-00001.parquet",
        cfg["data_sha256"],
    )
    for file, key in [
        ("config.json", "config"),
        ("tokenizer.json", "tokenizer"),
        ("model.safetensors", "weights"),
    ]:
        yield "reviews", "qwen/" + file, f"{url}/{file}", cfg[key + "_sha256"]
    yield (
        "reviews",
        "qwen/generation_config.json",
        f"{url}/generation_config.json",
        tab["generation_config_sha256"],
    )


def ensure(dest, url, digest, download):
    if dest.exists():
        checked(dest, digest)
        return
    check(
        download,
        f"Missing {dest.name}. Supply a local file or use --download after reviewing terms.",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    check(not tmp.exists(), "Partial file exists. Inspect it or choose another directory.")
    with urlopen(url, timeout=120) as response, tmp.open("xb") as stream:
        shutil.copyfileobj(response, stream)
    checked(tmp, digest)
    tmp.rename(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=["tables", "reviews", "all"])
    ap.add_argument("--dir", type=Path, default=Path("inputs"))
    ap.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing public inputs after checking applicable terms",
    )
    args = ap.parse_args()
    for group, name, url, digest in entries():
        if args.group in ("all", group):
            ensure(args.dir / name, url, digest, args.download)
            print(name, "SHA-256 OK")


if __name__ == "__main__":
    main()
