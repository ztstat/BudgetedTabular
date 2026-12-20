"""Local artifacts, strict inputs and digest verification."""

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    check(sha(path) == expected, f"Checksum mismatch for {Path(path).name}")
    return Path(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, obj):
    text = json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.tolist())
    Path(path).write_text(text + "\n", encoding="utf-8", newline="\n")


def fresh(path):
    path = Path(path)
    check(not path.exists(), f"Output exists. Choose a new directory: {path}")
    path.mkdir(parents=True)
    return path
