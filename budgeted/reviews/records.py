"""Data boundaries, content-addressed inputs and the Qwen row grammar."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from tokenizers import Tokenizer

from ..io import DATA, check, checked, read

DESIGN = DATA / "reviews.json"
C = read(DESIGN)
DEPTS = ["Dresses", "Tops"]
CLASSES = ["Dresses", "Blouses", "Knits", "Fine gauge", "Sweaters"]
CELLS = [(d, y) for d in DEPTS for y in (0, 1)]


def base_dir(path):
    """The caller supplies a local snapshot. No automatic downloads or remote code."""
    base = Path(path)
    for file, tag in [
        ("model.safetensors", "weights"),
        ("tokenizer.json", "tokenizer"),
        ("config.json", "config"),
    ]:
        checked(base / file, C[tag + "_sha256"])
    checked(
        base / "generation_config.json", read(DATA / "sources.json")["generation_config_sha256"]
    )
    return base


def isolate(pieces):
    """Reject leakage even when Python runs with optimizations enabled."""
    for x, z in combinations(pieces.values(), 2):
        for k in ("row_id", "clothing_id"):
            check(set(x[k]).isdisjoint(z[k]), f"Overlap in {k}")
        check(set(x.review_text.str.lower()).isdisjoint(z.review_text.str.lower()), "Text overlap")


def split(path):
    frame = pd.read_parquet(checked(path, C["data_sha256"]))
    frame = frame.loc[frame.department_name.isin(DEPTS)].dropna(subset=["review_text"]).copy()
    for col in ("review_text", "title"):
        frame[col] = frame[col].fillna("[missing]").str.replace(r"\s+", " ", regex=True).str.strip()
    frame = frame.loc[frame.review_text.str.len() > 0]
    frame = frame.loc[~frame.review_text.str.lower().duplicated()].copy()

    def partition(df, frac, seed):
        g = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
        a, b = next(g.split(df, groups=df.clothing_id))
        return df.iloc[a].copy(), df.iloc[b].copy()

    a, b, c, d = C["split"]
    rest, old = partition(frame, 0.17, a)
    train, gate = partition(rest, 0.2, b)
    train, holdout = partition(train, 0.22, c)
    train, shadow = partition(train, 0.25, d)
    pieces = {"train": train, "gate": gate, "shadow": shadow, "holdout": holdout, "quarantine": old}

    check([len(x) for x in pieces.values()] == C["split_sizes"], "Unexpected product split")
    check(sum(map(len, pieces.values())) == len(frame), "Rows lost in split")
    isolate(pieces)
    return pieces


def sample(train):
    # Successive PPS without replacement. The 6:1 ratio controls draw weights.
    w = np.where(train.rating == 3, C["rating3_weight"], 1.0)
    ix = np.random.default_rng(C["sample_seed"]).choice(
        len(train), C["sft_n"], replace=False, p=w / w.sum()
    )
    return train.iloc[ix].copy()


def manifest(parts):
    return {
        k: {
            "n": len(x),
            "product_ids": sorted(set(map(int, x.clothing_id))),
            "row_ids": list(map(int, x.row_id)),
        }
        for k, x in parts.items()
    }


def three(df):
    return df.loc[df.rating == 3].copy()


def cell(df, i):
    d, y = CELLS[i]
    return df.loc[(df.department_name == d) & (df.recommended_ind == y)]


class Grammar:
    """Encode each segment separately so the same token boundary can be reused at inference."""

    def __init__(self, base):
        self.t = Tokenizer.from_file(str(Path(base) / "tokenizer.json"))
        self.bos = self.one("<|endoftext|>")
        self.eos = self.one("<|im_end|>")
        self.labels = [self.one(x) for x in (" No", " Yes")]
        self.classes = [self.one(" " + x) for x in "ABCDE"]
        self.digits = [self.one(str(i)) for i in range(10)]
        self.to_class = self.ids("\nClass:")
        self.to_age = self.ids("\nAge: ")
        self.to_title = self.ids("\nTitle:")
        self.to_body = self.ids("\nReview:")
        self.contexts = [
            [self.bos] + self.ids(f"Department: {d}\nRating: 3/5\nRecommended:") for d in DEPTS
        ]
        check(len(self.contexts[0]) == len(self.contexts[1]), "Invalid context grammar")

    def ids(self, s):
        return self.t.encode(s, add_special_tokens=False).ids

    def one(self, s):
        x = self.ids(s)
        check(len(x) == 1, "Expected a single grammar token")
        return x[0]

    def encode(self, r):
        x = [self.bos] + self.ids(
            f"Department: {r.department_name}\nRating: {int(r.rating)}/5\nRecommended:"
        )
        age = self.ids(str(int(r.age)))
        check(len(age) == 2 and 18 <= r.age <= 99, "Age outside grammar")
        fields = (
            [self.labels[int(r.recommended_ind)]]
            + self.to_class
            + [self.classes[CLASSES.index(r.class_name)]]
            + self.to_age
            + age
            + self.to_title
        )
        title = self.ids(" " + r.title)[: C["title"]]
        body = (self.ids(" " + r.review_text) + [self.eos])[: C["body"]]
        target = fields + title + self.to_body + body
        return x + target, [-100] * len(x) + target

    def excerpt(self, text):
        return self.t.decode(self.ids(" " + text)[: C["body"]]).strip()
