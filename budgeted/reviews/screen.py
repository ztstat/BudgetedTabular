"""Screen generated reviews using lexical checks and a product-disjoint classifier."""

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .records import C


def classifier():
    return make_pipeline(
        TfidfVectorizer(min_df=2, sublinear_tf=True, ngram_range=(1, 2)),
        LogisticRegression(C=3.0, class_weight="balanced", max_iter=500, random_state=5),
    )


def words(s):
    return re.findall(r"[a-z]+", s.lower())


def grams(w, n):
    return list(zip(*(w[j:] for j in range(n))))


class Verifier:
    def __init__(self, grammar, gate, train):
        self.clf = classifier().fit(
            [grammar.excerpt(s) for s in gate.review_text], gate.recommended_ind
        )
        self.bank = {a for s in train.review_text for a in grams(words(s), C["copy_n"])}

    def verify(self, rows, seen):
        # All methods pool by the decoded group, ignoring the requested sign in the main evaluation.
        scores = self.clf.decision_function([r["body"] for r in rows])
        accepted = np.zeros(4, dtype=int)
        for row, score in zip(rows, scores):
            i = row["group"]
            w = words(row["body"])
            rep = grams(w, C["repeat_n"])
            flags = {
                "short": len(w) < C["min_words"],
                "repeated": len(rep) != len(set(rep)),
                "overlap": any(z in self.bank for z in grams(w, C["copy_n"])),
                "disagrees": bool(score * (2 * (i % 2) - 1) <= 0),
                "duplicate": tuple(w) in seen,
            }
            ok = not any(flags.values())
            if ok:
                seen.add(tuple(w))
                accepted[i] += 1
            row.update(margin=float(score), ok=ok, flags=flags)
        return accepted
