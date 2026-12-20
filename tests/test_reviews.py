"""Fictional records and stub margins keep screen tests independent of the original corpus."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    all(find_spec(m) for m in ("sklearn", "tokenizers", "pandas")), "Install reviews extra"
)
class ReviewPaths(unittest.TestCase):
    def test_product_isolation(self):
        import pandas as pd

        from budgeted.reviews.records import isolate

        pieces = {
            i: pd.DataFrame({"row_id": [i], "clothing_id": [i], "review_text": [str(i)]})
            for i in (1, 2)
        }
        isolate(pieces)
        for col in ("row_id", "clothing_id", "review_text"):
            with self.assertRaises(ValueError):
                isolate({"a": pieces[1], "b": pieces[2].assign(**{col: pieces[1][col]})})

    def test_screen_state(self):
        from budgeted.reviews.screen import Verifier, grams, words

        screen = Verifier.__new__(Verifier)
        body = "A red button on the cuff came loose when I put this jacket in a small bag"
        positive = {"body": body, "group": 3}
        rows = [
            dict(positive, group=2),
            positive.copy(),
            positive.copy(),
            dict(positive, body="Small bag"),
        ]
        from unittest.mock import Mock

        screen.clf = Mock()
        screen.clf.decision_function.return_value = [1.0] * 4
        screen.bank = set()
        self.assertEqual(screen.verify(rows, set()).tolist(), [0, 0, 0, 1])
        self.assertTrue(rows[0]["flags"]["disagrees"])
        self.assertTrue(rows[1]["ok"])
        self.assertTrue(rows[2]["flags"]["duplicate"])
        self.assertTrue(rows[3]["flags"]["short"])
        screen.bank = set(grams(words(body), 12))
        screen.verify([positive], set())
        self.assertTrue(positive["flags"]["overlap"])
        doubled = dict(positive, body=body + " " + body)
        screen.verify([doubled], set())
        self.assertTrue(doubled["flags"]["repeated"])


class FreshLog(unittest.TestCase):
    def test_adapter_identity(self):
        from budgeted.repeat import check_adapter

        check_adapter({"adapters": {"3911": "a" * 64}}, 3911, "a" * 64)
        for invalid in ({}, {"adapters": {"3911": "b" * 64}}):
            with self.assertRaises(ValueError):
                check_adapter(invalid, 3911, "a" * 64)

    def test_no_late_credit(self):
        from budgeted.reviews.assess import inspect_log

        b = {
            "batch": 0,
            "seed": 1,
            "start_s": 0,
            "finish_s": 2,
            "on_time": False,
            "ask": [8] * 4,
            "passed": [4] * 4,
        }
        log = {"batches": [b], "total_s": 2, "N": 0, "Q": 0, "counts": [0] * 4, "requests": [0] * 4}
        inspect_log(log, "DU", None, 1.99, 1)
        with self.assertRaises(ValueError):
            inspect_log(dict(log, Q=16), "DU", None, 1.99, 1)
