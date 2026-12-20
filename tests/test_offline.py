"""Contract and numerical tests using only bundled aggregates."""

import math
import unittest
from statistics import mean

from budgeted.allocation import History, plan
from budgeted.archive import (
    collect,
    contrast,
    csv_rows,
    history_at,
    pilot,
    replay_series,
    review_metrics,
    table_metrics,
    training_diagnostics,
)
from budgeted.io import DATA, read


class Scheduling(unittest.TestCase):
    def setUp(self):
        self.priors = read(DATA / "review_prior.json")
        self.p = pilot(self.priors, 3911, "DF")

    def test_zero_inventory_and_ties(self):
        self.assertEqual(plan("DF", History(), History()), (8, 8, 8, 8))
        self.assertEqual(plan("DI", History(), self.p), (8, 6, 12, 6))
        # A large equal-rate tie among three groups leaves two extra seats for lower IDs.
        h = History((0, 0, 0, 32), (0, 0, 0, 32))
        self.assertEqual(plan("DI", h, History()), (11, 11, 10, 0))
        fast = History((1, 1, 1, 1), (0, 0, 1, 0))
        self.assertEqual(plan("DI", h, fast), (13, 12, 7, 0))

    def test_causal_changes(self):
        h = History((18, 10, 24, 12), (3, 6, 12, 6))
        self.assertEqual(plan("DF", h, self.p), (18, 7, 0, 7))
        self.assertEqual(plan("DF", h, self.p, quota=(1, 1, 2, 1)), (13, 4, 11, 4))
        self.assertEqual(plan("DS", h, self.p), plan("DS", History(h.attempted), self.p))
        static = History((15, 12, 25, 12), (3, 6, 13, 6))
        self.assertEqual(plan("DS", static, self.p), (8, 6, 12, 6))
        for weights in [(0, 1, 1, 1), (-1, 1, 1, 1), (1, math.nan, 1, 1)]:
            with self.assertRaises(ValueError):
                plan("DF", h, self.p, quota=weights)

    def test_atomic_cutoff(self):
        trace = [{"t": 17.5, "tried": (8,) * 4, "counts": (1, 2, 3, 4)}, {"t": 17.50001}]
        self.assertEqual(history_at(trace, 17.5).balanced, 4)
        self.assertEqual(history_at(trace, 17.499).balanced, 0)
        self.assertEqual(history_at(trace, -1), History())

    def test_short_timed_runs_have_no_fixed_cut(self):
        rows = [dict(r, finish_s="18") for r in csv_rows("review_batches.csv") if r["batch"] == "0"]
        cfg = read(DATA / "reviews.json")
        stats = review_metrics(rows, self.priors, cfg, expected=None)["stats"]
        self.assertEqual(stats["DF"]["Q"], 0)
        self.assertNotIn("fixed", stats["DF"])
        with self.assertRaises(ValueError):
            review_metrics(rows, self.priors, cfg)

    def test_group_isolation_and_broad(self):
        h = History()
        with self.assertRaises(ValueError):
            h.advance((8,) * 4, (9, 0, 0, 0))
        self.assertEqual(h.advance((8,) * 4, (9, 7, 0, 0), broad=True).passed, (9, 7, 0, 0))
        with self.assertRaises(ValueError):
            h.advance((8,) * 4, (9, 8, 0, 0), broad=True)
        self.assertEqual(h, History())

    def test_missing_stream_repeated_batch_invalid_plan(self):
        rows = list(csv_rows("review_batches.csv"))
        with self.assertRaises(ValueError):
            review_metrics(
                [r for r in rows if r["policy"] != "HU"], self.priors, read(DATA / "reviews.json")
            )
        block = [r for r in rows if r["policy"] == "DF" and r["decode"] == "41101"]
        for broken in (block[:-1], block[:2] + block[1:], [dict(block[0], ask0=7)] + block[1:]):
            with self.assertRaises(ValueError):
                replay_series(broken, "DF", self.p)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = collect()

    def test_pair_before_mean(self):
        r = self.data["review"]
        self.assertEqual((r["total"], r["on_time"]), (22272, 19968))
        deltas = [x["arms"]["DF"]["Q"] - x["arms"]["DS"]["Q"] for x in r["runs"]]
        self.assertEqual(deltas, [8, 4, 24, 24, 12, 16, 56, 52, 32])
        self.assertEqual(
            r["stats"]["DF"]["Q"], mean(4 * min(x["arms"]["DF"]["counts"]) for x in r["runs"])
        )
        self.assertEqual(r["stats"]["DF"]["once"], 524 / 9)
        self.assertEqual(r["stats"]["DU"]["once"], r["stats"]["DU"]["Q"])
        self.assertLess(r["stats"]["DF"]["once"], r["stats"]["DU"]["once"])
        self.assertEqual(r["runs"][0]["arms"]["DS"]["counts"], (26, 35, 48, 25))

    def test_all_blocks(self):
        group = self.data["table"]["time40"]
        self.assertAlmostEqual(contrast(group)["reduction"], 8.69, places=2)
        self.assertEqual(contrast(group)["wins"], 8)
        linear = contrast(group, "linear")
        self.assertEqual(linear["wins"], 4)
        self.assertTrue(linear["low"] < 0 < linear["high"])
        self.assertEqual(max(x["k"] for t in self.data["table"].values() for x in t.values()), 19)
        self.assertAlmostEqual(contrast(self.data["table"]["buy40"])["reduction"], 0.75, places=2)

    def test_corrupt_cells(self):
        rows = list(csv_rows("table_runs.csv"))
        cfg = read(DATA / "tables.json")
        for changed in (
            rows[1:],
            [rows[0], *rows],
            [dict(rows[0], k="21")],
            [dict(rows[0], risk="nan")],
        ):
            with self.assertRaises(ValueError):
                table_metrics(changed, cfg)

    def test_repeat_accounting(self):
        repeat = self.data["repeat"]
        self.assertEqual((repeat["total"], repeat["on_time"]), (23168, 20864))
        stats = repeat["stats"]
        self.assertEqual(stats["DF"]["Q"], 1220 / 9)
        self.assertEqual(stats["DS"]["Q"], 968 / 9)
        self.assertEqual(stats["DI"]["Q"], 136)
        self.assertLess(stats["DF"]["once"], stats["DU"]["once"])
        for run in repeat["runs"]:
            self.assertGreater(run["arms"]["DF"]["Q"], run["arms"]["DS"]["Q"])

    def test_training_trace(self):
        fits = self.data["training"]
        self.assertEqual([f["first"]["grad_norm"] for f in fits], [23, 1, None])
        self.assertEqual([f["first"]["loss"] for f in fits], [24, 2, None])
        self.assertEqual([f["same_digest"] for f in fits], [False, False, True])
        rows = list(csv_rows("training.csv"))
        for changed in (rows[1:], [rows[0], *rows], [dict(rows[0], grad_norm="nan"), *rows[1:]]):
            with self.assertRaises(ValueError):
                training_diagnostics(
                    changed,
                    read(DATA / "review_training.json"),
                    read(DATA / "repeat.json")["training"],
                    read(DATA / "reviews.json"),
                )


if __name__ == "__main__":
    unittest.main()
