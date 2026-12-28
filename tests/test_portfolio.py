"""Small fixtures exercise the accounting rules without generating or training a model."""

from copy import deepcopy
from importlib.util import find_spec
import unittest

from budgeted.allocation import History, plan
from budgeted.reviews.portfolio.protocol import PILOT, SCHEDULE
from budgeted.reviews.portfolio.report import FIELDS, evaluate


def fixture(empty=False):
    records = []
    pilot = None
    for seed, policy in SCHEDULE:
        history = History()
        calibration = seed == PILOT
        for j in range(4 if calibration else 5):
            ask = plan("DU" if calibration else policy, history, pilot)
            passed = [0] * 4 if empty else [min(v, i + 2 + j) for i, v in enumerate(ask)]
            history = history.advance(ask, passed)
            stream = (seed if calibration else seed * 100) + j
            row = ["q05", policy, seed, j, stream, 1, "a" * 64, "b" * 64,
                   256, 10, 100, 2, 1, *ask, *passed]
            records.append(dict(zip(FIELDS, map(str, row), strict=True)))
        if calibration:
            pilot = history
    return records


class Counts(unittest.TestCase):
    def test_complete_design(self):
        rows = fixture()
        out = evaluate(rows)
        self.assertEqual(sum(int(r[f"ask{k}"]) for k in range(4) for r in rows), 1568)
        self.assertEqual(len(out["delta"]), 3)
        ds = out["batches"][41101, "DS"]
        df = out["batches"][41101, "DF"]
        self.assertEqual(ds[0]["ask"], df[0]["ask"])
        self.assertNotEqual(ds[1]["ask"], df[1]["ask"])
        self.assertEqual(out["scores"]["DU"], [80, 80, 80])
        self.assertIsNone(evaluate(fixture(True))["pct"])

    def test_invalid_design(self):
        rows = fixture()
        for field, value in [("ask0", 32), ("passed3", 33), ("seed", 5), ("batch", 0),
                             ("seconds", -1), ("train_steps", 255), ("reloaded", 0),
                             ("adapter_sha256", "c" * 64), ("screen_sha256", "d" * 64)]:
            damaged = deepcopy(rows)
            damaged[5][field] = str(value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate(damaged)
        with self.assertRaises(ValueError):
            evaluate(rows[:-1])

    def test_actual_inventory_changes_allocation(self):
        pilot = History((32,) * 4, (16,) * 4)
        a = History((8,) * 4, (0, 4, 5, 6))
        b = History((8,) * 4, (6, 5, 4, 0))
        self.assertEqual(plan("DS", a, pilot), plan("DS", b, pilot))
        self.assertGreater(plan("DF", a, pilot)[0], plan("DF", b, pilot)[0])
        self.assertEqual(plan("DU", a), (8,) * 4)


@unittest.skipUnless(all(find_spec(k) for k in ("torch", "tokenizers", "sklearn", "pandas")),
                     "Install the reviews dependencies")
class NativeFields(unittest.TestCase):
    def test_variable_widths(self):
        import torch
        from types import SimpleNamespace
        from budgeted.reviews.portfolio.native import Direct

        decoder = Direct.__new__(Direct)
        decoder.g = SimpleNamespace(bos=0)
        decoder.device = "cpu"
        decoder.step = lambda x, mask: (torch.zeros(len(x), 50), None)
        labels = [[1], [2, 3], [2, 4]]
        ctx = [[1], [2, 1], [1, 2, 1]]
        x, mask = decoder.padded(ctx)
        self.assertEqual(mask.tolist(), [[0, 0, 1], [0, 1, 1], [1, 1, 1]])
        self.assertEqual(x[0].tolist(), [0, 0, 1])
        chosen = decoder.field(ctx, labels, [[0], [1], [2]])
        self.assertEqual(chosen, [0, 1, 2])
        self.assertEqual(ctx, [[1, 1], [2, 1, 2, 3], [1, 2, 1, 2, 4]])

    def test_mask_and_termination(self):
        from types import SimpleNamespace
        import torch
        from budgeted.reviews.portfolio.native import Direct

        decoder = Direct.__new__(Direct)
        decoder.g = SimpleNamespace(bos=0, stop={8}, t=SimpleNamespace(decode=lambda s: "x" * len(s)))
        decoder.device = "cpu"
        decoder.blocked = torch.zeros(60, dtype=torch.bool)
        decoder.blocked[30] = True
        masks = []

        def step(x, kv, mask):
            masks.append(mask.tolist())
            z = torch.full((len(x), 60), -1000.)
            z[:, 30], z[:, 8] = 5000., 2000.
            return z, None

        decoder.step = step
        rows, _ = decoder.text([[1], [1, 2]], 2)
        self.assertEqual(rows, [("", [8]), ("", [8])])
        self.assertEqual(masks[1], [[0, 1, 1], [1, 1, 1]])
