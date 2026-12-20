"""Small, deterministic integration tests for the optional CPU path."""

import unittest
from importlib.util import find_spec

HAS_ML = all(find_spec(m) for m in ("numpy", "torch", "scipy"))


@unittest.skipUnless(HAS_ML, "Install the tables extra")
class ConditionalSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from budgeted.tables.data import toy
        from budgeted.tables.geometry import geometry, setup
        from budgeted.tables.model import fit
        from budgeted.tables.policy import proposals
        from budgeted.tables.run import random_inputs

        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        cls.train, cls.test, _ = toy()
        cls.model = fit(cls.train, 501, 3)[:2]
        cls.source = setup(cls.train, "time")
        cls.cloud = geometry(cls.train, cls.source)
        cls.catalog = proposals(cls.train, cls.source)
        cls.random = random_inputs(85331, 4, 40)

    def sample(self, arm="gain", rng=None, tape=None, **kw):
        from budgeted.tables.run import sample

        return sample(
            self.model, self.source, self.catalog, self.cloud, arm, rng or self.random, tape, **kw
        )[:2]

    def test_swap_preserves_position_counts_and_own_noise(self):
        import numpy as np

        from budgeted.tables.model import draw
        from budgeted.tables.run import swap

        ids, rows = self.sample()
        tape = swap(ids)
        open_ids, swapped = self.sample("open", tape=tape)
        np.testing.assert_array_equal(ids[[1, 0, 3, 2]], open_ids)
        np.testing.assert_array_equal(np.sort(ids, 0), np.sort(open_ids, 0))
        self.assertTrue(np.any(ids[:, 4:] != open_ids[:, 4:]))
        self.assertTrue(np.any(swapped[:, :, 5:] != swap(rows)[:, :, 5:]))
        for pos in range(0, 40, 4):
            q = slice(pos, pos + 4)
            expected = draw(*self.model, self.catalog[0][tape[:, q]], self.random[1][:, q])
            np.testing.assert_array_equal(expected, swapped[:, q])
        with self.assertRaises(ValueError):
            swap(ids[:3])

    def test_prefix_and_causality(self):
        import numpy as np

        from budgeted.tables.data import header

        events = []
        ids, rows = self.sample(before=lambda j, idx: events.append((j, idx)))
        self.assertEqual([j for j, _ in events], list(range(0, 40, 4)))
        np.testing.assert_array_equal(np.concatenate([a for _, a in events], 1), ids)
        a, b = self.sample(rng=tuple(r[:, :24] for r in self.random))
        np.testing.assert_array_equal(ids[:, :24], a)
        np.testing.assert_array_equal(rows[:, :24], b)
        changed = self.random[1].copy()
        changed[:, 4:] = 1.0 - changed[:, 4:]
        other, new_rows = self.sample(rng=(self.random[0], changed))
        np.testing.assert_array_equal(ids[:, :8], other[:, :8])
        self.assertTrue(np.any(rows[:, 4:8] != new_rows[:, 4:8]))
        np.testing.assert_array_equal(
            header(rows.reshape(-1, 17)), self.catalog[0][ids].reshape(-1, 5)
        )
        for col in (4, 6, 8):
            self.assertTrue((rows[:, :, col + 1][rows[:, :, col] == 0] == 0).all())

    def test_projection(self):
        import numpy as np

        from budgeted.tables.geometry import evaluate, geometry, project, validate

        for w in [[1, -0.1, 0.1], [0.4, 0.4], [np.nan], [1 / 21] * 21]:
            with self.assertRaises(ValueError):
                validate(np.array([w]))
        _, rows = self.sample()
        G = geometry(rows, self.source)
        weights, residual, gap = project(G)
        validate(weights)
        self.assertLess(max(gap), 1e-6)
        np.testing.assert_allclose((weights[:, None, :] @ G)[:, 0], residual, atol=1e-10)
        mse, coef = evaluate(rows, weights, self.source, self.test)
        self.assertTrue(np.isfinite(mse).all() and np.isfinite(coef).all())
        with self.assertRaises(ValueError):
            project(np.array([[[np.nan]]]))

    def test_repeatable_training(self):
        import torch

        from budgeted.tables.model import fit

        net, _, trace = fit(self.train, 501, 3)
        self.assertLess(trace["nll"][-1], trace["nll"][0])
        for p, q in zip(net.parameters(), self.model[0].parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
