import unittest
from types import SimpleNamespace

import numpy as np
import torch

from lib.eval.eval_utils import compute_foot_sliding


class FootSlidingTest(unittest.TestCase):
    def test_exclude_intervals_spanning_missing_frames(self):
        target = torch.zeros(5, 6890, 3)
        # One toe moves more than 1 cm on the final valid interval.
        target[4, 3387, 0] = 0.02
        mask = np.array([True, True, False, True, True])
        pred = torch.zeros(4, 6890, 3)
        pred[:, :, 0] = torch.tensor([0., .002, .102, .105])[:, None]
        sliding = compute_foot_sliding(
            SimpleNamespace(vertices=target), SimpleNamespace(vertices=pred), mask
        )
        np.testing.assert_allclose(sliding, [.002] * 4 + [.003] * 3, atol=1e-7)

    def test_no_consecutive_observations(self):
        target = SimpleNamespace(vertices=torch.zeros(3, 6890, 3))
        for mask in ([False, False, False], [False, True, False], [True, False, True]):
            with self.subTest(mask=mask):
                pred = SimpleNamespace(vertices=torch.zeros(sum(mask), 6890, 3))
                self.assertEqual(compute_foot_sliding(target, pred, np.array(mask)).size, 0)
