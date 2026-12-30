import unittest

import torch

from lib.eval.eval_utils import batch_compute_similarity_transform_torch


class ProcrustesTest(unittest.TestCase):
    def test_layout_independent_of_batch_size(self):
        rng = torch.Generator().manual_seed(7)
        for batch_size in (1, 2, 3, 5):
            source = torch.randn(batch_size, 14, 3, generator=rng)
            rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
            target = 1.5 * (source @ rotation) + torch.tensor([1., 2., 3.])
            for transposed in (False, True):
                with self.subTest(batch_size=batch_size, transposed=transposed):
                    x, y = source, target
                    if transposed:
                        x, y = x.transpose(1, 2), y.transpose(1, 2)
                    aligned = batch_compute_similarity_transform_torch(x, y)
                    torch.testing.assert_close(aligned, y, atol=1e-5, rtol=1e-5)
