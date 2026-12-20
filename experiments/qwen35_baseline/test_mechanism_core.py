"""Unit tests for candidate alignment and streamed FP32 projection."""
from __future__ import annotations

import unittest

import numpy as np

from mechanism_core import image_token_runs, prepare_score_batch, project_fp32, score_layout

try:
    import torch
except ImportError:
    torch = None


class CandidatePositionTests(unittest.TestCase):
    def test_one_token_candidates_share_predictor(self):
        self.assertEqual(score_layout(4, ((7,), (8,))), (((3,),), ((0,), (0,)), ((7,), (8,))))

    def test_multi_token_candidates_do_not_score_padded_tail(self):
        self.assertEqual(score_layout(4, ((7, 8, 9), (3,))), (((3, 4, 5), (3,)), ((0, 1, 2), (3,)),
                                                               ((7, 8, 9), (3,))))

    def test_five_candidates_with_mixed_prefix_lengths(self):
        ids = ((7,), (8, 9), (10,), (11, 12, 13), (14,))
        positions, indexes, targets = score_layout(4, ids)
        self.assertEqual(positions, ((3,), (3, 4), (3,), (3, 4, 5), (3,)))
        self.assertEqual(indexes, ((0,), (1, 2), (3,), (4, 5, 6), (7,)))
        self.assertEqual(targets, ids)
        all_single = tuple((n,) for n in (7, 8, 9, 10, 11))
        self.assertEqual(score_layout(4, all_single), (((3,),), ((0,),) * 5, all_single))

    def test_image_token_runs_never_merge_slots(self):
        masks = image_token_runs([11, 9, 9, 12, 9, 13], 9, 2)
        self.assertEqual([run.tolist() for run in masks], [[1, 2], [4]])
        with self.assertRaises(ValueError):
            image_token_runs([11, 9, 9, 9, 13], 9, 2)


@unittest.skipIf(torch is None, "CPU PyTorch not installed")
class CoreTensorTests(unittest.TestCase):
    def test_score_batch_preserves_modality_and_causal_padding(self):
        prompt = dict(input_ids=torch.tensor([[1, 9, 9, 2, 9, 3]]),
                      attention_mask=torch.ones(1, 6, dtype=torch.int64),
                      mm_token_type_ids=torch.tensor([[0, 1, 1, 0, 1, 0]]),
                      image_grid_thw=torch.tensor([[1, 2, 4], [1, 2, 2]]),
                      pixel_values=torch.ones(12, 8))
        batch, positions, indexes, targets, masks, _ = prepare_score_batch(
            torch, prompt, ((7, 8, 10), (11,)), 0, 9, ("bmode", "cdfi"), 20)
        self.assertEqual(batch["input_ids"].tolist(), [[1, 9, 9, 2, 9, 3, 7, 8],
                                                        [1, 9, 9, 2, 9, 3, 0, 0]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1] * 8, [1] * 6 + [0] * 2])
        self.assertEqual(batch["image_grid_thw"].tolist(), prompt["image_grid_thw"].tolist() * 2)
        self.assertEqual(batch["pixel_values"].shape, (24, 8))
        self.assertEqual((positions, indexes, targets), (((5, 6, 7), (5,)), ((0, 1, 2), (3,)),
                                                         ((7, 8, 10), (11,))))
        self.assertEqual(masks["bmode"].sum(-1).tolist(), [2, 2])
        self.assertEqual(masks["cdfi"].sum(-1).tolist(), [1, 1])

    def test_fp32_stream_equals_full_projection_for_unequal_candidates(self):
        import torch.nn.functional as F

        torch.manual_seed(7)
        head = torch.nn.Linear(4, 31, bias=True).to(torch.bfloat16)
        hidden = torch.randn(3, 4, 4).to(torch.bfloat16)
        indexes, targets = ((0, 1, 2), (3,), (0,), (2,), (1, 3)), ((10, 30, 4), (29,), (7,), (1,), (9, 2))
        with torch.inference_mode():
            got = project_fp32(torch, torch.nn.Identity(), head, hidden, indexes, targets, 7)
            p = F.linear(hidden.float(), head.weight.float(), head.bias.float()).log_softmax(-1)
            expect = torch.stack((p[:, 0, 10] + p[:, 1, 30] + p[:, 2, 4], p[:, 3, 29], p[:, 0, 7],
                                  p[:, 2, 1], p[:, 1, 9] + p[:, 3, 2]), dim=1).numpy()
        np.testing.assert_allclose(got, expect, rtol=0.0, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
