"""Optional local HF integration: tiny random Qwen3.5, no checkpoint/data."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
import unittest

import numpy as np

from mechanism_core import MechanismRuntime

try:
    import torch
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
except (ImportError, RuntimeError):
    torch = Qwen3_5Config = Qwen3_5ForConditionalGeneration = None


@unittest.skipIf(Qwen3_5ForConditionalGeneration is None, "Qwen3.5 Torch/Transformers unavailable")
class TinyQwenIntegration(unittest.TestCase):
    def test_frozen_qwen_scores_and_last_step_match_native_head(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        torch.manual_seed(19)
        cfg = Qwen3_5Config(
            text_config=dict(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=32,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0,
                             linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=2,
                             linear_num_value_heads=2, max_position_embeddings=64,
                             rope_parameters=dict(rope_type="default", rope_theta=10000.0,
                                                  mrope_section=[1, 0, 0])),
            vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                               patch_size=2, temporal_patch_size=2, spatial_merge_size=2,
                               out_hidden_size=16, num_position_embeddings=16),
            image_token_id=40, video_token_id=41, vision_start_token_id=42, vision_end_token_id=43,
        )
        cfg._attn_implementation = "sdpa"
        model = Qwen3_5ForConditionalGeneration(cfg).eval()
        runner = MechanismRuntime.__new__(MechanismRuntime)
        runner.torch, runner.protocol = torch, "dual-v1"
        runner.processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
        runner.layers, runner.norm = model.model.language_model.layers, model.model.language_model.norm
        runner.model, runner.head = model, model.get_output_embeddings()
        runner.image_token_id, runner.device, runner.max_prompt_tokens, runner.vocab_chunk = 40, "cpu", 64, 13
        prompt = dict(input_ids=torch.tensor([[1, 42, 40, 43, 5, 42, 40, 43, 6]]),
                      attention_mask=torch.ones(1, 9, dtype=torch.int64),
                      mm_token_type_ids=torch.tensor([[0, 0, 1, 0, 0, 0, 1, 0, 0]]),
                      image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2]]),
                      pixel_values=torch.randn(8, 24))
        ids = ((7, 8), (9,))
        result = runner._forward(prompt, ids, ("bmode", "cdfi"), None, True, True)
        self.assertEqual(result.states.shape, (32, 16))
        self.assertEqual(result.lens_scores.shape, (32, 2))
        np.testing.assert_allclose(result.scores, result.native_scores, rtol=0, atol=1e-5)
        reference = []
        with torch.inference_mode():
            for candidate in ids:
                scores = []
                for n, next_token in enumerate(candidate):
                    args = dict(prompt)
                    if n:
                        args["input_ids"] = torch.cat((prompt["input_ids"], torch.tensor([candidate[:n]])), -1)
                        args["attention_mask"] = torch.ones((1, 9 + n), dtype=torch.int64)
                        args["mm_token_type_ids"] = torch.cat((prompt["mm_token_type_ids"],
                                                              torch.zeros(1, n, dtype=torch.int64)), -1)
                    logits = model(**args, use_cache=False, logits_to_keep=1).logits
                    scores.append(float(logits[0, -1].float().log_softmax(-1)[next_token]))
                reference.append(sum(scores))
        np.testing.assert_allclose(result.scores, reference, rtol=0, atol=1e-5)

        five_ids = ((7, 8), (9,), (10, 11, 12), (13,), (14, 15))
        five = runner._forward(prompt, five_ids, ("bmode", "cdfi"), None, True, True)
        self.assertEqual(five.lens_scores.shape, (32, 5))
        np.testing.assert_allclose(five.scores, five.native_scores, rtol=0, atol=1e-5)
        np.testing.assert_allclose(five.scores[:2], reference, rtol=0, atol=1e-5)
        self.assertRaises(ValueError, lambda: five.margin)

        from mechanism_attention import attention_intervention
        from mechanism_followups import make_residual_patch

        seen = {}
        @contextmanager
        def block_bmode(runtime, batch, positions, masks):
            with attention_intervention(runtime, batch, positions, masks, layers=(16,),
                                        modality="bmode", gamma=0) as trace:
                yield
                seen.update(trace.summary())

        blocked = runner._forward(prompt, ids, ("bmode", "cdfi"), block_bmode, False, False)
        self.assertEqual(seen[16], {"mean_target_attention_mass": 0.0, "measured_queries": 3})
        self.assertNotAlmostEqual(result.margin, blocked.margin, places=7)
        patch = make_residual_patch(result.states[11], 32, 1.0)
        replaced = runner._forward(prompt, ids, ("bmode", "cdfi"), patch, False, False)
        self.assertNotAlmostEqual(result.margin, replaced.margin, places=7)
        clean_again = runner._forward(prompt, ids, ("bmode", "cdfi"), None, False, False)
        np.testing.assert_allclose(result.scores, clean_again.scores, rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
