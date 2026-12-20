"""Patient-free checks for selective stock Qwen attention intervention."""

import csv
import math
import tempfile
import unittest

import numpy as np
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mechanism_attention import (
    GAMMAS, attention_intervention, biased_causal_mask, dose_bias, image_token_masks, run_attention,
)

try:
    import torch
except ImportError:
    torch = None


class AttentionDoseTests(unittest.TestCase):
    def test_odds_bias_is_monotone_and_zero_is_mask(self):
        logits = [2.0, -4.0, 0.5]
        for target in (0, 1):
            p = []
            for gamma in GAMMAS:
                scores = [math.exp(x + (dose_bias(gamma) if target == i else 0)) for i, x in enumerate(logits)]
                p.append(scores[target] / sum(scores))
            self.assertEqual(p[0], 0)
            self.assertEqual(p, sorted(p))
            self.assertAlmostEqual(p[2], math.exp(logits[target]) / sum(map(math.exp, logits)))
        for invalid in (-1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                dose_bias(invalid)

    def test_scan_exports_and_does_not_score_gamma_one_repeatedly(self):
        class FakeRuntime:
            forwards = 0

            def run_case(self, case, *, intervention=None, capture=True):
                self.forwards += 1
                if intervention is not None:
                    with intervention(self, None, None, None):
                        pass
                return SimpleNamespace(margin=float(case.subtype == "BCA"))

        @contextmanager
        def fake_intervention(_rt, _batch, _positions, _masks, *, layers, modality, gamma):
            yield SimpleNamespace(summary=lambda: {
                layer: {"mean_target_attention_mass": gamma / (1 + gamma), "measured_queries": 1}
                for layer in layers
            })

        rows = [SimpleNamespace(case_id=str(i), patient_id=str(i), subtype=label)
                for i, label in enumerate(("BCA", "PA"))]
        args = SimpleNamespace(protocol="dual-v1", attention_layers=[16, 20], attention_joint=True)
        with tempfile.TemporaryDirectory() as temp, patch("mechanism_attention.attention_intervention", fake_intervention):
            runtime = FakeRuntime()
            result = run_attention(runtime, rows, args, Path(temp))
            self.assertEqual(result["attention_groups"], [[16], [20], [16, 20]])
            self.assertEqual(result["attention_backend_parity_mismatches"], 0)
            self.assertEqual(runtime.forwards, 2 * (1 + 2 + 2 * 3 * 5))
            with (Path(temp) / "attn_dose_response.csv").open() as stream:
                results = list(csv.DictReader(stream))
            self.assertEqual(len(results), 2 * 3 * len(GAMMAS))
            self.assertTrue(all(float(row["endpoint_auroc"]) == 1 for row in results))
            self.assertIn("<svg", (Path(temp) / "attn_dose_response.svg").read_text())


    def test_five_class_dose_partitions_and_pooled_export_without_forward_repeats(self):
        from mechanism_metrics import FIVE_LABELS, class_margins

        class FiveRuntime:
            candidates = tuple(FIVE_LABELS)
            forwards = 0

            def run_case(self, case, *, intervention=None, capture=True):
                self.forwards += 1
                if intervention is not None:
                    with intervention(self, None, None, None):
                        pass
                scores = -np.arange(len(self.candidates), dtype=float)
                scores[self.candidates.index(case.subtype)] += 10
                return SimpleNamespace(scores=tuple(scores))

        @contextmanager
        def fake_intervention(_rt, _batch, _positions, _masks, *, layers, modality, gamma):
            yield SimpleNamespace(summary=lambda: {
                layer: {"mean_target_attention_mass": gamma / (1 + gamma), "measured_queries": 1}
                for layer in layers
            })

        def cases(prefix, labels):
            return [SimpleNamespace(case_id=f"{prefix}{i}", patient_id=f"{prefix}{i}", subtype=label)
                    for i, label in enumerate(labels)]

        def read(path):
            with path.open() as stream:
                return list(csv.DictReader(stream))

        test = cases("t", FIVE_LABELS)
        val = cases("v", FIVE_LABELS[:2])
        args = SimpleNamespace(protocol="dual-v1", attention_layers=[16], attention_joint=False, eval_split="both")
        with tempfile.TemporaryDirectory() as temp, patch("mechanism_attention.attention_intervention", fake_intervention):
            runtime = FiveRuntime()
            out = Path(temp)
            result = run_attention(runtime, test, args, out, validation_cases=val)
            expected_calls = (len(test) + len(val)) * (1 + 2 + 2 * (len(GAMMAS) - 1))
            self.assertEqual(runtime.forwards, expected_calls)
            self.assertEqual(result["attention_by_split"]["test"]["cases"], len(test))
            self.assertEqual(result["attention_by_split"]["validation"]["cases"], len(val))
            for name in ("test", "validation", "pooled_exploratory"):
                summary = read(out / name / "attn_dose_response.csv")
                self.assertEqual(len(summary), 2 * len(GAMMAS) * (len(FIVE_LABELS) + 1))
                self.assertEqual({row["label"] for row in summary}, set(FIVE_LABELS) | {"macro"})
                self.assertEqual({row["split"] for row in summary}, {name})
                macro = [row for row in summary if row["label"] == "macro"]
                self.assertTrue(all(float(row["auroc"]) == 1 for row in macro))
                if name == "validation":
                    unsupported = [row for row in summary if row["label"] in set(FIVE_LABELS[2:])]
                    self.assertTrue(all(row["recall"] == "" and row["auroc"] == "" for row in unsupported))
                raw = read(out / name / "attn_dose_cases.csv")
                for row in raw:
                    self.assertEqual(row["truth"], row["predicted"])
                    scores = np.array([float(row[f"score_{label}"]) for label in FIVE_LABELS])
                    stored = np.array([float(row[f"margin_{label}"]) for label in FIVE_LABELS])
                    np.testing.assert_allclose(class_margins(scores), stored)
                self.assertIn("<svg", (out / name / "attn_dose_response.svg").read_text())
            pooled = read(out / "pooled_exploratory" / "attn_dose_cases.csv")
            self.assertEqual({row["split"] for row in pooled}, {"test", "validation"})
            before = runtime.forwards
            with self.assertRaisesRegex(ValueError, "disjoint"):
                run_attention(runtime, test, args, out, validation_cases=test[:1])
            self.assertEqual(runtime.forwards, before)


@unittest.skipUnless(torch is not None, "CPU torch unavailable")
class AttentionTensorTests(unittest.TestCase):
    def test_mask_changes_only_target_cells_and_does_not_mutate_shared_mask(self):
        causal = torch.zeros(6, 6).masked_fill(torch.ones(6, 6, dtype=torch.bool).triu(1), -100.0)
        causal[:, 0] = -100.0  # padding key
        mask = causal[None, None, ...]
        selected = [((4, 5), torch.tensor([1, 2])), ((4,), torch.tensor([2, 3]))]
        self.assertIs(biased_causal_mask(mask, shape=(2, 6), selected=selected, bias=0), mask)
        out = biased_causal_mask(mask, shape=(2, 6), selected=selected, bias=math.log(2))
        expected = mask.expand(2, -1, -1, -1).clone()
        expected[0, 0, 4:6, 1:3] = math.log(2)
        expected[1, 0, 4, 2:4] = math.log(2)
        torch.testing.assert_close(out, expected)
        self.assertEqual(mask[0, 0, 4, 1].item(), 0.0)
        blocked = biased_causal_mask(mask, shape=(2, 6), selected=selected, bias=-math.inf)
        self.assertTrue(torch.isneginf(blocked[1, 0, 4, 2:4]).all())
        self.assertEqual(blocked[1, 0, 4, 5], -100.0)
        self.assertEqual(blocked[1, 0, 4, 0], -100.0)
        with self.assertRaisesRegex(RuntimeError, "causally visible"):
            biased_causal_mask(mask, shape=(2, 6), selected=[((1,), torch.tensor([5]))], bias=1.0)

    def test_tiny_qwen_runs_stock_attention_restores_backend_and_hooks(self):
        try:
            from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
        except ImportError as exc:
            self.skipTest(f"Qwen3.5 transformers unavailable: {exc}")

        config = Qwen3_5Config(
            image_token_id=52, video_token_id=53, vision_start_token_id=54, vision_end_token_id=55,
            text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=16,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                             linear_num_key_heads=2, linear_num_value_heads=2,
                             linear_key_head_dim=8, linear_value_head_dim=8,
                             layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 4),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=40, num_heads=4, patch_size=2,
                               temporal_patch_size=1, spatial_merge_size=2, out_hidden_size=32, num_position_embeddings=16),
        )
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            torch.manual_seed(72)
            model = Qwen3_5ForConditionalGeneration(config).eval()
            ids = torch.tensor([[5, 54, 52, 55, 8, 54, 52, 55, 9, 2], [5, 54, 52, 55, 8, 54, 52, 55, 9, 0]])
            batch = dict(input_ids=ids, attention_mask=ids.ne(0).long(), mm_token_type_ids=ids.eq(52).long(),
                         image_grid_thw=torch.tensor([[1, 2, 2]] * 4), pixel_values=torch.randn(16, 12))
            runtime = SimpleNamespace(model=model, layers=model.model.language_model.layers)
            masks = image_token_masks(batch, 52, 2)
            self.assertEqual(masks["bmode"].nonzero().tolist(), [[0, 2], [1, 2]])
            self.assertEqual(masks["cdfi"].nonzero().tolist(), [[0, 6], [1, 6]])
            with self.assertRaisesRegex(ValueError, "run length"):
                image_token_masks(dict(batch, image_grid_thw=torch.tensor([[1, 4, 2]] * 4)), 52, 2)
            text_config = model.config.text_config
            old_backend = text_config._attn_implementation
            module = runtime.layers[15].self_attn
            before = len(module._forward_hooks), len(module._forward_pre_hooks)
            masses = []
            with torch.inference_mode():
                native = model(**batch, use_cache=False).logits
                for gamma in GAMMAS:
                    with attention_intervention(runtime, batch, ((8, 9), (8,)), masks, layers=(16,),
                                                modality="bmode", gamma=gamma) as trace:
                        logits = model(**batch, use_cache=False).logits
                    self.assertEqual(trace.summary()[16]["measured_queries"], 3)
                    masses.append(trace.summary()[16]["mean_target_attention_mass"])
                    if gamma == 1:
                        torch.testing.assert_close(logits, native, atol=1e-5, rtol=1e-5)
                self.assertEqual(masses[0], 0.0)
                self.assertEqual(masses, sorted(masses))
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    with attention_intervention(runtime, batch, ((8, 9), (8,)), masks, layers=(16,),
                                                modality="cdfi", gamma=0):
                        raise RuntimeError("stop")
                self.assertEqual(text_config._attn_implementation, old_backend)
                self.assertEqual((len(module._forward_hooks), len(module._forward_pre_hooks)), before)
                torch.testing.assert_close(model(**batch, use_cache=False).logits, native)

                # Real Qwen attention with five unequal candidate suffixes and
                # the actual runner's image replication and padding/token masks.
                from mechanism_core import prepare_score_batch

                prompt = {name: value[:1] for name, value in batch.items()
                          if name not in ("image_grid_thw", "pixel_values")}
                prompt["image_grid_thw"] = batch["image_grid_thw"][:2]
                prompt["pixel_values"] = batch["pixel_values"][:8]
                candidate_ids = ((21,), (22, 23, 24), (25,), (26, 27), (28, 29))
                five, pos, _, _, five_masks, _ = prepare_score_batch(
                    torch, prompt, candidate_ids, 0, 52, ("bmode", "cdfi"), 16)
                self.assertEqual(five["input_ids"].shape[0], 5)
                with attention_intervention(runtime, five, pos, five_masks, layers=(16,),
                                            modality="cdfi", gamma=0) as trace:
                    logits = model(**five, use_cache=False).logits
                self.assertTrue(torch.isfinite(logits).all())
                self.assertEqual(trace.summary()[16]["measured_queries"], 9)
                self.assertEqual(trace.summary()[16]["mean_target_attention_mass"], 0.0)
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
