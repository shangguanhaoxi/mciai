import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from mechanism_metrics import FIVE_LABELS

from mechanism_followups import (
    OBJECTIVE_COLUMNS,
    make_residual_patch,
    read_sign_annotations,
    run_activation_patching,
    run_objective_signs,
    summarize_activation_rows,
)


class Tensor(np.ndarray):
    device = "cpu"

    def clone(self):
        return self.copy()

    def float(self):
        return self.astype(np.float32)

    def to(self, dtype):
        return self.astype(dtype)


def tensor(value, dtype, **_):
    return np.asarray(value, dtype=dtype).view(Tensor)


class Layer:
    hook = None

    def register_forward_hook(self, hook):
        self.hook = hook
        return SimpleNamespace(remove=lambda: setattr(self, "hook", None))


def case(case_id, subtype="BCA"):
    return SimpleNamespace(case_id=case_id, patient_id="patient-" + case_id, target=True,
                           subtype=subtype, gland="must-not-be-in-prompt",
                           clinical="must-not-be-in-prompt", report="must-not-be-in-prompt")


class FollowupTests(unittest.TestCase):
    def test_residual_patch_only_touches_decision_position_and_removes_hook(self):
        layer = Layer()
        runtime = SimpleNamespace(layers=[layer], torch=SimpleNamespace(
            as_tensor=tensor, float32=np.float32))
        source = np.array([8.0, 24.0])
        hidden = tensor(np.arange(12).reshape(2, 3, 2), np.float32)
        batch = {"input_ids": np.zeros((2, 3))}
        patch = make_residual_patch(source, 1, 0.5)
        with patch(runtime, batch, ((1,), (1, 2)), {}) as _:
            modified, sentinel = layer.hook(layer, (), (hidden, "preserve"))
            self.assertEqual(sentinel, "preserve")
            np.testing.assert_equal(modified[:, (0, 2), :], hidden[:, (0, 2), :])
            np.testing.assert_allclose(modified[:, 1, :], 0.5 * hidden[:, 1, :] + 0.5 * source)
            self.assertIsNot(modified, hidden)
        self.assertIsNone(layer.hook)
        with self.assertRaisesRegex(RuntimeError, "did not run"):
            with patch(runtime, batch, ((1,), (1, 2)), {}):
                pass
        self.assertIsNone(layer.hook)
        with self.assertRaisesRegex(ValueError, "share"):
            with patch(runtime, batch, ((1,), (2,)), {}):
                pass
        with make_residual_patch(source, 1, 0)(runtime, batch, ((1,), (1,)), {}):
            self.assertIsNone(layer.hook)

    def test_activation_results_include_control_and_per_case_output(self):
        class Runtime:
            layers = [None] * 32
            calls = 0

            def run_case(self, c, *, capture, intervention=None):
                self.calls += 1
                direction = 1 if c.subtype == "BCA" else -1
                score = direction * (-1 if intervention is None else 2)
                if intervention is not None and capture:
                    raise AssertionError("Patched forwards should not capture probe state")
                return SimpleNamespace(margin=score, scores=(score, 0),
                                       states=np.zeros((32, 2)) if capture else None)

        runtime = Runtime()
        rows, summaries = run_activation_patching(
            runtime, [case("b"), case("p", "PA")], layers=(24,), lambdas=(0, 0.5))
        self.assertEqual(len(rows), 4)
        self.assertEqual(runtime.calls, 4)  # One clean call per case, reused at lambda 0.
        self.assertEqual([r["endpoint_auroc"] for r in summaries], [0.0, 1.0])
        self.assertEqual(summaries[1]["delta_auroc"], 1.0)
        self.assertEqual(summaries[1]["mean_bca_delta"], 3.0)

    def test_five_class_activation_all_glands_and_pooled_without_extra_forward(self):
        class Runtime:
            candidates = FIVE_LABELS
            layers = [None] * 32
            calls = 0

            def run_case(self, c, *, capture, intervention=None):
                self.calls += 1
                # Clean outputs tie; patched outputs separate the fabricated truth.
                scores = np.zeros(len(FIVE_LABELS))
                if intervention is not None:
                    scores[FIVE_LABELS.index(c.subtype)] = 3.0
                return SimpleNamespace(scores=scores,
                                       states=np.zeros((32, 2)) if capture else None)

        runtime = Runtime()
        cohorts = {"validation": [case("v-" + label, label) for label in FIVE_LABELS[:2]],
                   "test": [case("t-" + label, label) for label in FIVE_LABELS[2:]]}
        all_rows = []
        for split, cohort in cohorts.items():
            for c in cohort:
                c.gland, c.target = "SMG", False  # Must still be included.
            rows, summary = run_activation_patching(
                runtime, cohort, split=split, layers=(24,), lambdas=(0, 0.5))
            self.assertEqual({row["split"] for row in rows}, {split})
            self.assertEqual({row["gland"] for row in rows}, {"SMG"})
            self.assertEqual({r["label"] for r in summary}, {*FIVE_LABELS, "macro"})
            self.assertEqual(rows[0]["prediction"], "TIE")
            self.assertAlmostEqual(rows[1]["acc_ovr_margin"],
                                   float(rows[1]["acc_logprob"] - np.log(4.0))
                                   if rows[1]["truth"] == "ACC" else
                                   -float(np.log(3.0 + np.exp(3.0))))
            all_rows.extend(rows)
        self.assertEqual(runtime.calls, 2 * len(FIVE_LABELS))
        pooled = summarize_activation_rows(all_rows, FIVE_LABELS, split="pooled_exploratory")
        row = next(r for r in pooled if r["label"] == "macro" and r["weight"] == 0.5)
        self.assertEqual(runtime.calls, 2 * len(FIVE_LABELS))
        self.assertEqual((row["cases"], row["split"], row["auroc"], row["recall"]),
                         (5, "pooled_exploratory", 1.0, 1.0))
        self.assertEqual(row["delta_auroc"], 0.5)

    def write_csv(self, directory, rows):
        path = Path(directory) / "signs.csv"
        with path.open("w") as handle:
            writer = csv.writer(handle)
            writer.writerow(OBJECTIVE_COLUMNS)
            writer.writerows(rows)
        return path

    def test_objective_scores_use_image_only_and_counterbalanced_answers(self):
        class Runtime:
            protocol = "dual-v1"
            calls = []

            def run_messages(self, messages, candidates, *, modalities):
                self.calls.append(messages)
                assert candidates == ("A", "B")
                assert len(messages[1]["content"]) == 2
                item, prompt = messages[1]["content"]
                assert modalities == ("bmode",)
                assert item["type"] == "image"
                assert "must-not-be-in-prompt" not in str(messages)
                sign_direction = 1 if item["image"] == "pos" else -1
                option_direction = 1 if "A=是" in prompt["text"] else -1
                return SimpleNamespace(margin=3.0 + sign_direction * option_direction)

        with TemporaryDirectory() as d:
            path = self.write_csv(d, [
                ("pos", "test", "margin_clear", "true", "assessable", "1"),
                ("neg", "test", "margin_clear", "true", "assessable", "0"),
                ("skip", "test", "margin_clear", "true", "not_assessable", ""),
            ])
            runtime = Runtime()
            cases = [case("pos"), case("neg"), case("skip")]
            rows, stats = run_objective_signs(runtime, cases, path,
                                              image_loader=lambda c, _m: c.case_id)
            self.assertEqual(len(runtime.calls), 4)
            self.assertEqual([row["yes_margin"] for row in rows], [1.0, -1.0, None])
            self.assertEqual(stats[0]["not_assessable"], 1)
            self.assertEqual(stats[0]["auroc"], 1.0)
            self.assertEqual(stats[0]["accuracy"], 1.0)
            runtime.protocol = "single"
            _, stats = run_objective_signs(runtime, cases, path,
                                           image_loader=lambda c, _m: c.case_id)
            self.assertEqual(len(runtime.calls), 4)
            self.assertEqual(stats[0]["unsupported"], 3)
            self.assertIsNone(stats[0]["accuracy"])

    def test_objective_checks_actual_split_and_pools_without_reinferring(self):
        class Runtime:
            protocol = "dual-v1"
            calls = 0

            def run_messages(self, messages, candidates, *, modalities):
                self.calls += 1
                item, prompt = messages[1]["content"]
                direction = 1.0 if item["image"] == "v" else -1.0
                direction *= 1.0 if "A=是" in prompt["text"] else -1.0
                return SimpleNamespace(margin=direction)

        cases = [case("v"), case("t")]
        mapping = {"v": "validation", "t": "test"}
        rows = [
            ("v", "validation", "color_flow_present", "true", "assessable", "1"),
            ("t", "test", "color_flow_present", "true", "assessable", "0"),
        ]
        with TemporaryDirectory() as d:
            path = self.write_csv(d, rows)
            runtime = Runtime()
            values, summary = run_objective_signs(
                runtime, cases, path, split_by_case=mapping, pooled=True,
                image_loader=lambda c, _m: c.case_id)
            self.assertEqual(runtime.calls, 4)
            self.assertEqual({row["split"] for row in values}, set(mapping.values()))
            by_split = {row["split"]: row for row in summary}
            self.assertIsNone(by_split["validation"]["auroc"])
            self.assertIsNone(by_split["test"]["auroc"])
            self.assertEqual(by_split["pooled_exploratory"]["auroc"], 1.0)
            values, _ = run_objective_signs(
                runtime, cases, path, split_by_case=mapping, selected_splits=("test",),
                image_loader=lambda c, _m: c.case_id)
            self.assertEqual([row["case_id"] for row in values], ["t"])
            self.assertEqual(runtime.calls, 6)
            # The nonselected row is not trusted blindly or mislabeled.
            path = self.write_csv(d, [
                ("v", "test", "color_flow_present", "true", "assessable", "1"), rows[1],
            ])
            with self.assertRaisesRegex(ValueError, "matching split"):
                run_objective_signs(runtime, cases, path, split_by_case=mapping,
                                    selected_splits=("test",))

    def test_objective_rejects_unverified_and_non_heldout_rows(self):
        with TemporaryDirectory() as d:
            for row, regex in [
                (("a", "test", "margin_clear", "false", "assessable", "1"), "not human"),
                (("b", "test", "margin_clear", "true", "assessable", "1"), "held-out"),
                (("a", "train", "margin_clear", "true", "assessable", "1"), "held-out"),
                (("a", "test", "margin_clear", "true", "not_assessable", "0"), "visibility"),
            ]:
                with self.subTest(row=row), self.assertRaisesRegex(ValueError, regex):
                    read_sign_annotations(self.write_csv(d, [row]), {"a"})


if __name__ == "__main__":
    unittest.main()
