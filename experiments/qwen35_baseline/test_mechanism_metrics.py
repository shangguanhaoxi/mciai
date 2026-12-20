import unittest

import numpy as np

from mechanism_metrics import FIVE_LABELS, class_margins, class_predictions, class_summary


class FiveClassMetricsTests(unittest.TestCase):
    def test_binary_or_five_margin(self):
        np.testing.assert_array_equal(class_margins([[0, -3]]), [[3, -3]])
        data = np.array([[1000.0, 0.0, -1.0, -2.0, -4.0]])
        np.testing.assert_allclose(class_margins(data), class_margins(data + 4000.0))
        self.assertGreater(class_margins(data)[0][0], 990)

    def test_missing_class_is_undefined_and_reported(self):
        labels = FIVE_LABELS
        rows = class_summary(
            ["BCA", "PA", "PA"], [[0, 3, 0, 1, 0], [0, 1, 0, 3, 0], [0, 4, 0, 3, 0]], labels
        )
        by_label = {r["label"]: r for r in rows}
        self.assertEqual(by_label["ACC"]["support"], 0)
        self.assertIsNone(by_label["ACC"]["auroc"])
        self.assertEqual(by_label["macro"]["evaluable_classes"], 2)
        self.assertEqual(by_label["PA"]["most_confused_with"], "BCA")
        self.assertEqual(by_label["macro"]["recall"], 0.75)

    def test_equal_scores_are_ties_not_first_label(self):
        self.assertEqual(list(class_predictions([[0] * 5], FIVE_LABELS)), ["TIE"])
