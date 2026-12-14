import unittest

from mia_paraphrase.evaluation import binary_auroc, stratified_bootstrap_auc
from mia_paraphrase.pipeline import summarize_seed_metrics


class EvaluationTests(unittest.TestCase):
    def test_binary_auroc_perfect_and_reversed(self):
        labels = [0, 0, 1, 1]
        self.assertAlmostEqual(binary_auroc(labels, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(binary_auroc(labels, [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_binary_auroc_handles_ties(self):
        self.assertAlmostEqual(binary_auroc([0, 1], [0.5, 0.5]), 0.5)

    def test_bootstrap_is_seeded(self):
        labels = [0, 0, 0, 1, 1, 1]
        scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        first = stratified_bootstrap_auc(labels, scores, 20, 3)
        second = stratified_bootstrap_auc(labels, scores, 20, 3)
        self.assertEqual(first, second)

    def test_seed_summary_reports_variability(self):
        rows = [
            {
                "analysis": "all_samples",
                "round": 0,
                "probe": "loss",
                "auroc": 0.8,
                "auroc_change_from_round0": 0.0,
            },
            {
                "analysis": "all_samples",
                "round": 0,
                "probe": "loss",
                "auroc": 0.9,
                "auroc_change_from_round0": 0.0,
            },
        ]
        summary = summarize_seed_metrics(rows)
        self.assertEqual(summary[0]["seed_count"], 2)
        self.assertAlmostEqual(summary[0]["mean_auroc"], 0.85)
        self.assertGreater(summary[0]["sd_auroc"], 0)


if __name__ == "__main__":
    unittest.main()
