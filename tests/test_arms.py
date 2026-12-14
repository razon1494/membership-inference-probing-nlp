import math
import unittest

from mia_paraphrase.arms import token_weighted_perplexity, utility_by_seed


class UtilityTests(unittest.TestCase):
    def test_perplexity_weights_texts_by_token_count(self):
        rows = [{"mean_nll": 1.0, "token_count": 3}, {"mean_nll": 2.0, "token_count": 1}]
        self.assertAlmostEqual(token_weighted_perplexity(rows), math.exp(5 / 4))

    def test_rejects_empty_rows(self):
        with self.assertRaisesRegex(ValueError, "token"):
            token_weighted_perplexity([])

    def test_utility_uses_only_original_texts_and_splits_by_label(self):
        rows = [
            {
                "training_seed": "7",
                "round": "0",
                "label": "member",
                "mean_nll": "1.0",
                "token_count": "10",
            },
            {
                "training_seed": "7",
                "round": "0",
                "label": "non_member",
                "mean_nll": "2.0",
                "token_count": "10",
            },
            {
                "training_seed": "7",
                "round": "1",
                "label": "member",
                "mean_nll": "9.0",
                "token_count": "10",
            },
        ]
        [summary] = utility_by_seed(rows)
        self.assertEqual(summary["training_seed"], 7)
        self.assertAlmostEqual(summary["member_perplexity"], round(math.exp(1.0), 4))
        self.assertAlmostEqual(summary["held_out_perplexity"], round(math.exp(2.0), 4))


if __name__ == "__main__":
    unittest.main()
