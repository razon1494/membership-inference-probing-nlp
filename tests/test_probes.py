import math
import unittest

from mia_paraphrase.probes import min_k_mean, perplexity, zlib_membership_score


class ProbeTests(unittest.TestCase):
    def test_min_k_mean_uses_lowest_values(self):
        self.assertAlmostEqual(min_k_mean([-1.0, -4.0, -2.0, -3.0], 50), -3.5)

    def test_perplexity_caps_extreme_loss(self):
        self.assertAlmostEqual(perplexity(100.0), math.exp(20.0))

    def test_zlib_membership_score_is_positive(self):
        self.assertGreater(zlib_membership_score("reproducible research " * 8, 2.0), 0)


if __name__ == "__main__":
    unittest.main()
