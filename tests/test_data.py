import unittest

from mia_paraphrase.data import build_length_matched_split, normalize_text


class DataTests(unittest.TestCase):
    def test_normalize_text_collapses_whitespace(self):
        self.assertEqual(
            normalize_text("  controlled\n  membership   labels "),
            "controlled membership labels",
        )

    def test_split_is_balanced_unique_and_deterministic(self):
        texts = [f"sample {index} " + "word " * (10 + index) for index in range(12)]
        first = build_length_matched_split(texts, 4, 10, 30, seed=7)
        second = build_length_matched_split(texts, 4, 10, 30, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(sum(sample.label == "member" for sample in first), 4)
        self.assertEqual(sum(sample.label == "non_member" for sample in first), 4)
        self.assertEqual(len({sample.text_sha256 for sample in first}), 8)
        self.assertEqual({sample.pair_id for sample in first}, {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
