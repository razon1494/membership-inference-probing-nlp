import json
import tempfile
import unittest
from pathlib import Path

from mia_paraphrase.config import ExperimentConfig


class ConfigTests(unittest.TestCase):
    def test_config_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(ExperimentConfig().as_dict()), encoding="utf-8")
            loaded = ExperimentConfig.from_json(path)
        self.assertEqual(loaded.seed, 1494)
        self.assertEqual(loaded.training_seeds, (1494, 1495, 1496))
        self.assertEqual(loaded.samples_per_class, 100)

    def test_config_rejects_invalid_min_k(self):
        with self.assertRaisesRegex(ValueError, "min_k_percent"):
            ExperimentConfig(min_k_percent=0).validate()


if __name__ == "__main__":
    unittest.main()
