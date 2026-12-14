import importlib.util
import math
import unittest

from mia_paraphrase.config import ExperimentConfig
from mia_paraphrase.dp_training import clip_coefficient, training_schedule

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_OPACUS = importlib.util.find_spec("opacus") is not None


class ClipCoefficientTests(unittest.TestCase):
    def test_small_gradients_are_not_scaled(self):
        self.assertEqual(clip_coefficient(0.5, max_grad_norm=1.0), 1.0)

    def test_large_gradients_are_scaled_to_the_bound(self):
        self.assertAlmostEqual(4.0 * clip_coefficient(4.0, max_grad_norm=1.0), 1.0, places=5)

    def test_infinite_bound_disables_clipping(self):
        self.assertEqual(clip_coefficient(1e9, max_grad_norm=math.inf), 1.0)

    def test_rejects_non_positive_bound(self):
        with self.assertRaisesRegex(ValueError, "max_grad_norm"):
            clip_coefficient(1.0, max_grad_norm=0.0)


class TrainingScheduleTests(unittest.TestCase):
    def test_steps_cover_the_requested_epochs(self):
        sample_rate, steps = training_schedule(dataset_size=100, expected_batch_size=20, epochs=10)
        self.assertAlmostEqual(sample_rate, 0.2)
        self.assertEqual(steps, 50)

    def test_rejects_batch_larger_than_dataset(self):
        with self.assertRaisesRegex(ValueError, "expected_batch_size"):
            training_schedule(dataset_size=10, expected_batch_size=20, epochs=1)


class DPConfigTests(unittest.TestCase):
    def test_default_mode_is_standard_fine_tuning(self):
        self.assertEqual(ExperimentConfig().training_mode, "standard")

    def test_rejects_unknown_training_mode(self):
        with self.assertRaisesRegex(ValueError, "training_mode"):
            ExperimentConfig(training_mode="magic").validate()

    def test_rejects_non_positive_epsilon_for_dp(self):
        with self.assertRaisesRegex(ValueError, "dp_target_epsilon"):
            ExperimentConfig(training_mode="dp_sgd", dp_target_epsilon=0.0).validate()


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class PrivateGradientTests(unittest.TestCase):
    def setUp(self):
        import torch

        torch.manual_seed(0)
        self.weight = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        self.inputs = [torch.tensor([3.0, 0.0]), torch.tensor([0.0, 0.1])]

    def example_losses(self):
        return [lambda x=x: (self.weight * x).sum() for x in self.inputs]

    def test_noise_free_gradient_is_mean_of_clipped_example_gradients(self):
        import torch

        from mia_paraphrase.dp_training import private_gradient

        grads = private_gradient(
            [self.weight],
            self.example_losses(),
            max_grad_norm=1.0,
            noise_multiplier=0.0,
            expected_batch_size=2,
            generator=torch.Generator().manual_seed(0),
        )
        # Example 1 has gradient [3, 0] (norm 3) and is clipped to [1, 0];
        # example 2 has gradient [0, 0.1] (norm 0.1) and is kept as is.
        expected = torch.tensor([1.0, 0.1]) / 2
        self.assertTrue(torch.allclose(grads[0], expected, atol=1e-5))
        self.assertIsNone(self.weight.grad)

    def test_noise_scale_matches_multiplier_times_bound(self):
        import torch

        from mia_paraphrase.dp_training import private_gradient

        weight = torch.nn.Parameter(torch.zeros(20_000))
        grads = private_gradient(
            [weight],
            [],
            max_grad_norm=2.0,
            noise_multiplier=1.5,
            expected_batch_size=1,
            generator=torch.Generator().manual_seed(0),
        )
        self.assertAlmostEqual(float(grads[0].std()), 3.0, delta=0.1)

    def test_poisson_lot_has_expected_size_on_average(self):
        import torch

        from mia_paraphrase.dp_training import poisson_lot

        generator = torch.Generator().manual_seed(0)
        sizes = [len(poisson_lot(100, 0.2, generator)) for _ in range(500)]
        self.assertAlmostEqual(sum(sizes) / len(sizes), 20.0, delta=1.0)


@unittest.skipUnless(HAS_TORCH and HAS_OPACUS, "torch and opacus are not installed")
class AccountingTests(unittest.TestCase):
    def test_calibrated_noise_spends_the_target_budget(self):
        from mia_paraphrase.dp_training import noise_multiplier_for, spent_epsilon

        sigma = noise_multiplier_for(target_epsilon=8.0, delta=1e-3, sample_rate=0.2, steps=50)
        epsilon = spent_epsilon(sigma, sample_rate=0.2, steps=50, delta=1e-3)
        self.assertLessEqual(epsilon, 8.0 + 1e-6)
        self.assertGreater(epsilon, 7.0)

    def test_smaller_budget_needs_more_noise(self):
        from mia_paraphrase.dp_training import noise_multiplier_for

        loose = noise_multiplier_for(target_epsilon=8.0, delta=1e-3, sample_rate=0.2, steps=50)
        tight = noise_multiplier_for(target_epsilon=1.0, delta=1e-3, sample_rate=0.2, steps=50)
        self.assertGreater(tight, loose)


if __name__ == "__main__":
    unittest.main()
