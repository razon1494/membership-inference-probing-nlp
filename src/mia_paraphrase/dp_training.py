"""DP-SGD fine-tuning of the target model (Abadi et al., 2016).

Each step draws a Poisson-sampled lot of member texts, clips every example's
gradient to a fixed L2 bound, adds Gaussian noise scaled to that bound, and
divides by the expected lot size. The noise multiplier is calibrated with the
RDP accountant from Opacus so that the whole run spends the target epsilon.

The same loop with clipping and noise switched off is the schedule control:
it isolates what differential privacy changes from what the optimizer
schedule (learning rate, lot size, number of steps) changes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

from .config import ExperimentConfig

NORM_EPSILON = 1e-6


def clip_coefficient(grad_norm: float, max_grad_norm: float) -> float:
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    if grad_norm < 0:
        raise ValueError("grad_norm must be non-negative")
    return min(1.0, max_grad_norm / (grad_norm + NORM_EPSILON))


def training_schedule(
    dataset_size: int, expected_batch_size: int, epochs: float
) -> tuple[float, int]:
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    if not 0 < expected_batch_size <= dataset_size:
        raise ValueError("expected_batch_size must be in (0, dataset_size]")
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    sample_rate = expected_batch_size / dataset_size
    return sample_rate, max(1, round(epochs / sample_rate))


def noise_multiplier_for(
    target_epsilon: float, delta: float, sample_rate: float, steps: int
) -> float:
    from opacus.accountants.utils import get_noise_multiplier

    return float(
        get_noise_multiplier(
            target_epsilon=target_epsilon,
            target_delta=delta,
            sample_rate=sample_rate,
            steps=steps,
            accountant="rdp",
        )
    )


def spent_epsilon(noise_multiplier: float, sample_rate: float, steps: int, delta: float) -> float:
    from opacus.accountants import RDPAccountant

    accountant = RDPAccountant()
    accountant.history = [(noise_multiplier, sample_rate, steps)]
    return float(accountant.get_epsilon(delta=delta))


def poisson_lot(dataset_size: int, sample_rate: float, generator) -> list[int]:
    import torch

    mask = torch.rand(dataset_size, generator=generator) < sample_rate
    return mask.nonzero().flatten().tolist()


def private_gradient(
    params: Sequence,
    example_losses: Sequence[Callable[[], object]],
    max_grad_norm: float,
    noise_multiplier: float,
    expected_batch_size: int,
    generator,
) -> list:
    """Return the noisy mean of clipped per-example gradients; params are not modified."""
    import torch

    totals = [torch.zeros_like(param) for param in params]
    for loss_fn in example_losses:
        grads = torch.autograd.grad(loss_fn(), params, allow_unused=True)
        grads = [
            torch.zeros_like(param) if grad is None else grad
            for grad, param in zip(grads, params, strict=True)
        ]
        norm = math.sqrt(sum(float(grad.float().pow(2).sum()) for grad in grads))
        coefficient = clip_coefficient(norm, max_grad_norm)
        for total, grad in zip(totals, grads, strict=True):
            total.add_(grad, alpha=coefficient)

    noise_std = noise_multiplier * max_grad_norm if noise_multiplier > 0 else 0.0
    return [
        (total + noise_std * torch.randn(total.shape, generator=generator).to(total.device))
        / expected_batch_size
        for total in totals
    ]


def dp_fine_tune_target(
    member_texts: Sequence[str],
    config: ExperimentConfig,
    model_dir: Path,
    training_seed: int,
) -> dict[str, object]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(training_seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.target_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config.target_model).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.train()

    encoded = [
        {
            key: value.to(device)
            for key, value in tokenizer(
                text, truncation=True, max_length=config.max_tokens, return_tensors="pt"
            ).items()
        }
        for text in member_texts
    ]
    sample_rate, steps = training_schedule(
        len(encoded), config.dp_expected_batch_size, config.dp_epochs
    )
    is_private = config.training_mode == "dp_sgd"
    noise_multiplier = (
        noise_multiplier_for(config.dp_target_epsilon, config.dp_delta, sample_rate, steps)
        if is_private
        else 0.0
    )
    max_grad_norm = config.dp_max_grad_norm if is_private else math.inf

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.dp_learning_rate, weight_decay=0.0)
    generator = torch.Generator().manual_seed(training_seed)
    lot_sizes: list[int] = []
    step_losses: list[float] = []

    def example_loss(batch):
        output = model(**batch, labels=batch["input_ids"])
        step_losses.append(float(output.loss.detach()))
        return output.loss

    for _ in range(steps):
        lot = poisson_lot(len(encoded), sample_rate, generator)
        lot_sizes.append(len(lot))
        grads = private_gradient(
            params,
            [lambda batch=encoded[index]: example_loss(batch) for index in lot],
            max_grad_norm=max_grad_norm,
            noise_multiplier=noise_multiplier,
            expected_batch_size=config.dp_expected_batch_size,
            generator=generator,
        )
        for param, grad in zip(params, grads, strict=True):
            param.grad = grad
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    tail = step_losses[-max(1, len(step_losses) // 5) :]
    return {
        "base_model": config.target_model,
        "training_mode": config.training_mode,
        "training_seed": training_seed,
        "member_examples": len(encoded),
        "optimizer": "AdamW",
        "learning_rate": config.dp_learning_rate,
        "epochs": config.dp_epochs,
        "expected_batch_size": config.dp_expected_batch_size,
        "sample_rate": sample_rate,
        "steps": steps,
        "mean_lot_size": sum(lot_sizes) / len(lot_sizes),
        "max_grad_norm": max_grad_norm if is_private else None,
        "noise_multiplier": noise_multiplier,
        "target_epsilon": config.dp_target_epsilon if is_private else None,
        "delta": config.dp_delta if is_private else None,
        "spent_epsilon": (
            spent_epsilon(noise_multiplier, sample_rate, steps, config.dp_delta)
            if is_private
            else None
        ),
        "accountant": "opacus RDP" if is_private else None,
        "final_fifth_mean_example_loss": sum(tail) / len(tail),
        "device": device,
    }
