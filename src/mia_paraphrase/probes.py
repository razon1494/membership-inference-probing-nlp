from __future__ import annotations

import math
import zlib
from collections.abc import Sequence


def min_k_mean(values: Sequence[float], percent: int) -> float:
    if not values:
        raise ValueError("values must not be empty")
    if not 1 <= percent <= 100:
        raise ValueError("percent must be between 1 and 100")
    k = max(1, math.ceil(len(values) * percent / 100))
    return sum(sorted(values)[:k]) / k


def perplexity(mean_nll: float) -> float:
    return math.exp(min(float(mean_nll), 20.0))


def zlib_membership_score(text: str, mean_nll: float) -> float:
    compressed_bits = 8 * len(zlib.compress(text.encode("utf-8")))
    return compressed_bits / perplexity(mean_nll)


def token_log_probabilities(model, tokenizer, text: str, max_tokens: int) -> list[float]:
    import torch

    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens)
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    if encoded["input_ids"].shape[1] < 2:
        raise ValueError("text produces fewer than two tokens")

    with torch.inference_mode():
        logits = model(**encoded).logits[:, :-1, :]
    targets = encoded["input_ids"][:, 1:]
    log_probs = torch.log_softmax(logits, dim=-1)
    selected = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return selected.detach().cpu().flatten().tolist()


def score_text(
    model, tokenizer, text: str, max_tokens: int, min_k_percent: int
) -> dict[str, float]:
    original_log_probs = token_log_probabilities(model, tokenizer, text, max_tokens)
    lowercase_log_probs = token_log_probabilities(model, tokenizer, text.lower(), max_tokens)

    mean_nll = -sum(original_log_probs) / len(original_log_probs)
    lowercase_nll = -sum(lowercase_log_probs) / len(lowercase_log_probs)
    original_ppl = perplexity(mean_nll)
    lowercase_ppl = perplexity(lowercase_nll)

    return {
        "loss_score": -mean_nll,
        "min_k_score": min_k_mean(original_log_probs, min_k_percent),
        "zlib_score": zlib_membership_score(text, mean_nll),
        "lowercase_score": lowercase_ppl / original_ppl,
        "mean_nll": mean_nll,
        "token_count": float(len(original_log_probs)),
    }
