from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence

PROBE_COLUMNS = ("loss_score", "min_k_score", "zlib_score", "lowercase_score")


def binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must be non-empty and equally sized")
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC requires both classes")

    ordered = sorted(zip(scores, labels, strict=True), key=lambda item: item[0])
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2
        positive_rank_sum += average_rank * sum(label for _, label in ordered[index:end])
        index = end

    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("values must not be empty")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def stratified_bootstrap_auc(
    labels: Sequence[int],
    scores: Sequence[float],
    samples: int,
    seed: int,
) -> tuple[float, float]:
    grouped = {
        label: [
            score
            for current_label, score in zip(labels, scores, strict=True)
            if current_label == label
        ]
        for label in (0, 1)
    }
    if not grouped[0] or not grouped[1]:
        raise ValueError("bootstrap requires both classes")
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        negative = [rng.choice(grouped[0]) for _ in grouped[0]]
        positive = [rng.choice(grouped[1]) for _ in grouped[1]]
        bootstrap_labels = [0] * len(negative) + [1] * len(positive)
        estimates.append(binary_auroc(bootstrap_labels, negative + positive))
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def evaluate_probe_records(
    records: Iterable[dict[str, object]],
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, object]]:
    rows = list(records)
    results: list[dict[str, object]] = []
    for analysis in ("all", "quality_screened"):
        selected = rows if analysis == "all" else [row for row in rows if row["quality_pass"]]
        grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
        for row in selected:
            grouped[int(row["round"])].append(row)

        for round_number, round_rows in sorted(grouped.items()):
            labels = [1 if row["label"] == "member" else 0 for row in round_rows]
            member_count = sum(labels)
            nonmember_count = len(labels) - member_count
            if not member_count or not nonmember_count:
                continue
            for probe_index, probe in enumerate(PROBE_COLUMNS):
                scores = [float(row[probe]) for row in round_rows]
                auc = binary_auroc(labels, scores)
                ci_low, ci_high = stratified_bootstrap_auc(
                    labels,
                    scores,
                    samples=bootstrap_samples,
                    seed=seed + 1000 * round_number + probe_index,
                )
                results.append(
                    {
                        "analysis": analysis,
                        "round": round_number,
                        "probe": probe,
                        "auroc": round(auc, 6),
                        "ci_95_low": round(ci_low, 6),
                        "ci_95_high": round(ci_high, 6),
                        "n_member": member_count,
                        "n_non_member": nonmember_count,
                    }
                )
    return results
