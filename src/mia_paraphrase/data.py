from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from statistics import mean


@dataclass(frozen=True)
class Sample:
    sample_id: str
    pair_id: int
    label: str
    word_count: int
    text_sha256: str
    text: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def build_length_matched_split(
    texts: Iterable[str],
    samples_per_class: int,
    min_words: int,
    max_words: int,
    seed: int,
) -> list[Sample]:
    """Create auditable same-pool member/non-member pairs.

    Adjacent passages after word-count sorting form a pair. Class assignment within
    each pair is randomized, so neither class systematically receives the longer text.
    """
    unique: dict[str, str] = {}
    for raw_text in texts:
        text = normalize_text(raw_text)
        word_count = len(text.split())
        if min_words <= word_count <= max_words:
            unique.setdefault(text_sha256(text), text)

    needed = 2 * samples_per_class
    if len(unique) < needed:
        raise ValueError(
            f"Only {len(unique)} unique passages satisfy the filters; {needed} are required."
        )

    rng = random.Random(seed)
    candidates = list(unique.values())
    rng.shuffle(candidates)
    candidates = sorted(candidates[:needed], key=lambda value: len(value.split()))

    samples: list[Sample] = []
    for pair_id in range(samples_per_class):
        first, second = candidates[2 * pair_id : 2 * pair_id + 2]
        if rng.random() < 0.5:
            first, second = second, first
        for label, text in (("member", first), ("non_member", second)):
            digest = text_sha256(text)
            samples.append(
                Sample(
                    sample_id=f"{label}-{digest[:12]}",
                    pair_id=pair_id,
                    label=label,
                    word_count=len(text.split()),
                    text_sha256=digest,
                    text=text,
                )
            )

    validate_split(samples, samples_per_class)
    return samples


def validate_split(samples: list[Sample], samples_per_class: int) -> None:
    labels = [sample.label for sample in samples]
    if labels.count("member") != samples_per_class:
        raise ValueError("member count does not match configuration")
    if labels.count("non_member") != samples_per_class:
        raise ValueError("non-member count does not match configuration")
    hashes = [sample.text_sha256 for sample in samples]
    if len(hashes) != len(set(hashes)):
        raise ValueError("duplicate text hashes cross the controlled split")


def summarize_split(samples: list[Sample]) -> dict[str, object]:
    summary: dict[str, object] = {"total": len(samples), "duplicate_hashes": False}
    for label in ("member", "non_member"):
        lengths = [sample.word_count for sample in samples if sample.label == label]
        summary[label] = {
            "count": len(lengths),
            "mean_words": round(mean(lengths), 3),
            "min_words": min(lengths),
            "max_words": max(lengths),
        }
    pair_gaps = []
    for pair_id in sorted({sample.pair_id for sample in samples}):
        lengths = [sample.word_count for sample in samples if sample.pair_id == pair_id]
        pair_gaps.append(abs(lengths[0] - lengths[1]))
    summary["matching"] = {
        "mean_absolute_pair_gap_words": round(mean(pair_gaps), 3),
        "max_absolute_pair_gap_words": max(pair_gaps),
    }
    return summary


def load_source_texts(
    dataset_name: str,
    dataset_config: str,
    dataset_split: str,
    text_field: str,
) -> tuple[list[str], str | None]:
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, dataset_config, split=dataset_split)
    if text_field not in dataset.column_names:
        raise KeyError(f"Dataset has no text field named {text_field!r}")
    texts = [value for value in dataset[text_field] if isinstance(value, str)]
    return texts, getattr(dataset, "_fingerprint", None)
