from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

TRAINING_MODES = ("standard", "dp_sgd", "schedule_control", "pretrained")


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 1494
    training_seeds: tuple[int, ...] = (1494, 1495, 1496)
    dataset_name: str = "Salesforce/wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    dataset_split: str = "train"
    text_field: str = "text"
    samples_per_class: int = 100
    min_words: int = 40
    max_words: int = 80
    target_model: str = "distilbert/distilgpt2"
    training_epochs: int = 3
    learning_rate: float = 5e-5
    train_batch_size: int = 2
    max_tokens: int = 256
    paraphrase_model: str = "humarin/chatgpt_paraphraser_on_T5_base"
    paraphrase_prefix: str = "paraphrase: "
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    paraphrase_rounds: int = 2
    minimum_generation_ratio: float = 0.90
    maximum_generation_ratio: float = 1.15
    semantic_similarity_threshold: float = 0.80
    minimum_length_ratio: float = 0.75
    maximum_length_ratio: float = 1.25
    min_k_percent: int = 20
    bootstrap_samples: int = 2000
    output_dir: str = "artifacts"
    # "standard": the original Trainer fine-tuning; "dp_sgd": DP-SGD fine-tuning;
    # "schedule_control": the DP-SGD loop with clipping and noise off;
    # "pretrained": the untrained base model, as a no-membership reference.
    training_mode: str = "standard"
    dp_target_epsilon: float = 8.0
    dp_delta: float = 1e-3
    dp_max_grad_norm: float = 1.0
    dp_expected_batch_size: int = 20
    dp_epochs: float = 10.0
    dp_learning_rate: float = 5e-4
    # Reuse the split and screened paraphrases of an earlier run so every arm
    # is scored on identical texts.
    shared_artifacts_dir: str = ""

    @classmethod
    def from_json(cls, path: str | Path) -> ExperimentConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "training_seeds" in data:
            data["training_seeds"] = tuple(data["training_seeds"])
        config = cls(**data)
        config.validate()
        return config

    def validate(self) -> None:
        if self.samples_per_class < 2:
            raise ValueError("samples_per_class must be at least 2")
        if not self.training_seeds or len(set(self.training_seeds)) != len(self.training_seeds):
            raise ValueError("training_seeds must be non-empty and unique")
        if not 1 <= self.min_k_percent <= 100:
            raise ValueError("min_k_percent must be between 1 and 100")
        if not 0 <= self.semantic_similarity_threshold <= 1:
            raise ValueError("semantic_similarity_threshold must be in [0, 1]")
        if self.min_words <= 0 or self.max_words < self.min_words:
            raise ValueError("word-count bounds are invalid")
        if self.minimum_length_ratio <= 0:
            raise ValueError("minimum_length_ratio must be positive")
        if self.maximum_length_ratio < self.minimum_length_ratio:
            raise ValueError("length-ratio bounds are invalid")
        if self.minimum_generation_ratio <= 0:
            raise ValueError("minimum_generation_ratio must be positive")
        if self.maximum_generation_ratio < self.minimum_generation_ratio:
            raise ValueError("generation-ratio bounds are invalid")
        if self.training_mode not in TRAINING_MODES:
            raise ValueError(f"training_mode must be one of {TRAINING_MODES}")
        if self.training_mode == "dp_sgd":
            if self.dp_target_epsilon <= 0:
                raise ValueError("dp_target_epsilon must be positive")
            if not 0 < self.dp_delta < 1:
                raise ValueError("dp_delta must be in (0, 1)")
            if self.dp_max_grad_norm <= 0:
                raise ValueError("dp_max_grad_norm must be positive")
        if not 0 < self.dp_expected_batch_size <= self.samples_per_class:
            raise ValueError("dp_expected_batch_size must be in (0, samples_per_class]")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)
