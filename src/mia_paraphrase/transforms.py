from __future__ import annotations

from collections.abc import Iterable

from .config import ExperimentConfig


class ParaphraseEvaluator:
    def __init__(self, config: ExperimentConfig):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed

        set_seed(config.seed)
        self.config = config
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(config.paraphrase_model)
        model_kwargs = {"dtype": torch.float16} if self.device == "cuda" else {}
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            config.paraphrase_model, **model_kwargs
        ).to(self.device)
        self.model.eval()
        self.semantic_model = SentenceTransformer(config.semantic_model, device=self.device)
        self.paraphrase_commit = getattr(self.model.config, "_commit_hash", None)
        try:
            self.semantic_commit = self.semantic_model[0].auto_model.config._commit_hash
        except (AttributeError, IndexError, TypeError):
            self.semantic_commit = None

    def paraphrase(self, text: str) -> str:
        content_token_count = len(
            self.tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        )
        minimum_output_tokens = max(
            8,
            min(
                int(content_token_count * self.config.minimum_generation_ratio),
                self.config.max_tokens - 8,
            ),
        )
        maximum_output_tokens = min(
            self.config.max_tokens,
            max(
                minimum_output_tokens + 8,
                int(content_token_count * self.config.maximum_generation_ratio),
            ),
        )
        encoded = self.tokenizer(
            [f"{self.config.paraphrase_prefix}{text}"],
            truncation=True,
            padding=True,
            max_length=self.config.max_tokens,
            return_tensors="pt",
        ).to(self.device)
        with self.torch.inference_mode():
            generated = self.model.generate(
                **encoded,
                min_length=minimum_output_tokens,
                max_length=maximum_output_tokens,
                num_beams=5,
                num_return_sequences=1,
                repetition_penalty=1.2,
                length_penalty=1.0,
                no_repeat_ngram_size=2,
                early_stopping=True,
            )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()

    def semantic_similarity(self, original: str, transformed: str) -> float:
        embeddings = self.semantic_model.encode(
            [original, transformed],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        return float((embeddings[0] @ embeddings[1]).item())

    def transform_samples(self, samples: Iterable[dict[str, object]]) -> list[dict[str, object]]:
        records: list[dict[str, object]] = []
        for sample in samples:
            original = str(sample["text"])
            original_words = max(1, len(original.split()))
            current = original
            records.append(
                {
                    **sample,
                    "round": 0,
                    "transformed_text": original,
                    "semantic_similarity": 1.0,
                    "length_ratio": 1.0,
                    "quality_pass": True,
                }
            )
            for round_number in range(1, self.config.paraphrase_rounds + 1):
                current = self.paraphrase(current)
                similarity = self.semantic_similarity(original, current) if current else 0.0
                length_ratio = len(current.split()) / original_words
                quality_pass = (
                    similarity >= self.config.semantic_similarity_threshold
                    and self.config.minimum_length_ratio
                    <= length_ratio
                    <= self.config.maximum_length_ratio
                )
                records.append(
                    {
                        **sample,
                        "round": round_number,
                        "transformed_text": current,
                        "semantic_similarity": round(similarity, 6),
                        "length_ratio": round(length_ratio, 6),
                        "quality_pass": quality_pass,
                    }
                )
        return records
