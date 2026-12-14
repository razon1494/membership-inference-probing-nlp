from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .config import ExperimentConfig


def fine_tune_target(
    member_texts: Iterable[str],
    config: ExperimentConfig,
    model_dir: Path,
    training_seed: int,
) -> dict[str, object]:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(training_seed)
    tokenizer = AutoTokenizer.from_pretrained(config.target_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config.target_model)
    model.config.pad_token_id = tokenizer.pad_token_id

    dataset = Dataset.from_dict({"text": list(member_texts)})

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=config.max_tokens,
            return_special_tokens_mask=True,
        )

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    arguments = TrainingArguments(
        output_dir=str(model_dir),
        overwrite_output_dir=True,
        num_train_epochs=config.training_epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        save_strategy="no",
        logging_steps=10,
        report_to="none",
        seed=training_seed,
        data_seed=training_seed,
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=tokenized,
        data_collator=collator,
        processing_class=tokenizer,
    )
    result = trainer.train()
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    return {
        "base_model": config.target_model,
        "base_model_commit": getattr(model.config, "_commit_hash", None),
        "training_seed": training_seed,
        "member_examples": len(tokenized),
        "epochs": config.training_epochs,
        "training_loss": result.training_loss,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


def save_pretrained_target(
    member_texts: Iterable[str],
    config: ExperimentConfig,
    model_dir: Path,
    training_seed: int,
) -> dict[str, object]:
    """Save the base model untouched: a reference arm with no membership signal."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.target_model)
    model = AutoModelForCausalLM.from_pretrained(config.target_model)
    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    return {
        "base_model": config.target_model,
        "training_mode": "pretrained",
        "training_seed": training_seed,
        "member_examples": len(list(member_texts)),
    }


def load_target_model(model_dir: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return model, tokenizer
