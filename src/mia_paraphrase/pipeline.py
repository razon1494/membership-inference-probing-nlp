from __future__ import annotations

import gc
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .config import ExperimentConfig
from .data import build_length_matched_split, load_source_texts, summarize_split
from .evaluation import evaluate_probe_records
from .io_utils import read_jsonl, write_csv, write_json, write_jsonl
from .probes import score_text
from .training import fine_tune_target, load_target_model, save_pretrained_target
from .transforms import ParaphraseEvaluator


def prepare(config: ExperimentConfig, output_dir: Path) -> None:
    texts, fingerprint = load_source_texts(
        config.dataset_name,
        config.dataset_config,
        config.dataset_split,
        config.text_field,
    )
    samples = build_length_matched_split(
        texts=texts,
        samples_per_class=config.samples_per_class,
        min_words=config.min_words,
        max_words=config.max_words,
        seed=config.seed,
    )
    write_jsonl(output_dir / "split.jsonl", [sample.as_dict() for sample in samples])
    summary = summarize_split(samples)
    summary["dataset"] = {
        "name": config.dataset_name,
        "config": config.dataset_config,
        "split": config.dataset_split,
        "fingerprint": fingerprint,
    }
    write_json(output_dir / "split_summary.json", summary)


SHARED_FILES = (
    "split.jsonl",
    "split_summary.json",
    "transformed_texts.jsonl",
    "transformation_manifest.json",
)


def copy_shared_artifacts(source_dir: Path, output_dir: Path) -> None:
    for name in SHARED_FILES:
        source = source_dir / name
        if not source.exists():
            raise FileNotFoundError(f"shared artifact missing: {source}")
        shutil.copy2(source, output_dir / name)


def select_trainer(training_mode: str):
    if training_mode == "standard":
        return fine_tune_target
    if training_mode == "pretrained":
        return save_pretrained_target
    from .dp_training import dp_fine_tune_target

    return dp_fine_tune_target


def train(config: ExperimentConfig, output_dir: Path) -> None:
    split = read_jsonl(output_dir / "split.jsonl")
    members = [str(sample["text"]) for sample in split if sample["label"] == "member"]
    trainer = select_trainer(config.training_mode)
    manifests = []
    for training_seed in config.training_seeds:
        model_dir = output_dir / "target_models" / f"seed_{training_seed}"
        manifests.append(
            trainer(
                members,
                config,
                model_dir=model_dir,
                training_seed=training_seed,
            )
        )
        gc.collect()
    write_json(
        output_dir / "training_manifest.json",
        {"training_seeds": list(config.training_seeds), "runs": manifests},
    )


def transform(config: ExperimentConfig, output_dir: Path) -> None:
    split = read_jsonl(output_dir / "split.jsonl")
    evaluator = ParaphraseEvaluator(config)
    transformed = evaluator.transform_samples(split)
    write_jsonl(output_dir / "transformed_texts.jsonl", transformed)
    write_json(
        output_dir / "transformation_manifest.json",
        {
            "paraphrase_model": config.paraphrase_model,
            "paraphrase_model_commit": evaluator.paraphrase_commit,
            "semantic_model": config.semantic_model,
            "semantic_model_commit": evaluator.semantic_commit,
            "rounds": config.paraphrase_rounds,
            "minimum_generation_ratio": config.minimum_generation_ratio,
            "maximum_generation_ratio": config.maximum_generation_ratio,
            "semantic_similarity_threshold": config.semantic_similarity_threshold,
            "minimum_length_ratio": config.minimum_length_ratio,
            "maximum_length_ratio": config.maximum_length_ratio,
            "generated_rows": len(transformed),
            "quality_pass_rows": sum(bool(row["quality_pass"]) for row in transformed),
        },
    )


def evaluate(config: ExperimentConfig, output_dir: Path) -> None:
    transformed = read_jsonl(output_dir / "transformed_texts.jsonl")
    score_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []

    for training_seed in config.training_seeds:
        model_dir = output_dir / "target_models" / f"seed_{training_seed}"
        model, tokenizer = load_target_model(model_dir)
        seed_score_rows = []
        for row in transformed:
            scores = score_text(
                model,
                tokenizer,
                str(row["transformed_text"]),
                max_tokens=config.max_tokens,
                min_k_percent=config.min_k_percent,
            )
            seed_score_rows.append({"training_seed": training_seed, **row, **scores})
        score_rows.extend(seed_score_rows)

        seed_metrics = evaluate_probe_records(
            seed_score_rows,
            bootstrap_samples=config.bootstrap_samples,
            seed=training_seed,
        )
        baselines = {
            (row["analysis"], row["probe"]): float(row["auroc"])
            for row in seed_metrics
            if row["round"] == 0
        }
        for row in seed_metrics:
            baseline = baselines[(row["analysis"], row["probe"])]
            row["training_seed"] = training_seed
            row["auroc_change_from_round0"] = round(float(row["auroc"]) - baseline, 6)
        metric_rows.extend(seed_metrics)

        del model
        del tokenizer
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    write_csv(output_dir / "probe_scores.csv", score_rows)
    write_csv(output_dir / "metrics.csv", metric_rows)
    summary_rows = summarize_seed_metrics(metric_rows)
    write_csv(output_dir / "metrics_summary.csv", summary_rows)
    write_json(
        output_dir / "run_summary.json",
        {
            "status": "completed",
            "training_seeds": list(config.training_seeds),
            "scored_rows": len(score_rows),
            "metric_rows": len(metric_rows),
            "summary_rows": len(summary_rows),
            "quality_pass_rows_per_seed": sum(bool(row["quality_pass"]) for row in transformed),
            "claim_boundary": "controlled adaptation-set membership only",
        },
    )


def summarize_seed_metrics(metric_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int, str], list[dict[str, object]]] = defaultdict(list)
    for row in metric_rows:
        key = (str(row["analysis"]), int(row["round"]), str(row["probe"]))
        grouped[key].append(row)

    summaries = []
    for (analysis, round_number, probe), rows in sorted(grouped.items()):
        aucs = [float(row["auroc"]) for row in rows]
        changes = [float(row["auroc_change_from_round0"]) for row in rows]
        summaries.append(
            {
                "analysis": analysis,
                "round": round_number,
                "probe": probe,
                "seed_count": len(rows),
                "mean_auroc": round(mean(aucs), 6),
                "sd_auroc": round(stdev(aucs), 6) if len(aucs) > 1 else 0.0,
                "min_auroc": round(min(aucs), 6),
                "max_auroc": round(max(aucs), 6),
                "mean_change_from_round0": round(mean(changes), 6),
                "sd_change_from_round0": (round(stdev(changes), 6) if len(changes) > 1 else 0.0),
            }
        )
    return summaries


def run(config: ExperimentConfig, stage: str = "all") -> None:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.resolved.json", config.as_dict())
    if config.shared_artifacts_dir:
        copy_shared_artifacts(Path(config.shared_artifacts_dir), output_dir)

    stages = {
        "prepare": lambda: prepare(config, output_dir),
        "train": lambda: train(config, output_dir),
        "transform": lambda: transform(config, output_dir),
        "evaluate": lambda: evaluate(config, output_dir),
    }
    if config.shared_artifacts_dir and stage in ("prepare", "transform"):
        raise ValueError("prepare and transform come from shared_artifacts_dir in this config")
    if stage == "all":
        names = ("train", "evaluate") if config.shared_artifacts_dir else tuple(stages)
        for name in names:
            stages[name]()
        return
    stages[stage]()
