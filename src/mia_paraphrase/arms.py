"""Compare training arms (standard, schedule control, DP-SGD, pretrained) on one split.

Privacy is the all-sample AUROC of each probe at each paraphrase round.
Utility is token-weighted perplexity on the original (round-0) texts: on held-out
non-members it measures what fine-tuning taught the model, and on members it
shows how far the model fit its training texts.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import mean, stdev

from .io_utils import write_csv

ROUND_ZERO = 0


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def token_weighted_perplexity(rows: Iterable[dict[str, object]]) -> float:
    rows = list(rows)
    tokens = sum(float(row["token_count"]) for row in rows)
    if tokens <= 0:
        raise ValueError("rows must contain at least one token")
    total_nll = sum(float(row["mean_nll"]) * float(row["token_count"]) for row in rows)
    return math.exp(total_nll / tokens)


def utility_by_seed(score_rows: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    for row in score_rows:
        if int(float(row["round"])) == ROUND_ZERO:
            grouped[(int(float(row["training_seed"])), str(row["label"]))].append(row)
    seeds = sorted({seed for seed, _ in grouped})
    return [
        {
            "training_seed": seed,
            "member_perplexity": round(token_weighted_perplexity(grouped[(seed, "member")]), 4),
            "held_out_perplexity": round(
                token_weighted_perplexity(grouped[(seed, "non_member")]), 4
            ),
        }
        for seed in seeds
    ]


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    return mean(values), (stdev(values) if len(values) > 1 else 0.0)


def summarize_arm(arm: str, output_dir: Path) -> tuple[list[dict], dict]:
    privacy = [
        {"arm": arm, **row}
        for row in read_csv_rows(output_dir / "metrics_summary.csv")
        if row["analysis"] == "all"
    ]
    utility = utility_by_seed(read_csv_rows(output_dir / "probe_scores.csv"))
    member_mean, member_sd = mean_sd([row["member_perplexity"] for row in utility])
    held_mean, held_sd = mean_sd([row["held_out_perplexity"] for row in utility])
    return privacy, {
        "arm": arm,
        "seed_count": len(utility),
        "mean_member_perplexity": round(member_mean, 3),
        "sd_member_perplexity": round(member_sd, 3),
        "mean_held_out_perplexity": round(held_mean, 3),
        "sd_held_out_perplexity": round(held_sd, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare training arms on one split.")
    parser.add_argument("--arm", action="append", required=True, help="name=artifact_dir")
    parser.add_argument("--out", default="results", help="directory for the comparison tables")
    arguments = parser.parse_args()

    privacy_rows: list[dict] = []
    utility_rows: list[dict] = []
    for spec in arguments.arm:
        name, _, directory = spec.partition("=")
        if not name or not directory:
            raise ValueError(f"--arm must be name=artifact_dir, got {spec!r}")
        privacy, utility = summarize_arm(name, Path(directory))
        privacy_rows.extend(privacy)
        utility_rows.append(utility)

    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "dp_defense_privacy.csv", privacy_rows)
    write_csv(out / "dp_defense_utility.csv", utility_rows)


if __name__ == "__main__":
    main()
