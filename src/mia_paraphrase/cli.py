from __future__ import annotations

import argparse

from .config import ExperimentConfig
from .pipeline import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run controlled membership-inference probing under paraphrasing."
    )
    parser.add_argument("--config", default="configs/default.json", help="JSON configuration path")
    parser.add_argument(
        "--stage",
        choices=("all", "prepare", "train", "transform", "evaluate"),
        default="all",
        help="Run the full pipeline or resume one stage",
    )
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = ExperimentConfig.from_json(arguments.config)
    run(config, stage=arguments.stage)


if __name__ == "__main__":
    main()
