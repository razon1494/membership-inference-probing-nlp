# Controlled pilot results

This directory contains compact evidence from the configured pilot. Raw passages, transformed texts, token-level scores, and model checkpoints remain excluded from Git.

![Mean AUROC by paraphrase round](auroc_by_round.svg)

## Reading the result

The fixed evaluation set contains 100 adaptation members and 100 length-matched non-members. Three target models were independently adapted with seeds 1494, 1495, and 1496. The split and paraphrases were held fixed, so the reported SD measures target-training variation—not data-selection variation.

All four passive signals weakened after paraphrasing in the all-sample analysis. The decline was also present in the quality-screened sensitivity analysis. This supports a narrow robustness observation within the controlled setup; it does not establish evasion of pretraining-data detection in general.

## Files

- [`pilot_metrics_by_seed.csv`](pilot_metrics_by_seed.csv): seed-level AUROC, stratified-bootstrap 95% intervals, sample counts, and change from round 0.
- [`pilot_metrics_summary.csv`](pilot_metrics_summary.csv): mean, sample SD, and range across training seeds.
- [`paraphrase_quality.csv`](paraphrase_quality.csv): retention, embedding similarity, and length ratio by class and round.
- [`run_manifest.json`](run_manifest.json): dataset fingerprint, configuration hash, model revisions, and claim boundary.

The complete run can be regenerated with the repository configuration. Do not commit model checkpoints, raw downloaded datasets, or generated passages; `artifacts/` is intentionally ignored.
