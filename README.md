# Controlled Membership-Inference Probing under Iterative Paraphrasing

An experimental framework for measuring whether semantically screened paraphrases weaken passive membership signals in causal language models.

> **Project status:** controlled three-seed pilot complete. The reported evidence concerns adaptation-set membership on one fixed, length-matched split—not undocumented pretraining membership.

## Research question

If a text was used to adapt a language model, do loss-based membership signals remain detectable after one or more paraphrase rounds?

This project connects membership inference, memorization, and robustness evaluation. It complements active training-data reconstruction methods by testing how several passive scores behave under a controlled transformation.

## Why the protocol is controlled

The original prototype treated WikiText-103 as known GPT-2 training data and CNN/DailyMail as known non-training data. That assignment is not defensible: GPT-2's published documentation says Wikipedia was removed from WebText, and WebText itself was not released for sample-level membership verification.

The revised experiment therefore measures **adaptation-set membership**, not unverifiable GPT-2 pretraining membership:

1. Sample one pool of WikiText passages.
2. Form deterministic, length-matched member/non-member pairs from that pool.
3. Fine-tune a fresh target model only on the member passages.
4. Apply iterative paraphrasing to both classes.
5. Measure AUROC and uncertainty for passive membership scores at every round.
6. Report semantic-similarity, length-retention, and class-retention checks alongside attack performance.

This design gives auditable labels and limits the dataset-domain shortcut that can inflate membership-inference results.

## Signals evaluated

- **Loss:** negative mean token cross-entropy.
- **Min-K% Prob:** mean log-probability of the least-likely tokens.
- **Zlib normalization:** compressed length divided by model perplexity.
- **Lowercase comparison:** lowercased-text perplexity divided by original-text perplexity.

Every score is oriented so that a larger value indicates stronger evidence of membership. Exact definitions are documented in [`docs/protocol.md`](docs/protocol.md).

## Controlled pilot result

Across three independently adapted target models, all-sample AUROC declined after paraphrasing for every probe. Values below are mean ± sample SD across target-training seeds on the same fixed split and transformations.

| Probe | Original | Round 1 | Round 2 |
|---|---:|---:|---:|
| Loss | 0.829 ± 0.005 | 0.699 ± 0.002 | 0.708 ± 0.002 |
| Min-K% Prob | 0.811 ± 0.001 | 0.709 ± 0.002 | 0.684 ± 0.003 |
| Zlib normalization | 0.821 ± 0.004 | 0.687 ± 0.001 | 0.692 ± 0.000 |
| Lowercase comparison | 0.664 ± 0.007 | 0.623 ± 0.004 | 0.612 ± 0.004 |

The quality screen retained 190/200 passages after round 1 and 175/200 after round 2. The quality-screened sensitivity analysis shows the same overall weakening, but neural paraphrases can still introduce factual drift. See the [result figure and auditable tables](results/README.md).

## Reproduce the experiment

Python 3.10+ and a CUDA-capable GPU are recommended.

```bash
git clone https://github.com/razon1494/membership-inference-probing-nlp.git
cd membership-inference-probing-nlp
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python -m mia_paraphrase --config configs/default.json
```

For a low-cost smoke run, reduce `samples_per_class`, `training_epochs`, and `bootstrap_samples` in [`configs/default.json`](configs/default.json). The committed default is the intended primary configuration; record any deviation when reporting results.

## Expected artifacts

The command writes versioned evidence to `artifacts/`:

```text
artifacts/
|-- config.resolved.json
|-- split.jsonl
|-- split_summary.json
|-- target_models/
|   |-- seed_1494/
|   |-- seed_1495/
|   `-- seed_1496/
|-- training_manifest.json
|-- transformed_texts.jsonl
|-- transformation_manifest.json
|-- probe_scores.csv
|-- metrics.csv
|-- metrics_summary.csv
`-- run_summary.json
```

Generated artifacts and model weights are ignored by Git. Publish compact result tables and figures only after checking the run manifest and quality-control summaries.

## Validity requirements

A result is reportable only when:

- member and non-member passages come from the same source pool;
- the split manifest contains no duplicate text hashes across classes;
- all random seeds and model revisions are recorded;
- paraphrase quality is reported by class and round;
- AUROC includes stratified-bootstrap confidence intervals;
- results are repeated across at least three seeds;
- conclusions distinguish controlled adaptation membership from pretraining-data detection.

## Repository structure

```text
configs/                  Experiment configuration
docs/protocol.md          Threat model, score definitions, and limitations
notebooks/                Optional Colab-style entry point
src/mia_paraphrase/       Data, training, transformation, probing, and evaluation
tests/                    Lightweight checks for deterministic research utilities
```

## Limitations

- Controlled fine-tuning does not establish whether any passage appeared in the base model's pretraining corpus.
- A single dataset and target-model family cannot support broad privacy conclusions.
- Paraphrase filters reduce—but do not eliminate—semantic drift and selection bias.
- Passive scores indicate statistical separability, not proof that an individual document was used in training.

## References

- Radford et al. (2019), [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Carlini et al. (2021), [*Extracting Training Data from Large Language Models*](https://www.usenix.org/conference/usenixsecurity21/presentation/carlini-extracting).
- Shi et al. (2024), [*Detecting Pretraining Data from Large Language Models*](https://arxiv.org/abs/2310.16789).
- Yin et al. (2026), [*Learning to Detect Language Model Training Data via Active Reconstruction*](https://arxiv.org/abs/2602.19020).

## Responsible-use note

This repository is intended for controlled privacy auditing and robustness research. It does not recover private training text, identify real individuals, or claim sample-level membership in undocumented pretraining corpora.

## Author

**Mohammad Arifur Rahman** — [Portfolio](https://ari-fur.com/) · [GitHub](https://github.com/razon1494)
