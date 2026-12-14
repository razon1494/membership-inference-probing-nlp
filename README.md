# Controlled Membership-Inference Probing under Iterative Paraphrasing

An experimental framework for measuring whether semantically screened paraphrases weaken passive membership signals in causal language models.

> **Project status:** controlled three-seed pilot complete, with a DP-SGD defense arm added in December 2026. The reported evidence concerns adaptation-set membership on one fixed, length-matched split—not undocumented pretraining membership.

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

## DP-SGD defense

Does differentially private fine-tuning remove the membership signal, and what does it cost? Every arm below uses the same split, the same screened paraphrases, and three training seeds (one model for the untrained reference, which is deterministic).

- **Untrained reference:** DistilGPT-2 with no fine-tuning, so it holds no membership information. On this split it scores 0.42 rather than 0.50, because the member passages happen to be harder for the base model. Read every AUROC relative to this reference.
- **Standard fine-tuning:** the pilot above (Hugging Face Trainer, 3 epochs, learning rate 5e-5, batch size 2).
- **Schedule control:** the DP-SGD training loop with clipping and noise switched off: Poisson-sampled lots of expected size 20, 50 steps (10 epochs), AdamW at learning rate 5e-4.
- **DP-SGD, ε = 8 and ε = 1:** the same loop with per-example gradient clipping at C = 1 and Gaussian noise (noise multiplier 1.02 and 4.34), δ = 10⁻³, calibrated with the Opacus RDP accountant. Spent budgets: ε = 7.995 and ε = 0.992. The privacy unit is one member passage.

| Arm | Loss AUROC, original | Round 1 | Round 2 | Held-out perplexity | Member perplexity |
|---|---:|---:|---:|---:|---:|
| Untrained reference | 0.422 | 0.501 | 0.512 | 82.4 | 93.8 |
| Standard fine-tuning | 0.829 ± 0.005 | 0.699 ± 0.002 | 0.708 ± 0.002 | 58.1 ± 0.4 | 26.6 ± 0.1 |
| Schedule control (no DP) | 1.000 ± 0.000 | 0.992 ± 0.002 | 0.986 ± 0.002 | 1430.6 ± 55.4 | 1.25 ± 0.03 |
| DP-SGD, ε = 8 | 0.462 ± 0.005 | 0.518 ± 0.004 | 0.536 ± 0.003 | 76.3 ± 1.3 | 79.3 ± 0.6 |
| DP-SGD, ε = 1 | 0.436 ± 0.007 | 0.503 ± 0.004 | 0.520 ± 0.002 | 83.0 ± 1.8 | 91.3 ± 1.1 |

Perplexity is token-weighted over the original passages; held-out means the non-member passages, which no arm trains on.

What the defense arm shows:

1. **The noise, not the schedule, removes the signal.** The DP training schedule without clipping and noise memorizes completely (AUROC 1.00, member perplexity 1.25). With clipping and noise at ε = 8, loss-attack AUROC falls to 0.46, within 0.04 of the untrained reference. Min-K%, zlib, and lowercase probes behave the same way ([`results/dp_defense_privacy.csv`](results/dp_defense_privacy.csv)).
2. **Privacy is paid for in utility.** At ε = 8, held-out perplexity improves only from 82.4 to 76.3, against 58.1 for standard fine-tuning; at ε = 1 it does not improve at all ([`results/dp_defense_utility.csv`](results/dp_defense_utility.csv)).
3. **Measured against the reference, paraphrasing halves the standard model's signal.** Standard fine-tuning sits 0.41 above the untrained reference on original passages and 0.20 above it after one paraphrase round. Under DP-SGD the gap is already at most 0.04 and stays there.

Limits: the DP hyperparameters (learning rate, clipping bound, lot size, epochs) were fixed from a one-seed check that DP training still lowered the loss on member passages, before any attack scores were computed for the DP arms. There is one split of 100 members and 100 non-members, and the schedule control overfits badly, so the utility comparison is against standard fine-tuning, which uses a different schedule. Per-run accounting is in [`results/dp_training_manifests.json`](results/dp_training_manifests.json).

Reproduce after the pilot (`pip install -e ".[dp,dev]"`):

```bash
for arm in pretrained_reference schedule_control dp_eps8 dp_eps1; do
  python -m mia_paraphrase --config configs/$arm.json
done
python -m mia_paraphrase.arms --arm standard=artifacts --arm schedule_control=artifacts_schedule_control \
  --arm dp_eps8=artifacts_dp_eps8 --arm dp_eps1=artifacts_dp_eps1 --arm pretrained=artifacts_pretrained_reference
```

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
