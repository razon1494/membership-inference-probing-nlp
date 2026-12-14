# Experimental protocol

## Claim boundary

This experiment evaluates whether passive scores distinguish texts included in a controlled language-model adaptation set from matched texts withheld from that adaptation set. It does **not** infer whether a passage appeared in the undisclosed pretraining corpus of the base model.

## Threat model

The evaluator has white-box access to token probabilities from the adapted target model. For each candidate passage, the evaluator computes scalar membership scores before and after iterative paraphrasing. The attacker does not modify the target model during evaluation.

## Split construction

1. Normalize whitespace and discard passages outside the configured word-count range.
2. Deduplicate candidates by SHA-256 hash of normalized text.
3. Deterministically shuffle candidates with the run seed.
4. Sort the selected pool by word count and form adjacent pairs.
5. Randomly assign one passage in each pair to the adaptation set and withhold the other.

Using one dataset pool and matched lengths reduces obvious domain and length shortcuts. The exact text hashes, pair identifiers, labels, and lengths are written to `split.jsonl`.

The default protocol limits passages to 40--80 words. Longer WikiText passages were excluded after pilot inspection showed that forced-length neural paraphrases could retain high embedding similarity while developing garbled or hallucinated endings.

## Target-model adaptation

The configured causal language model is fine-tuned only on member passages. Non-members are not used for optimization, early stopping, or checkpoint selection. Three target models are adapted with the configured training seeds while the controlled split and paraphrases remain fixed. This estimates sensitivity to target-training randomness; it does not estimate variability from selecting a different text split. The saved run configuration distinguishes membership in this adaptation set from any unknown base-model exposure.

## Paraphrase intervention

Each passage is evaluated at round 0 and after each configured paraphrase round. A transformed sample passes the primary quality screen only when:

- cosine similarity to its round-0 sentence embedding meets the configured threshold; and
- its word-count ratio relative to round 0 lies within the configured interval.

Quality-pass rates are reported separately for members and non-members. Results should include both the all-sample analysis and the quality-screened sensitivity analysis because filtering may introduce selection bias.

## Membership scores

All scores are oriented so that larger values indicate stronger evidence of membership.

### Loss

`loss_score = -mean_token_cross_entropy`

This is the negative average next-token loss assigned by the target model.

### Min-K% Prob

`min_k_score` is the mean log-probability among the lowest-probability K percent of tokens. It follows the intuition introduced by Shi et al. that unseen examples contain more unusually low-probability tokens.

### Zlib-normalized score

`zlib_score = compressed_bits / perplexity`

This preserves the ranking direction of the compression-normalized perplexity baseline used by Carlini et al.: text that is difficult for a generic compressor but unusually unsurprising to the language model receives a larger membership score.

### Lowercase comparison

`lowercase_score = perplexity(lowercase(text)) / perplexity(text)`

This is the reciprocal of the original-to-lowercase perplexity ratio, making larger values consistently membership-oriented.

## Primary analysis

For each score and paraphrase round:

1. compute AUROC using the controlled membership labels;
2. estimate a 95% stratified-bootstrap confidence interval;
3. report the number of retained examples per class;
4. compare the round-specific AUROC with round 0; and
5. repeat target-model adaptation and evaluation with at least three training seeds.

The final report should show seed-level results rather than pooling every observation as if all rows were independent. A broader follow-up should also rebuild the split and regenerate paraphrases under additional data seeds.

## Known limitations

- Fine-tuning membership is easier to audit but differs from large-scale pretraining membership.
- Adjacent length matching cannot remove all lexical or topical differences.
- Iterative generation may change factual content even when embedding similarity remains high.
- AUROC measures ranking performance and cannot prove membership for an individual sample.
- Repeated transformations of one passage are dependent observations.
