# Evaluation protocol `amazon-instruments-v2` (draft)

This document preserves the historical v2 protocol and its execution allowance.
For the maintained ranking entrypoint, use the [current RecBole v4 protocol](#current-recbole-v4-protocol)
below. Historical resource allowances do not authorize new runs.

The initial comparison ran one BPR-MF model for 001 and one BPR-MF with text
similarity for 002. The user then authorized one fixed shuffled-profile control
before tuning. Additional training seeds and further permutations remain deferred.
There is no hyperparameter search. Results remain descriptive; a single shuffled
control cannot establish robustness across seeds or random permutations.

Use the exact source, cleaned cohort, fixed splits, leakage boundary, candidates,
binary relevance and metrics from [v1](eval_protocol.md). The manifest is
`data/processed/amazon-instruments-v1-draft/manifest.json`, SHA-256
`1d731847ea0f5ae6ef0693afe6972cec6c5ee7bb7bd0161010d24fadb64abb63`.
Do not regenerate the split. The dataset preparation and this protocol remain
draft; initial runs use `amazon-instruments-v2-draft` and development provenance.

## Fixed settings

Our initial defaults, not settings copied from the paper:

- Training seed 0 for both runs; 64 factors, Xavier normal initialization.
- Adam, learning rate 0.001, optimizer weight decay 0; batch size 1024.
- One uniformly sampled negative per positive, excluding training positives only.
- Explicit sampled L2 coefficient 0.0001, identical for both models.
- Validate full ranking every epoch; select highest validation NDCG@10. Patience
  10 epochs, maximum 300. Restore selected checkpoint, test once. No refit.
- Candidates exclude training history in validation, and training plus validation
  history in test. Padding is excluded. Exact score ties use seeded random keys.
- Mean user metrics NDCG, Recall, HitRate and MRR at 5, 10 and 20. Export per-user
  top-20 predictions and metrics for the restored checkpoint.

The minibatch loss is mean BPR loss plus 0.0001 times the sum of squared norms
of sampled user, positive-item and negative-item vectors divided by batch size.
For 002, add 0.01 times the mean squared vector distance between each unique
valid batch user's vector and its weighted neighbour mean. Sum over latent
dimensions before averaging users. Gradients flow through both anchor and
neighbour vectors. Users without neighbours have no similarity penalty. These
sampled reductions weight users by their exposure in minibatches; they are not
an unbiased uniform-user penalty. Model 001 uses similarity coefficient zero.

## Text and similarity

Frozen encoder: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. This is a small first encoder,
not a claim that it is the strongest available model. Use FP32, a maximum of 256
wordpieces, attention-masked mean pooling, then per-review L2 normalization.
Average the user's training-review vectors, then L2-normalize that profile.
Load raw reviews through the same latest-pair rule as preparation and select
only exact training pairs. Reviews with empty normalized text are excluded.
No validation/test review text contributes to profiles or similarity.

Take the exact top 20 other profiled users with positive cosine similarity,
break cosine ties by mapped user ID, and normalize each row's weights to sum to
one. This directed sparse representation avoids allocating a dense user matrix.
Zero-profile and no-positive-neighbour rows have zero weights. Cache profiles,
counts, user IDs and graph alongside the run.

The encoder card lists roughly 1.17 billion contrastive training pairs and does
not name an Amazon-review corpus. Exact overlap, including its distilled base
model's pretraining data, remains unknown; absence of a named corpus does not
establish absence of overlap.

## Execution status

The user selected Modal; actual NVIDIA L40S preflight passed with Torch
2.6.0+cu124, CUDA 12.4 and Transformers 4.57.6. The local Quadro M1200 is not
the training target. L4 capacity was unavailable, so its queued preflight was
stopped. Remote checksum and CUDA checks passed without training or encoding.

Stage budget: maximum $5, target $2–4, preserving the rest of the user's $30
credit balance. One 300-second baseline pilot (one epoch, no test, W&B disabled),
then one 2700-second full run per variant, online W&B. Modal allows 120 seconds
extra per invocation for preparation and persistence. Resource limits: one L40S,
8 physical CPU cores and 16 GiB memory; numerical-library threads capped at 8.
Modal CPU limiting uses soft throttling; the memory limit is hard. Spending
requires stage-by-stage monitoring rather than relying on a strict billing cap.
No extra trials, seeds or permutations. Budget calculation, stopping rules and
all setup attempts are in [002 agent state](experiments/002-pemf-cd-text-similarity/agent.md).
Initial diagnostic results cannot be promoted to official results without
satisfying the repository's provenance gates.

## Prespecified shuffled control extension (2026-11-08)

Run one `mf-text-shuffled` model using exactly the real 002 model's training
seed 0, similarity coefficient 0.01, L2 0.0001 and all other fixed settings.
Use permutation seed 0, fixed before inspecting the control's test score.

Input: accepted real-text run `a209efd3`, cached `profiles.npz`, SHA-256
`6e71f06b6968132edde57b16cd3e7899c0006f61e112da7f4718ea27c6b17562`.
Verify source acceptance/config/manifest/split identity, encoder and revision,
unchanged profile-construction source, finite normalized vectors/counts and exact
user-token alignment. Reuse these profiles without re-encoding or changing input
artifacts. Store source identity and file/recipe/config hashes with the control.

Use a dedicated `numpy.random.default_rng(0)` to uniformly permute the 20,325
profiled real-user IDs. Padding and three users without profiles remain fixed.
Assign each target the donor's vector and review count; save the full
`source_index_for_target` mapping. Fixed points are valid; do not force a
derangement or choose a new seed based on results. Rebuild the same exact
positive-cosine top-20 row-normalized graph using shuffled vectors. The dedicated
generator and training-entrypoint reseeding preserve training RNG handling.

Reuse the already verified MF pilot for the unchanged optimizer/training path.
Add analytic cache/permutation tests and a CPU-only cache/graph dry run capped
at 60 seconds, with at most one bounded diagnostic retry; no additional GPU
training pilot. Then one full control, maximum
2700 supervisor seconds plus the existing 120-second Modal cleanup allowance,
online W&B, same L40S/CPU/memory bounds. The shared $5 stage allowance still
applies; prior estimated spend is about $0.45. Expected additional training cost
is around $0.2–0.3, with a configured maximum around $1.84 plus overhead.

No tuning, new encoder, extra training seeds or additional shuffled attempts are
authorized in this extension. At most one routine failed-attempt retry is allowed
within the same remaining budget, without selecting a better-performing shuffle.
Report the three fixed models concisely and distinguish real-vs-MF gain from
real-vs-this-shuffle gain. This adds a model/control under the same v2 evaluation
rules, without changing the split, relevance, metrics, tuning or training seed.

## Current RecBole v4 protocol

The maintained `recsysup.training.ranking_run` records
`amazon-instruments-v4-recbole-draft`. It records
`amazon-instruments-v4-recbole-tuning-draft` when `--validation-only` is set or
the requested similarity weight differs from 0.01. These are development
protocols; the tuning label also applies to baseline variants when these
conditions hold. The evaluation implementation is `recbole-full-sort-v1`.

The fixed cohort, manifest and split hashes above are unchanged. RecBole loads
the prepared splits and verifies that their interactions are preserved. Full
ranking excludes padding and training history for validation, and training plus
validation history for test. Binary relevance and mean user NDCG, Recall,
HitRate and MRR at 5, 10 and 20 remain in use.

- Ranking ties use native `torch.topk`, including prediction exports. Tied
  indices have no stable ordering guarantee; there is no seeded random key or
  guaranteed item-ID order. The historical profile-neighbour cosine tie rule
  is a separate graph-construction rule.
- Validation runs every epoch and selects NDCG@10, reported to 12 decimal places.
  RecBole 1.2.0 treats a score equal to the current best as an improvement:
  it resets the patience counter and replaces the selected checkpoint.
  With `stopping_step=10`, stopping occurs after 11 consecutive strictly worse
  validations, unless the epoch limit (at most 300) or execution budget ends
  the run first. This is not 11 validations without a strict improvement.
- Evaluation restores the selected checkpoint; a normal run evaluates test once
  without refitting. Pilot and validation-only runs skip test evaluation.
- Compatible cached profiles can retain source protocol
  `amazon-instruments-v2-draft`. The loader checks source acceptance, manifest,
  configuration, encoder, recipe, hashes and exact user-token alignment. Source
  profile identity does not change the current run's v4 evaluation identity or
  establish equivalence of v2 and v4 results.

Implementation evidence: [ranking identities and profile loading](../src/recsysup/training/ranking_run.py),
[fixed benchmark settings](../src/recsysup/training/ranking.py), and
[native Trainer adapter and checkpoint evaluation](../src/recsysup/training/engine.py).
The stopping and tie behavior follows the installed RecBole 1.2.0
`utils.utils.early_stopping`, `trainer.Trainer.fit`, and
`evaluator.collector.Collector.eval_batch_collect` implementations.
This section documents ranking-run behavior; it does not settle the separate
SASRec objective and regularization choice.
