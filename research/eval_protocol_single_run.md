# Evaluation protocol `amazon-instruments-v2` (draft)

This first comparison runs one BPR-MF model for 001 and one BPR-MF with text
similarity for 002. The user deferred additional seeds and shuffled controls on
2026-11-08. There is no hyperparameter search in this comparison. Results are
descriptive; they cannot establish robustness or a benefit over shuffled text.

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

Actual local hardware: Quadro M1200, 4 GB VRAM, PyTorch 2.6.0+cu124; CUDA
arithmetic verified. Earlier RTX 4080 notes describe a possible future machine.
Compute budget and local versus remote execution remain unresolved. No training
or encoding pilot has been launched. The two-hour proposal assumed a 4080 and
is not an approved M1200 budget. Initial diagnostic results cannot be promoted
to official results without satisfying the repository's provenance gates.
