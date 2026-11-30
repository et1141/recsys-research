---
status: implementing
---

# 012 — LightGCN profile-loss geometry and placement

**TL;DR:** Test whether pairwise attraction or a change in embedding level makes profile information more useful to LightGCN. Keep the profile graph and architecture fixed. This is a single-seed validation screen, followed by a separately selected confirmation stage.

## Question and variants

Compare standard LightGCN (BPR plus existing L2) with five profile penalties:

1. Squared distance to the weighted neighbour mean, on final embeddings (current method).
2. The same mean penalty on initial user embeddings.
3. Weighted pairwise squared Euclidean distance, on final embeddings.
4. The same pairwise Euclidean penalty on initial user embeddings.
5. Weighted pairwise cosine distance, on final embeddings.

Initial embeddings are the trainable user table. Final embeddings are the uniform average of layers 0 through 3. All variants preserve the interaction graph and standard LightGCN propagation.

For unit-row-sum weights, let mu_u = sum_v w_uv e_v. The penalties are:

- Mean: mean_u ||e_u - mu_u||².
- Pairwise L2: mean_u sum_v w_uv ||e_u - e_v||².
- Pairwise cosine: mean_u sum_v w_uv (1 - dot(normalize(e_u), normalize(e_v))), with normalization epsilon 1e-8.

Pairwise L2 equals the mean penalty plus weighted neighbour variance. It therefore imposes a different constraint, not merely another implementation of the current penalty. All penalties retain gradients through neighbours and average over the same unique nonempty batch anchors. Graph weights are normalized per row, not across the batch.

## Screen

- Reuse 011's frozen training-only MiniLM top-20 cosine graph, without a threshold. Reuse its Musical Instruments data, split, 64 dimensions, depth 3, optimizer, batch sizes and L2.
- Use exactly lambda in {0.001, 0.01} for each penalty, seed 0: ten profile runs and one newly trained baseline.
- Record raw penalties and gradient scales in a training-only CUDA pilot. Keep the literal coefficients; equal coefficients do not imply equal effective strengths across penalties or embedding levels.
- Select candidates and checkpoints by full-ranking validation NDCG@10. Report validation Recall@10. Do not evaluate the held-out test set during the screen.
- A later confirmation compares two validation-selected candidates, current method and baseline across matched seeds, and adds a shuffled-profile control for the selected method. This stage is not included in the first array.

## Done when

Implementation, analytical gradient checks and an independent review pass; the bounded CUDA pilot verifies updates, checkpoint restoration and validation-only evaluation; all eleven screening runs have traceable outputs. A report must distinguish single-seed candidate selection from confirmed improvement. Negative results are valid.

## Sources

- [LightGCN paper](https://arxiv.org/abs/2002.02126).
- [011 graph selection](../../011-neighbour-selection/011-neighbour-selection.md).
- [MF real/shuffled evidence](../002-pemf-cd-text-similarity/report.md).
- [Execution state and protocol](agent.md).
