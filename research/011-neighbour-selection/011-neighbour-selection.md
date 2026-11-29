---
status: clarifying
---

# 011 — Profile-neighbour selection and weighting

**TL;DR:** Test how neighbour selection and weighting affect profile regularization in MF and LightGCN. The shared graph builder is implemented and independently reviewed on PR #3. Dataset, tuning and training budget remain open.

## Question

Does a similarity threshold give more useful neighbours than a fixed top-K selection? Does weighting by similarity help compared with equal weights?

006 already explored cosine >= 0.7 **within the existing top-20 candidates**. That does not test all users above a threshold. Its single-seed evidence does not establish which strategy is best.

## Proposed variants

Use frozen training-only profiles and raw cosine similarity $c_{uv}=\cos(p_u,p_v)$. Exclude self, padding, missing profiles, and nonpositive similarities in every strategy. Top-K means the most similar distinct users, not random users.

1. **Top-K:** keep up to $K$ users with the largest positive cosine similarities. The compatibility reference is $K=20$.
2. **Threshold:** keep **all** eligible users with $c_{uv}\ge\tau$, with no implicit top-K cap.
3. **Top-K with threshold:** keep at most $K$ users and require $c_{uv}\ge\tau$. This includes the existing 006 threshold variant.

Apply one of two weighting rules **after selecting neighbours**:

$$
w_{uv}^{\mathrm{uniform}}=\frac{1}{|N(u)|},
\qquad
w_{uv}^{\mathrm{cosine}}=\frac{c_{uv}}{\sum_{j\in N(u)}c_{uj}}.
$$

Normalize every nonempty row to sum to one. Empty rows receive no profile penalty and no fallback neighbours. The threshold comparison is inclusive, matching the existing helper, and always uses raw cosine rather than normalized weights.

## Proposed steps

1. Inspect similarity and degree distributions using training profiles only. Report coverage, isolated users, degree quantiles, edge count, and memory estimates. Choose a small candidate grid for $K$ and $\tau$ before training; record equal tuning budgets. A threshold may produce a very dense graph.
2. Implement shared selection and weighting with the current top-20 cosine recipe as a compatibility reference. Both MF and LightGCN must consume the same saved graph for a given configuration and user mapping.
3. Compare selection strategies with cosine weights first. Then compare uniform and cosine weights on a small predeclared subset, including the compatibility reference. Keep the current neighbour-mean loss fixed during this experiment so selection, weighting, and loss changes remain distinguishable.
4. Include a no-profile baseline for each model. Include matched shuffled-profile controls for the reference and validation-selected alternatives; freeze the selection rule before held-out evaluation. Select all hyperparameters and checkpoints using validation data only, including a separate lambda search for each model/graph configuration. Use matched training seeds and record permutation seeds.
5. Report full-ranking NDCG@10 as the proposed primary metric, Recall@10, variation across seeds, and graph coverage/cost. Report zero-neighbour users separately as a diagnostic. Record that the current loss averages only unique batch users with neighbours: thresholding changes regularization coverage as well as graph edges.

Softmax weights, pairwise penalties, and cosine losses are separate follow-up experiments.

## Done when

The shared implementation preserves the compatibility reference, passes independent scientific review, and supports reproducible MF/LightGCN comparisons. A final report must distinguish selection, weighting, coverage, and tuning effects. Negative results are valid outcomes.

Dataset/profile source, candidate grid, seeds, control allocation, and compute budget remain to be agreed. No training is authorized by this draft. [Implementation notes and open choices](agent.md).
