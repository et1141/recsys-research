# 013 — Strong penalties collapse to the popularity ranking (hypothesis)

TL;DR: At λ = 1, almost all shuffled-profile cells and all sequential cells except
GRU4Rec in query mode score the same VALID NDCG@10 (0.0172–0.0175). This is the
level of a popularity ranking (0.0170). Our explanation: a strong penalty forces
connected users to share one vector, so the model can only personalise per group of
connected users. Random groups (shuffle) give the global popularity ranking. Taste
groups (real text graph) keep part of the personalisation for MF, LightGCN and
GRU4Rec in query mode. So the large λ = 1 drops mean "λ too large", not "the idea
fails". This is not verified yet.

## Observation

Stage 1, VALID NDCG@10 at λ = 1: range over the other grid axes, each cell a mean
over seeds 0, 1, 42 (from `selection.json`, `candidates`).

| Method | Baseline (λ = 0) | + MiniLM, λ = 1 | + shuffle, λ = 1 |
|---|---|---|---|
| MF | 0.0192–0.0263 | 0.0268–0.0282 | 0.0173–0.0175 |
| LightGCN | 0.0367 | 0.0253 | 0.0174 |
| SASRec, query | 0.0277–0.0281 | 0.0173 | 0.0172–0.0174 |
| SASRec, target | 0.0277–0.0281 | 0.0172–0.0174 | 0.0172–0.0173 |
| GRU4Rec, query | 0.0212–0.0214 | 0.0211–0.0217 | 0.0173–0.0174 |
| GRU4Rec, target | 0.0212–0.0214 | 0.0173 | 0.0173–0.0174 |

Popularity ranking (every user gets the most frequent TRAIN items, minus the items
the user already has): VALID 0.0170, TEST 0.0147. Computed with a one-off script
during the review, outside the pipeline, so it has no run record.

At λ = 0.1 some selected cells are already near this level, for example
`gru4rec-target+minilm+shuffle`: VALID 0.0175, TEST 0.0144.

## Explanation (hypothesis)

1. The penalty pulls each user's vector toward its graph neighbours. Neighbours have
   their own neighbours, so the pull spreads along the graph.
2. At a large λ, the cheapest way to reduce the penalty is to give all connected
   users almost the same vector.
3. Users with the same vector get the same ranking. The best ranking that one group
   of users can share is that group's most popular items.
4. Shuffled graph: the groups are random, so each group's popular items are the
   global popular items. Result: the popularity level for every method.
5. Real text graph: the groups are users with similar reviews and, probably,
   similar tastes. A shared ranking per group still personalises. Result: MF,
   LightGCN and GRU4Rec in query mode stay clearly above the popularity level.

Open: why SASRec (query) and both target modes collapse also with the real graph.
Possible causes: the sequential penalty samples one neighbour per row, which adds
noise, and the target mode acts on BPR margins, not on vectors.

## Consequences for 013

- The large drops of target mode and of shuffled profiles at λ ≥ 0.1 mostly show
  that λ is too large. They do not show that the method idea fails.
- The gap between real and shuffled profiles at λ = 1 is evidence that the text
  graph groups users with similar tastes: MF 0.027 vs 0.017, LightGCN 0.025 vs
  0.017, GRU4Rec query 0.021 vs 0.017. The open leakage path (future neighbour
  reviews) also applies here.
- Sequential models need smaller λ (see report, next experiment 2).

## How to verify

- Save top-k lists (`--save-topk`) for λ = 1 cells. Measure the overlap of the
  top-10 lists between users and with the popularity list.
- Log the spread of user vectors (mean pairwise cosine) against λ.
- Count the connected components and the clustering of the text graph.
- Add the popularity ranking as a pipeline method (RecBole `Pop`), so that its
  numbers have run records.
