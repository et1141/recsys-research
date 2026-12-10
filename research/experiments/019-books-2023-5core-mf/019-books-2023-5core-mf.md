---
status: implementing
---

# 019 — Matrix Factorization on Amazon Books 2023 5-core (MiniLM vs Qwen3-Embedding-0.6B)

TL;DR: On a sparser, newer Amazon Books split (**Amazon Reviews 2023, 5-core**, ~20–25k users),
does the text-profile neighbour penalty improve Matrix Factorization (`mf`) over the baseline
and over the shuffled-profile control — and does a stronger modern encoder
(`Qwen/Qwen3-Embedding-0.6B`) outperform `all-MiniLM-L6-v2`?

## Why

- In [013](../013-unified-rerun/report.md) (Instruments 2018 5-core, 8.2 rows/user),
  `mf+minilm` beat `mf+minilm+shuffle` by +14.4% on TEST NDCG@10.
- In [014](../014-unified-run-books/report.md) (Books 2018 10-core, 24.9 rows/user),
  `mf+minilm` degraded TEST NDCG@10 by −15.0% vs baseline and −7.6% vs shuffle, while
  hitting the lower edge of the λ grid (`λ = 0.01`).
- Three open questions remain for MF on Books:
  1. Was the failure caused by 10-core density vs 5-core sparsity?
  2. Was `λ = 0.01` simply too large (testing down to `λ = 1e-4`)?
  3. Does a stronger modern embedding model (`Qwen/Qwen3-Embedding-0.6B`, 512 tokens, 1024-dim)
     produce a better neighbour graph than `all-MiniLM-L6-v2` (256 tokens, 384-dim)?

## Steps

- Data: Amazon Reviews 2023 Books (`Books.jsonl.gz`), deterministic user sample targeting
  ~20–25k users after duplicate-pair removal, row-level text-richness filtering
  (`min_words >= 50` normalized words per review, ensuring substantial prose per user while
  preserving sparse 5-core interaction histories), per-user normalized-text de-duplication,
  iterative **5-core** on `(user_id, parent_asin)`, and leave-last-two splitting
  (`books-2023-rich5-l2o-v1`).
- Profiles (exact 014 graph protocol):
  - `minilm` (`sentence-transformers/all-MiniLM-L6-v2`) and `minilm+shuffle`
  - `qwen3_06b` (`Qwen/Qwen3-Embedding-0.6B`, fallback `bge_base`) and `qwen3_06b+shuffle`
  - Neighbourhood size ablation `k ∈ {5, 20, 50}` with matched `+shuffle` controls.
- Method: `mf` (`ProfileBPR`) only, with a wider grid over `learning_rate`, `l2`,
  `embedding_size`, and `similarity_weight` (`λ` down to `1e-4`).
- Zero-training neighbour-graph audit (co-interaction Jaccard, popularity bias, cosine similarity,
  `future_leakage/edges`) comparing `minilm` vs `qwen3_06b` vs shuffle.
- Stage 1 on VALID (3 seeds), selection (`exp select`), Stage 2 on TEST (3 confirm seeds,
  saved per-user `test-topk.jsonl`), paired per-user TEST comparison, and comparison to 013 & 014.

## Done when

- All Stage-1 and Stage-2 runs are `done = true` in W&B (group `019-books-2023-5core-mf`).
- `report.md` answers the TL;DR question with Stage-2 metrics, paired per-user tests,
  zero-training graph audit, λ / k curves, and comparison to 013 & 014.
