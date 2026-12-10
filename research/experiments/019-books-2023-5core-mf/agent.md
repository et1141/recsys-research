# 019 agent state

## Progress

- 2026-12-10: worktree `.claude/worktrees/exp-019-books-2023` created on branch
  `experiment/019-books-2023-5core-mf` from `experiment/014-unified-run-books` (`4e1fd54`).
  `014-unified-run-books` left untouched.

## Decisions

- 2026-12-10: User authorized full overnight execution of experiment 019 on lab RTX 3060s
  (`--executor queue`, no RTX 3090s / Slurm):
  - Dataset: Amazon Reviews 2023 Books (`Books.jsonl.gz`), deterministic user sample targeting
    ~20–25k users after iterative **5-core** (`user_id`, `parent_asin`, `timestamp // 1000`
    seconds, `text`), registered as `books-2023-l2o-v1`.
  - Encoders: `minilm` (`sentence-transformers/all-MiniLM-L6-v2`, rev
    `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) AND `qwen3_06b` (`Qwen/Qwen3-Embedding-0.6B`,
    rev `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, fallback `bge_base` = `BAAI/bge-base-en-v1.5`,
    rev `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`), precomputed in parallel across idle RTX 3060s.
  - Method: `mf` (`ProfileBPR`) only, wider grid over `learning_rate`, `l2`, `embedding_size`,
    `similarity_weight` (down to `1e-4`), and `k ∈ {5, 20, 50}`, with matched `+shuffle` controls.
  - Graph protocol: exact 014 protocol (no temporal-leakage code change) for direct comparison
    to 013 and 014.
  - Autonomy: push branch `experiment/019-books-2023-5core-mf` to `origin`, run Stage 1 →
    `exp select` → Stage 2 → export in `tmux` session `exp019-overnight` on `cymes`.
- 2026-12-10: Budget & grid sizing rule: measure single-run MF wall time `t_run` on a lab RTX 3060
  and size Stage-1 grid to <= 5.5 hours on available idle GPUs, preserving exact real/shuffle
  tuning-budget symmetry.
- 2026-12-10: User requested selecting a **text-rich** Books 2023 5-core split (substantial
  review text per user, matching the thesis scenario). Implemented clean row-level
  `DatasetEntry.min_words` filter applied before text dedup & iterative 5-core (zero leakage,
  preserves 5-core interaction sparsity while guaranteeing rich prose on every review);
  registered split name: `books-2023-rich5-l2o-v1`.

## Reviews

- Pending independent pre-training review of code, tests, dataset manifest, and `spec.toml`.
