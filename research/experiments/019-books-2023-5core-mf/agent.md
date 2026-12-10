# 019 agent state

## Progress

- 2026-12-10: worktree `.claude/worktrees/exp-019-books-2023` created on branch
  `experiment/019-books-2023-5core-mf` from `experiment/014-unified-run-books` (`4e1fd54`).
  `014-unified-run-books` left untouched.
- 2026-12-10: Implemented Amazon 2023 format (`user_id`, `parent_asin`, `timestamp // 1000`,
  `text`), `DatasetEntry.min_words` filter, and pluggable frozen text encoders (`minilm`,
  `qwen3_06b`, `bge_base`) with unit tests (`278` tests, `ruff` clean).
- 2026-12-10: Downloaded `Books.jsonl.gz` (5.8 GB, 29,475,453 rows, SHA-256
  `4de7e24e360344719136c9a5728a18b16548bb0d79aa2ccae62c7e3ef5df0482`) to
  `/Ziob/333490/recsys-data/raw/amazon-2023/Books.jsonl.gz`.
- 2026-12-10: `Qwen/Qwen3-Embedding-0.6B` CUDA preflight on RTX 3060 (`q` job 1225) **PASSED**
  (`shape=(8, 1024)`, finite `float32`, off-diag cosine mean `0.4248`, padding invariance
  cosine `0.999836`), weights cached in `/Ziob/333490/recsys-scratch/huggingface`.
- 2026-12-10: Text-rich 5-core scan over `Books.jsonl.gz` (`salt="books-2023-rich5-019"`,
  `min_words=50`): `frac=0.20` selected (`229,055` rows, `14,562` users, `24,582` items,
  density `0.00064`, `15.73` rows/user, median `179` / mean `240.3` words/review, median
  `1,022` / mean `3,383.8` TRAIN words/user, `0.00%` valid–test ties).
- 2026-12-10: `Books_sample_019.jsonl.gz` prepared on `cymes` (`5,902,256` rows, `2,059,537`
  users, SHA-256 `bf0d9e5f3eab21ff2ff3bdce02cfd95ddced800948bc8892b5890112c31ad542`).
- 2026-12-10: `spec.toml` finalized (496 cells / 1,488 Stage-1 runs + 39 Stage-2 runs; 13
  variants with exact real/+shuffle symmetry) and autonomous `tmux` pipeline `exp019-overnight`
  launched on `cymes` (`/Ziob/333490/recsys-scratch/019/overnight.log`).
- 2026-12-10: `prepare-split books-2023-rich5-l2o-v1` completed on `cymes` (manifest SHA-256
  `af4a30a196e7ebbab787431521c38d24aaae258d469c80239f032186a2d3bec6`, pinned in commit
  `f7b714a` on `cymes`), all 20 sharded `minilm` + `qwen3_06b` embedding jobs merged &
  verified, `graph_audit.json` computed, and `5/5` smoke runs passed.
- 2026-12-10 (~21:32 CET): User authorized killing remaining Stage-1 jobs after `~572/1,488`
  runs (`38.4%`, `0` errors) showed no semantic gain over shuffle on VALID (`emb=64, lr=0.001`:
  `mf` `0.02892`, `mf+minilm` `0.02931`, `mf+minilm+shuffle` `0.02961`, `mf+qwen3_06b`
  `0.02923`, `mf+qwen3_06b+shuffle` `0.02956`; `lr=0.003` degraded to `0.0265–0.0280`).
  Zero-training graph audit (`graph_audit.json`) revealed strong **power-user hubness**:
  real text neighbours have `mean_neighbour_user_degree = 63.9` (`minilm`) and `69.0`
  (`qwen3_06b`) vs `14.0` (`shuffle`), despite 22–24× higher co-interaction Jaccard
  (`0.00790`/`0.00837` vs `0.00036`) and `83%`/`86%` of users sharing >=1 book with top-20
  neighbours. All W&B runs in group `019-books-2023-5core-mf` preserved as partial VALID
  evidence; Stage 2 (TEST) was not run.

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

- 2026-12-10 (pre-training independent review by fresh subagent `e6a7a530`, reading
  `research-review/SKILL.md` on diff `4e1fd54..70a6595` + `spec.toml`): **PASS**, `0` blocking
  findings. Verified Amazon 2023 field mapping and ms->s conversion, row-local leakage-free
  `min_words` placement, `TEXT_ENCODERS` backwards-compatible `minilm` identity/cache keys,
  `last_token` left-padding & `bfloat16 -> float32` pooling, and exact 1:1 cell symmetry
  between real and `+shuffle` controls in `spec.toml`. Non-blocking note: compare `k ∈ {5, 20, 50}`
  on the shared 12-cell slice in `report.md`.
