# 012 — Working state

## Progress

- 2026-11-30: User requested implementation of all five discussed losses, literal coefficients {0.001, 0.01}, a separate branch based on PR #3, and submission to SLURM.
- Phase: reviewed for pilot; full submission awaits the bounded CUDA pilot and its independent review.
- Branch: `exp/012-lightgcn-profile-loss`; isolated worktree `C:/Users/adria/recsys-research-012`.
- Base: live PR #3 head `be27594f20b9625185571f355f517d613665eda2`, verified through `git ls-remote origin refs/pull/3/head`. Preserve PR #3 and other worktrees.

## Frozen protocol

- Dataset: `amazon-instruments-v1-draft`; protocol `amazon-instruments-recbole-v1`, version 1; training seed 0. Reuse 011's atomic train/valid/test files and ordered mapping; record their hashes per run.
- Profile source: 002 MiniLM SHA-256 `6e71f06b6968132edde57b16cd3e7899c0006f61e112da7f4718ea27c6b17562`.
- Graph: exact saved 011 `graphs/k20-cos.npz`, reused without rebuilding; builder metadata and graph SHA are recorded per run. No self/padding edges; row sums one; no threshold; 20 neighbours per profiled user.
- Model: ProfileLightGCN, 64 dimensions, 3 layers, Adam learning rate 0.001, native squared-norm reg_weight 0.0002/require_pow true, batch 1024, full-ranking validation, max 300 epochs/patience 10. Native BPR and L2 are unchanged.
- Five variants and normalization are defined in the ticket. Baseline uses the same class with zero profile weight. Defaults retain the historical mean/final loss.
- Literal lambda in {0.001, 0.01}; no gradient calibration or adaptive coefficient. Pilot scale measurements are diagnostic only.
- Eleven development screening runs, W&B offline, no upload. `evaluate_test: false` skips test scoring/metrics while preserving established dataset construction and masking. Validation NDCG@10 selects checkpoints and candidates. Test split metadata may still be loaded for the fixed mapping; no test performance is used.
- Further seeds, shuffle confirmation and held-out evaluation are a later stage, not part of this submission.

## Execution budget and ownership

- Location: university cluster through SSH alias `opus`. Heavy CPU/GPU work goes through SLURM.
- Full array: 11 tasks, partition student-nvidia, 1 GPU/4 CPUs/24 GiB per task, 03:00:00 wall-time, concurrency 2. Full allocation ceiling: 33 GPUh.
- Pilot allowance: one separate GPU task, same CPU/memory, 00:10:00 ceiling, all eleven configs for one epoch each with W&B disabled and no test evaluation; train-only loss/gradient diagnostics and checkpoint checks. Combined worst-case allocation is 33 GPUh + 10 GPUmin.
- No automatic training retries. Preserve failed runs. A source repair requires a fresh reviewed revision and explicit accounting before any replacement allocation.
- SLURM enforces resource/time ceilings after the interactive session ends. Active agent monitoring ends when the session closes; do not claim continuous supervision.
- Code destination: `/Ziob/333490/recsys-research-012`; output destination: `/Ziob/333490/recsys-research/research/experiments/012-lightgcn-profile-loss`. Reuse 011 environment/data read-only and explicitly set PYTHONPATH to the new source.

## Reviews

- Protocol review before implementation: approved the five-cell screen, fixed graph/reductions and literal coefficients. Required test deferral, independent gradient checks, CUDA pilot, and explicit full-plus-pilot accounting before launch.
- Independent implementation review approved the bounded CUDA pilot with no blockers. Reviewer executed 131 checks (37 new loss/validation tests, 94 graph/LightGCN/runner/plan checks); root executed the combined 170-test regression suite. Default loss/native baseline gradients, legacy/CSR checkpoint restoration, all five treatments, eleven-cell grid, and held-out deferral passed. Ruff check/format, targeted Pyright (0 errors/warnings) and whitespace checks passed. CUDA and full-array approval remain pending.

## Runs

- Not submitted yet. Record pilot and array job IDs after scheduler acceptance, with source revision, graph hash and log paths.
