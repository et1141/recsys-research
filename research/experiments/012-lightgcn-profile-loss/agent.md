# 012 — Working state

## Progress

- 2026-11-30: User requested implementation of all five discussed losses, literal coefficients {0.001, 0.01}, a separate branch based on PR #3, and submission to SLURM.
- Phase: full screening array running; initial task health verified and monitoring handed back to the researcher. Full results and confirmation stage remain outstanding.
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
- Reviewed and deployed source commit: `0168d02b09575611896a52fd17eee7f25475c52e`; clean local and remote trees. Branch pushed to origin. Remote environment is a read-only reuse of 011's `.venv`; PYTHONPATH explicitly selects 012's `src`. The environment symlink is excluded only through remote `.git/info/exclude`.
- Independent deployment checks verified all eleven actual YAMLs, unchanged hyperparameters and test deferral. Frozen graph SHA-256: `a899460fcd75debfa2842586205dfbe47797f3e73ea67207aa967cd6764e23c7`. Run list SHA-256: `c7ffac7ec68c3304fb0d30bbd16106168d137d3cafd4c5154574667ce6ff4120`. Plan SHA-256: `9890dc0c284292824351ee1831065a673ffd0117c988a576693d58a54903a9de`.

## Runs

- Pilot `20081`: FAILED exit 1 after 44 seconds, before any training. A trailing CR introduced by PowerShell SSH script transport malformed the experiment-path argument. Source and generated configs were unchanged. Retained log: `<output>/logs/pilot-20081.log`; retained empty output is in a sibling directory whose name ends in a literal CR. No checkpoint or pilot receipt was created.
- Independent targeted review verified the transport-only failure and approved one same-source replacement through validated LF-only/base64 command transport. The requested replacement limit was 00:09:15; scheduler accounting reports 00:10:00. Subsequent submissions must use whole-minute limits and verify the scheduler's actual accepted limit. Actual diagnostic GPU consumption remains bounded by 600 seconds across attempts.
- Replacement pilot `20082`: FAILED exit 1 after 80 seconds at the baseline checkpoint-output comparison. A one-epoch baseline completed and saved; repeated CUDA sparse propagation differed by at most 2.98e-8, failing an inappropriate bitwise forward assertion. Raw failure receipt `<output>/artifacts/pilot-20082/pilot.json` and log remain unchanged. No treatment cell was completed. Total diagnostic allocation consumed: 124 GPU-seconds.
- Bounded diagnostic repair: keep exact checkpoint-state equality, but compare repeated FP32 CUDA sparse forwards with explicit rtol 1e-5/atol 1e-7 and record maximum absolute difference. Loss/model/config coefficients remain unchanged. A replacement requires independent targeted review, a whole-minute limit of 00:07:00 and verification of that limit in SLURM, so 124 + 420 = 544 seconds is below the original 600-second allowance. No full-training retries are authorized.
- Full CLI deployment correction: processed data now resides physically inside checkout 012 instead of a symlink outside the repository. All four files (6,520,795 bytes) match 011's relative paths and SHA-256 values; receipt `<output>/data-deployment.json`. This preserves the dataset while satisfying the CLI's repository-containment check.
- Targeted independent review approved the diagnostic checkpoint repair; Ruff/Pyright passed. Source revision `56ab94324deddba428daabbda0bc56d8e3777aa3` is committed, pushed and deployed clean through a fast-forward. No loss/config/graph changes. Reviewer also verified physical data containment, all frozen data hashes and finite tensors in the retained failed baseline checkpoint.
- Pilot `20083`: COMPLETED exit 0 in 150 seconds; actual `TimeLimit=00:07:00` verified through `scontrol`/accounting. All eleven cells passed finite CUDA loss/gradient checks, parameter updates, exact checkpoint state restoration and tolerance-based sparse forward checks. Initial penalties had zero direct item gradient; final penalties had nonzero item gradients. Maximum observed forward absolute difference: 1.192e-7; no bitwise forward/rank reproduction claim.
- Pilot receipt: `<output>/artifacts/pilot-20083/pilot.json`, SHA-256 `2aa3c26f56775f6d7d75eb0939f556b4d8a27537f2ea692b695c8b632e18bd00`; log `<output>/logs/pilot-20083.log`. All metrics were validation-only. Weighted-profile/BPR gradient-norm ratios ranged from about 0.001598 to 4.577 across cells; literal coefficients were not changed. Equal lambda is not equal effective regularization.
- Total pilot GPU allocation consumed: 44 + 80 + 150 = 274 seconds (4m34s), below the original 600-second allowance.
- Final independent pilot review approved the full frozen eleven-run screen at source `56ab943`, three hours per task, explicit `--array=0-10%2`. Reviewer programmatically reconciled all pilot native configs with TSV/YAML, graph/data identities, literal coefficients, intended gradient paths, validation-only metrics and checkpoint receipts. No implementation/pilot blockers remained. Full scheduler task count, throttle and actual limits must be verified after acceptance.
- Full array `20084`: accepted on 2026-11-30 at scheduler time 08:24:23. `scontrol` verified all eleven tasks `0-10%2`, throttle 2, actual time limit 03:00:00, partition student-nvidia, 1 GPU/4 CPUs/24 GiB per task. Runtime source remains the clean reviewed `56ab943` checkout. Logs: `<output>/logs/train-20084-<task>.log`; run manifests/checkpoints/metrics: `<output>/artifacts/<run-id>/`. No automatic full-training retries.
- Initial health handoff: tasks 0 and 1 running, nine pending `JobArrayTaskLimit`; both completed epoch 0 with finite training losses and saved `best.pt`. Baseline run `pqesynzz`, mean-final lambda 0.001 run `uwqszwpb`. Both manifests verify clean `56ab943`, 012 CWD/source, seed 0, 300 epochs, `evaluate_test=false`, offline W&B and pending scientific review. Data hashes match the copied inputs; treatment graph identity matches `a899460...`. Active agent supervision ended after this check; SLURM limits remain in force. No completion/result claim or automatic retry.

## Reproduction and monitoring

Run from `/Ziob/333490/recsys-research-012`, with PYTHONPATH set to its `src`. The frozen generated plan/configs reside in the output directory, separately from committed source.

```bash
CODE=/Ziob/333490/recsys-research-012
EXP=/Ziob/333490/recsys-research/research/experiments/012-lightgcn-profile-loss
squeue -j 20084
sacct -j 20084 --format=JobID,State,ExitCode,Elapsed,Timelimit
PYTHONPATH="$CODE/src" "$CODE/.venv/bin/python" \
  "$CODE/research/experiments/012-lightgcn-profile-loss/cluster/summary.py" "$EXP"
```

The summary lists existing run manifests. Reconcile it with all eleven `runs.tsv` rows before reporting completion. Finished execution is not independent scientific acceptance; run `review_status` remains pending until result review.
