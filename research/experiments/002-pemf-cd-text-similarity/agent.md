# 002 — Agent working state

Ticket: [002-pemf-cd-text-similarity.md](002-pemf-cd-text-similarity.md)

## Progress

- Phase: baseline pilot passed; full MF active, MF-text ready for launch.
- Scope: one seed-0 MF + frozen text similarity run, paired with one 001 MF run.
  Further seeds and shuffled controls are deferred by the user (2026-11-08).
- Shared dataset: prepared Musical Instruments, 20,328 users, 9,145 items,
  131,588 / 22,685 / 23,075 train / validation / test interactions.
- Protocol: [single-run v2 draft](../../eval_protocol_single_run.md). This changes
  the earlier tuning and seed plan; initial outputs are development evidence.
- Next action: start MF-text alongside MF, then compare selected-checkpoint
  test results. Both full runs use online W&B.
- Blocker: none for reviewed development execution. GitHub push separately
  needs authorization and target repository.

## Decisions and resources

- 2026-11-08 (user): one training run for 001 and one for 002 now; other seeds
  and shuffles later. User confirmed the actual current GPU is M1200 and said
  elapsed time matters more than remote pricing. Remote setup is not complete.
- Proposed first defaults: frozen all-MiniLM-L6-v2, 384 dimensions, training
  review means, exact positive-cosine top-20 row-normalized neighbours; MF 64
  factors, seed 0, lr 0.001, L2 0.0001, similarity coefficient 0.01. Full details,
  objective reduction and encoder-overlap limitation are in the protocol.
- User profiles require about 30 MiB; top-20 neighbour indices plus weights
  require about 5 MB. A dense float32 user matrix would require about 1.54 GiB.
- Local verification: PyTorch detects Quadro M1200, 4 GB, compute capability 5.0;
  a CUDA tensor operation succeeded. No runtime estimate has been measured.
- Proposed budget pending user response: a 15-minute diagnostic allowance and
  two hours total on an RTX 4080. This is not approval to run on the M1200.

## Reviews and runs

- Research consultation completed: explicit defaults and minibatch weighting
  documented; no training or downloads performed by Researcher.
- Independent scientific and execution code review: approved for development
  pretraining scope, no remaining implementation blockers. Execution requires
  a resolved location/budget. Official eligibility is not approved.
- Text profile fixture tests: three passed (normalization, graph tie/self/missing
  handling, and held-out-text exclusion). These are code tests, not training.
- No runs launched. No remote resources rented.

## Modal setup (2026-11-08)

- User selected Modal and authorized setup; Modal CLI authentication succeeded
  for workspace `et1141`. The local Quadro M1200 is not the training target.
- Locked Modal 1.6.3 and python-dotenv 1.2.4 in the remote dependency group;
  Transformers 4.57.6 is a locked runtime dependency. Encoder imports now pass.
- Wrapper: `scripts/modal_train.py`; setup commands: [Modal guide](../../../docs/modal.md).
  Default L4, 8 requested CPU cores, 16 GiB RAM, persistent data/cache/artifacts,
  no function retries. Actual GPU and environment remain pending preflight.
- User provided W&B credentials in ignored `.env`; only W&B keys are sent to
  the named secret through `scripts/modal_wandb.py`. No secret values are logged.
- Independent Modal wrapper review: no blockers for setup/no-training preflight.
  Reviewer verified manifest, three splits, raw hash, installed SDK semantics,
  frozen dependency build, source bundle boundaries and no-training branch.
  Follow-up approved pinned uv 0.13.7 and allowlisted dotenv secret handling.
- Review fingerprints: Modal wrapper `5eb1e8f8532fcf8c55729dd6bcaf75abc607de64824435f2e8a4f932ea51c760`;
  helper before formatting/comment-only edits `1ae370a4b036abec45bad5188833ad02d2cc7ae11e48c2a7331d0396b047c49f`.
- Main preparation/ranking/profile/supervisor suite: 32 tests passed, four
  upstream compatibility warnings. No training diagnostics were executed.
- Setup preflight is bounded to 600 seconds and performs CUDA arithmetic,
  imports, checksum checks and CLI help only. It is not a training pilot.
- Current GitHub state: no remote and no saved Git Credential Manager GitHub
  account. GitHub login to Modal does not authorize GitHub repository pushes.

## Authorized execution budget and preflight evidence (2026-11-08)

- User authorized spending from the $30 Modal credit balance without asking for
  routine technical steps, then clarified this stage should cost only a few
  dollars and preserve the remainder for future experiments. Stage cap: **$5**,
  target $2–4, including setup, pilot and both requested runs. The $30 balance
  is not a spending target. Stop rather than exhaust it.
- Hardware: L40S, CPU request/limit 8 physical cores, memory request/hard limit
  16 GiB, numerical-library threads capped at 8. CPU limits use Modal soft
  throttling; spend must be monitored externally. One invocation per variant.
- Diagnostic allowance: one MF pilot, one epoch, maximum 300 seconds of the
  ranking supervisor; no test evaluation and W&B disabled. No repeated tuning
  pilots. Encoder loading/encoding is monitored in the single 002 run.
- Requested full runs: seed 0 MF and seed 0 MF-text, at most 2700 seconds each,
  cap 300 epochs / patience 10 as in the protocol. No additional seeds,
  permutations, sweeps, EASE or other baselines in this stage.
- Modal functions reserve 120 seconds beyond the ranking limit for checkout,
  checks and persistence; startup/shutdown and image-build cost also consume
  the $5 stage allowance. Allow at most one routine repair/retry total within
  that same allowance; research-critical repairs require targeted review.
- Stop on nonfinite state, confirmed failure, supervisor deadline, or remaining
  budget insufficient for the next job. Keep failures and partial checkpoints.
- Current [Modal list prices](https://modal.com/pricing), checked 2026-11-08:
  L40S $0.000542/s, CPU $0.0000131/core/s, memory $0.00000222/GiB/s. At the
  configured requests/limits this is about $2.46/hour. 5700 seconds of pilot/full
  supervisor time plus three 120-second cleanup allowances is about $4.13;
  keep the remainder for startup, preflight and image build. This is a bounded
  estimate, not an invoice. No regional multiplier or non-preemptible premium.
- Preflight source: commit `1d0c1f8fe19ec032560cb86481f5c0bb51889f8b`, frozen
  image `im-J6WgH6WojhdeazXYXrlMcy`; image build completed in 32.21 seconds.
- First app `ap-a8mV2FFcMCpd4CU1bzHejB` uploaded all five expected files, then
  queued on unavailable L4 capacity. User supplied Modal's GPU_L4 queue message.
  Orchestrator stopped this owned app; no L4 worker or training was started.
- L40S preflight `ap-VtfXWA0Q3IFEEQBbD3gSTd` completed with exit 0. Actual
  NVIDIA L40S CUDA arithmetic passed, Torch 2.6.0+cu124 / CUDA 12.4 and
  Transformers 4.57.6 imported. Raw data, manifest and three split checksums
  passed remotely; ranking CLI help passed. Volume round trip and secret
  injection therefore succeeded. No model encoding/training or W&B run created.
- W&B named secret `recsysup-wandb` creation succeeded. Local W&B API returned
  an authenticated viewer object; a subsequent display-only `.get()` call on
  that object failed because the SDK returns User rather than dict. Authentication
  itself succeeded; no secret values were displayed.
- Run links: [L4 queue attempt](https://modal.com/apps/et1141/main/ap-a8mV2FFcMCpd4CU1bzHejB),
  [successful L40S preflight](https://modal.com/apps/et1141/main/ap-VtfXWA0Q3IFEEQBbD3gSTd).
- Independent targeted review approved the 300-second pilot, then both bounded
  development runs after inspection of pilot health and remaining budget. Reviewed
  wrapper SHA-256 `b83234c96cf4491627ce1fa6526c00c809137d1b75a8618f94558529c67d44f6`;
  Modal guide `1f2a3f675495aadaa0f0404450954a4df4a680c21c17006da11029842ed2635b`.
  CPU soft throttling is an explicit limitation; no automatic full-budget retry.
- Local setup evidence: `../001-pemf-cd-reproduction/artifacts/modal-preflight-20261108/preflight.json`.
- Pilot `3e73714d` passed: epoch/validation 3.919 s, worker 15.371 s, finite
  parameters/loss, 129 Adam steps and successful checkpoint reload, no test
  output. Details and full baseline run `48dbcdd8` are in 001 state.
- Execution-only concurrency change independently reviewed: permit exactly one
  001/MF and one 002/MF-text app concurrently, with distinct output paths,
  immutable uploaded inputs, no uploads/cleanup and no overlapping duplicate
  variant/retry. RecBole save caches are disabled or checkout-local; only 002
  writes encoder caches. Modal v1 supports disjoint-file concurrent writes.
  Aggregate spending is supervised; peak planned rate doubles to about $4.91/h,
  while nominal total GPU-seconds and the $5 stage cap remain unchanged.
- Full baseline is active on source `8b13999`. Subsequent commit changes only
  documentation/status; maintained training and execution code are unchanged.
- Remote dirty flag from wrapper symlinks is retained, rather than claiming a
  clean remote tree. Exact local commit/bundle/source snapshot establish the
  maintained implementation; current results remain development evidence.

## Deferred directions

- User proposed further seeds/permutations, adapting 005 to analyze current
  profiles/models, and a stronger embedder if text similarity is weak. Decide
  after these two results; no additional training is authorized in this stage.
- Suggested interpretation: a weak 002 result alone does not isolate the
  encoder; aggregation, neighbourhoods and penalty strength can also matter.
  Personality prediction from the rejected TripAdvisor labels is not restored.

## Implementation evidence (2026-11-08)

- `ranking.py`: SHA-256 `8ff4f1105eba2551c5a979e04428960b6ceec5356984a0991929b80cb7a5de51`.
- `text_profiles.py`: SHA-256 `e9705b028d5d5f3aec3fa4216e4cb234bbd4947aa304c47e4409bd8e8359a08e`.
- Runner review revision: `4a53f4ea5f752d0f9d876a231231f76b2fc5fb25b87830b5ca7e7139e8239e93`.
  Final runner `bd322622e665f21dbe1912df98579a23d4e430f3e22ab6cf056163c3c6f6864f`
  differs only by passing the token ndarray as `.tolist()` to the profile
  aggregator to satisfy its Sequence annotation; no scientific behavior change.
- Main focused checks: 16 ranking/profile tests passed; two supervisor fixtures
  passed without launching a process. Independent reviewer reproduced core and
  supervisor checks. Four upstream RecBole/pandas/NumPy warnings remain.
- Ruff check and formatting passed for all six new Python files. Implementer's
  ranking module/tests Pyright passed; main's broader Pyright found the token
  argument mismatch (corrected) and absent `transformers` (still unresolved).
- Entrypoint help and Python compilation passed. No timing or learning pilot
  has run. Encoder model download/loading, GPU fit, early stopping and completed
  run artifacts remain unverified.
- Entrypoint: `python -m recsysup.training.ranking_run --variant mf` (or
  `mf-text`) with required `--max-seconds`. `--pilot --epochs 2` skips test
  evaluation. The parent owns the child, captures `process.log`, enforces the
  deadline and preserves abnormal startup records. Keep one run at a time.
