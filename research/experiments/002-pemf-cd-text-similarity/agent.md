# 002 — Agent working state

Ticket: [002-pemf-cd-text-similarity.md](002-pemf-cd-text-similarity.md)

## Progress

- Phase: implementation reviewed; configuring Modal and authenticated preflight.
- Scope: one seed-0 MF + frozen text similarity run, paired with one 001 MF run.
  Further seeds and shuffled controls are deferred by the user (2026-11-08).
- Shared dataset: prepared Musical Instruments, 20,328 users, 9,145 items,
  131,588 / 22,685 / 23,075 train / validation / test interactions.
- Protocol: [single-run v2 draft](../../eval_protocol_single_run.md). This changes
  the earlier tuning and seed plan; initial outputs are development evidence.
- Next action: finish Modal source bundle and W&B secret, run the no-training
  preflight, then resolve the pilot/full-run allowance and start the two runs.
- Blocker: remote image/GPU/Volume behavior is not yet verified. GitHub push
  requires account authorization and the intended repository. No training has run.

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
