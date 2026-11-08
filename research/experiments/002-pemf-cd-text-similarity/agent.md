# 002 — Agent working state

Ticket: [002-pemf-cd-text-similarity.md](002-pemf-cd-text-similarity.md)

## Progress

- Phase: all three models completed and independently accepted; short report ready.
- Scope: completed seed-0 MF, real-text and one fixed shuffled-profile control.
  Further seeds, permutations and tuning remain deferred.
- Shared dataset: prepared Musical Instruments, 20,328 users, 9,145 items,
  131,588 / 22,685 / 23,075 train / validation / test interactions.
- Protocol: [single-run v2 draft](../../eval_protocol_single_run.md). This changes
  the earlier tuning and seed plan; initial outputs are development evidence.
- Next action: deliver the short three-model report and discuss any follow-up.
  No additional jobs are authorized or active; tuning remains deferred.
- Blocker: none for reviewed development execution. GitHub push separately
  needs authorization and target repository.

## Initial planning notes (superseded by execution records below)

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
- At the pretraining-review phase, no runs had been launched.

## Modal setup (2026-11-08)

- User selected Modal and authorized setup; Modal CLI authentication succeeded
  for workspace `et1141`. The local Quadro M1200 is not the training target.
- Locked Modal 1.6.3 and python-dotenv 1.2.4 in the remote dependency group;
  Transformers 4.57.6 is a locked runtime dependency. Encoder imports now pass.
- Wrapper: `scripts/modal_train.py`; setup commands: [Modal guide](../../../docs/modal.md).
  Initial L4 default was changed to L40S after capacity was unavailable. Current
  bounds are 8 CPU cores, 16 GiB RAM, persistent data/cache/artifacts and no
  function retries. The L40S environment passed preflight and both full runs.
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
- Full baseline completed on source `8b13999`. Subsequent commit changes only
  documentation/status; maintained training and execution code are unchanged.
- Remote dirty flag from wrapper symlinks is retained, rather than claiming a
  clean remote tree. Exact local commit/bundle/source snapshot establish the
  maintained implementation; current results remain development evidence.

## Current runs

- 001 `48dbcdd8` completed: 37 epochs, selected epoch 27, 92.779 s training
  plus evaluation, test NDCG@10 0.0232736433. Independent final review accepted.
- 002 `a209efd3`, source `cafc80a67fc55b1c90cedc15735b1c56ad5afeaa`,
  [Modal](https://modal.com/apps/et1141/main/ap-3ZCUUR7oSKIGS6tGS0hkaB):
  finished exit 0, exact source checkout confirmed. Changes from 001's commit are only
  documentation/status; training, execution code and dependency lock are identical.
- No actual overlap of the full runs: 001 stopped early before 002 launched.
  The concurrency permission remains limited to the reviewed disjoint variants.
- 002 ran 129 epochs and selected epoch 119 (patience 10). Training plus
  evaluation: 333.971650216 s; worker: 463.663812463 s. Test NDCG@10
  0.027017371788616143, Recall@10 0.04958928070255246, HitRate@10
  0.05263675718221173, MRR@10 0.020634413085711775.
- [002 W&B](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/a209efd3).
  Canonical local download: `artifacts/a209efd3/a209efd3/`; remote path:
  `/artifacts/002-pemf-cd-text-similarity/a209efd3/` on Volume `recsysup-ranking`.
- Main took over supervision after the prior monitor hit an assistant usage
  limit. The cloud supervisor kept its deadline. On resume, actual state showed
  all apps stopped and complete persisted outputs; no duplicate training was
  launched. Intermittent container-exec stream errors were monitoring transport
  errors, not training failures.
- Stage outputs: [report](report.md), cached profiles/graph, selected checkpoint,
  all user predictions, diagnostics and independent review metadata. GPU work
  is finished; no additional model runs are active. All costs remain estimates.

## Final independent review

- Verdict: accepted for development final-result phase, no blocking findings.
- Both snapshots match exact source commits; maintained code and locks are
  identical between models. Manifest, split and resolved-config hashes match.
- Best epochs/patience, Adam 0.001 / weight decay 0 and update counts passed.
  MF used 3,483 selected-checkpoint steps; MF-text used 15,351. Objective scaling
  matches the explicit sampled L2 and unique-anchor similarity definition.
- Every validation and test user's relevance/history masks, per-user metrics,
  all 24 aggregates and independently rescored checkpoint top-20 list match:
  20,328 users per split for each run, zero mismatches.
- Cached counts match independent raw TRAIN-pair reconstruction exactly:
  131,539 usable reviews, 20,325 profiled users, three unprofiled real users.
  All 406,500 edges have positive cosine, normalized weights and no self/PAD
  edges; 68 deterministic rows independently match exact top-20 membership.
- Encoder outputs were not regenerated and graph top-20 membership was not
  recomputed exhaustively. Pretraining overlap remains unknown. Draft data/
  protocol and remote dirty symlinks prevent official eligibility.
- W&B summaries were checked against all local final metrics, then both
  `review_status` values set to `accepted`; `run_class=development` retained.
  Local `review.json` and run metadata record final review separately from exit.
- Encoding including model load: 115.764925 s; graph: 2.574044 s; all text-feature
  preparation: 119.554065 s. Profiles 31,225,344 bytes, neighbour arrays
  4,878,960 bytes. Median edge cosine 0.7388045, effective neighbours 19.99399,
  latent neighbour-mean/anchor norm ratio 0.7011695. Diagnostics are cached.
- Estimated configured-resource worker spend (pilot + both full runs): $0.3955.
  Using all completed L40S app durations gives about $0.45 before image-build
  CPU costs, not an invoice. All apps were confirmed stopped after completion.
- Independent report-only recheck passed: claims, metrics, gains, timings,
  epochs, source/link references and qualified external-repository context all
  matched evidence. Array sizes are labelled uncompressed and spending labelled
  estimated. No extra training or graph/model modifications were made.
- Accepted run/review metadata for both runs and 002 diagnostic script/JSON
  were backed up to their original Modal Volume run directories. Checkpoints,
  predictions, configs, profiles and graph were not overwritten.

## Deferred directions

- User proposed further seeds/permutations, adapting 005 to analyze current
  profiles/models, and a stronger embedder if text similarity is weak. Decide
  after these two results; no additional training is authorized in this stage.
- Suggested interpretation: a weak 002 result alone does not isolate the
  encoder; aggregation, neighbourhoods and penalty strength can also matter.
  Personality prediction from the rejected TripAdvisor labels is not restored.

## Next-stage proposal after the paired results (not launched)

**Superseded priority:** the user explicitly chose the shuffle first, before any
of the tuning trials below. Keep these as future proposals, not an active batch.

- User asked how to improve results and supplied
  `https://github.com/jame-RC/recsys-amazon-2023#readme` as numerical context.
  Its README reports Musical Instruments BPR 0.0211 and advanced BPR 0.0302;
  it uses Amazon 2023 and its metrics accept one target per case. This is
  order-of-magnitude context, not a matched benchmark for our 2018 cohort.
- Recommended first search: three plain-MF L2 values {0.001, 0.01, 0.1} and
  two real-text similarity coefficients {0.003, 0.03}, alongside the already
  evaluated settings. Keep dimension, learning rate, data, graph and seed fixed.
  Select by validation only; do not publish or inspect every trial's test score.
- Then a shuffled-profile control with the selected text model's exact settings,
  plus seed 1 for both selected models: eight new training runs in two phases.
  One shuffle is only an initial control, not the full two-seed/three-permutation
  claim rule. Additional permutations can follow if warranted.
- Reuse the validated 002 profile cache, with data/encoder/recipe/token-map
  identity checks. Current CLI needs explicit tunable settings, validation-only
  execution and safe cache reuse; these capabilities are not yet implemented.
- This changes the no-tuning v2 contract and requires a new declared tuning
  protocol before training. Expected cost from observed runtimes is roughly
  $1–2, not a quote or approved new allocation. No additional jobs launched.
- A stronger encoder is a later controlled variant; 005 can be adapted for
  profile/neighbour and user-gain analysis. These directions remain proposals.

## User-authorized shuffle first (2026-11-08)

- User: start with the shuffle to test the source of the gain, then write a
  short concise report; only after that consider tuning or other experiments.
- Scope: exactly one `mf-text-shuffled`, training seed 0 and permutation seed 0;
  all real 002 hyperparameters and shared evaluation remain fixed. No tuning.
- Source: accepted `a209efd3`; profile SHA-256
  `6e71f06b6968132edde57b16cd3e7899c0006f61e112da7f4718ea27c6b17562`.
  Validate cache/data/encoder/recipe/user-map identity and preserve original files.
- Permute vectors plus donor counts uniformly among 20,325 profiled IDs only,
  retain PAD and three unprofiled users, persist target-to-source mapping and
  rebuild the same graph. Dedicated RNG seed 0; no forced derangement/reselection.
- Independent protocol-assumption review found no blocker. Same v2 evaluation
  ID is appropriate for this model/control extension; single-shuffle claims must
  remain descriptive. Code/cache validation and full-size CPU dry run pending.
- Reuse the verified training pilot. Additional diagnostic allowance: CPU-only
  cache/permutation/graph check at most 60 seconds, analytic fixture tests;
  no new GPU pilot. Full control deadline 2700 s, online W&B, same L40S limits.
- Total stage cap remains $5 including the prior approximately $0.45. A maximum
  full control costs around $1.84 plus overhead at configured rates; expected
  cost based on real-model timing is around $0.2–0.3. No quality-based retry.
- Implementation ownership is separate from independent review; final training
  waits for code-review evidence covering the actual committed source.
- Implementation verification: 35 focused cache/permutation/supervisor/profile
  fixtures passed in 31.38 s; focused Pyright zero errors/warnings; Ruff checks
  and format passed. Main Modal argument-forwarding/import smoke passed without
  cloud execution. Existing training/encoder source files remain unchanged.
- Independent pretraining review: approved for exactly one development control,
  no blockers. Reviewer independently ran 28 passing fixtures and inspected
  final code, protocol and Modal parameter forwarding. Full-size CPU dry run
  passed in 22.187 s, including 19.516 s graph construction with four threads.
- Diagnostic retention: the first 60-second watchdog attempt expired without
  stage output (imports/checkpoint loading and concurrent local tests were inside
  that allowance). No training/cloud work or source writes occurred. One isolated
  NumPy-only retry was authorized and passed; no further retry was run.
- CPU dry run verified 20,329 rows, 20,325 profiled real users, zeros fixed at
  IDs [0, 2051, 9723, 12703], a bijection with donor counts, unchanged legacy
  NumPy RNG state and one eligible fixed point. All 406,500 edges passed positivity,
  row sums and no-self/PAD checks; eight anchors independently matched exact top-20.
- Prespecified permutation SHA-256 (little-endian int64 source-index array):
  `3d19e05d97547c566287de903e4afddb28a959b4990340b6ae5799fa4d53f2f1`.
- Reviewed implementation SHA-256: profile cache
  `f1c68b7cb8cd06bcba398e3ce4424a9f2ec9a77c6d24fb1bf68db0b048c132f5`;
  ranking runner `c2e8b4b636a011290dabdd5dfb99d9a2741af1e352c805675f89090b33ba0d27`;
  Modal wrapper `51dccc534c68626c9334fe3dc61b632511d9496806383b422fa5a9f7bf1ffb6e`.
- Remote execution snapshot/cache identity, actual runtime and final results
  remain post-run review requirements. Official/robustness claims are not approved.
- Final precommit formatting changed only the graph-finished heartbeat line wrap;
  actual committed runner SHA-256 is
  `83b1849bca6142a24e93fe6b92f11bce576fb25defcc79909b3d330fff3fac22`.
  No expression or scientific behavior changed. Final source: commit
  `ad7c2972c50ced0e207a3f161d323f37bc60b001`; commit hooks passed.

## Shuffled control result

- Run `71364fc5`, name `002-mf-text-shuffled-s0-a1`, source `ad7c297`:
  [W&B](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/71364fc5),
  [Modal](https://modal.com/apps/et1141/main/ap-ku3ZUy1fTBP5V3YYBALFTM).
  Finished exit 0, 46 epochs, selected epoch 36, patience 10. No failed training
  attempt or retry. Canonical local artifacts: `artifacts/71364fc5/`.
- Validation NDCG@10 0.029464329512058882; test NDCG@10
  0.023920723039904657, Recall@10 0.045167333253528466, HitRate@10
  0.048209366391184574, MRR@10 0.017809335625894054.
- Training/restored evaluation: 112.785273284 s; recorded worker: 119.523007886 s;
  app duration 149 s. Cached features only, graph reconstruction 2.188223 s.
- Runner checks passed: vectors and counts equal source at the saved mapping,
  source tokens unchanged, PAD/three unprofiled rows fixed, one eligible fixed
  point and expected permutation hash. Checkpoint finite at epoch 36, Adam
  4,644 steps; 20,328 validation and test user exports each. Independent final
  all-user rescore/review accepted this control with no blocking findings.
- Real-vs-shuffle test NDCG@10: +0.003096648748711486 absolute, +12.9455%
  relative. Shuffle-vs-MF: +2.7803%. No decomposition of the gain into causal
  percentages is claimed. This is one seed and one prespecified permutation.
- All six Modal apps are confirmed stopped, zero active GPU tasks. Total L40S
  app duration 807 seconds gives about $0.55063 at configured rates, before
  image-build CPU costs. This is an estimate, not invoice/balance evidence.
- The long initial comparison report was replaced by the user's requested short
  three-model report; detailed evidence remains here and in run artifacts.
- Independent control review verified all 85 snapshot files against `ad7c297`,
  identical training/encoder/lock files versus the references, data/config/cache
  identity, exact vectors/counts from the prespecified mapping and all graph
  structural/weight checks plus 72 exact top-20 anchors. Every validation/test
  user checkpoint score ranking, mask, per-user metric and all 24 aggregates
  matched independently (40,656 top-20 lists, zero mismatches).
- Reference metric hashes remain unchanged: MF
  `66ae2dd2c31349992d3fad5886e2b68783cc1bc2b35f452d2c976b6d348a7549`;
  real text `49546bc80f03e32db7b722b5907bdaaed032ea1a426c756398dd072377f215de`.
- Final interpretation: real profiles beat this one fixed shuffle by 12.9455%
  NDCG@10. This supports further testing of profile assignment beyond the matched
  penalty in this comparison. It is not a robustness or causal confirmation;
  one training seed and one permutation do not complete the planned wider controls.
- The user's shuffle-first order superseded the proposed tuning batch. No
  hyperparameter search, additional training seed or new encoder was run.
- Final short-report recheck approved the three-model table, gains, timing,
  review statement and limited interpretation, with no remaining findings.
- W&B control status is now observed `finished` / `review_status=accepted`,
  `run_class=development`; all 24 online metrics matched local within 1e-12.
  Final `run.json`/`review.json` and the pre-review runner-verification snapshot
  were backed up to the original Modal run directory. Model outputs were not
  overwritten. Both reference W&B statuses remain accepted.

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
- Ruff check and formatting passed for all six new Python files. Final focused
  Pyright passed with zero errors after installing locked encoder dependencies
  and correcting the token argument type. The 32-test focused suite passed.
- Entrypoint help and Python compilation passed. Subsequent actual Modal
  preflight, pilot and both full runs verified encoder loading, GPU fit, early
  stopping and completed-run artifacts as recorded above.
- Entrypoint: `python -m recsysup.training.ranking_run --variant mf` (or
  `mf-text`) with required `--max-seconds`. `--pilot --epochs 2` skips test
  evaluation. The parent owns the child, captures `process.log`, enforces the
  deadline and preserves abnormal startup records. Do not overlap attempts of
  the same variant; only the reviewed disjoint-variant exception is permitted.
