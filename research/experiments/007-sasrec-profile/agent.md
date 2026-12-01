# Experiment record

Phase: complete. All fifteen overnight fits/evaluations and the separately
recovered collection outputs passed independent development result review. The first comparison
remains complete and independently reviewed. Static/residual variants and lambda
search remain out of scope. See the dated overnight amendment below.

## Authority and budget

The user requests neighbourhood regularization for SASRec on Instruments, with
text embeddings or the existing 18 features. The user delegates method choices,
allows Slurm, requests no questions, and sets an eight-hour bound.
The first session could not execute commands because Bubblewrap failed.
The user restored execution and requested launch on 2026-11-30.
The old Monday 07:00 deadline had passed. Root adopts the same eight-hour bound
from resumed work at 2026-11-30 19:42:35 UTC. Absolute stop:
2026-12-01 03:42:35 UTC (04:42:35 Europe/Warsaw).

Diagnostic allocation: one GPU for at most one hour, including
fresh text encoding and five two-epoch pilots, each at most 600 training seconds.
Full allocation: at most six elapsed hours, including validation, seed repeats,
controls, and test export. Both phases also obey the absolute stop. No automatic requeue
or retries. At most one bounded repair requires preserving the failed attempt
and a new reviewed source snapshot; all time remains inside the same budget.
New storage target: at most 30 GiB. Ordinary tests run on CPU with W&B disabled.

## Source and execution

Workspace: `/home/i333490/recsys-sasrec-007`, branch
`experiment/007-sasrec-profile`, cloned from clean local source commit `c5ec0d6`.
Durable outputs:
`/Ziob/333490/recsys-research/research/experiments/007-sasrec-profile/artifacts/`.
Development runs use an immutable source snapshot and its per-file SHA256 list.
The shared existing environment supplies Torch 2.6.0+cu118 and RecBole 1.2.0.
An isolated directory supplies declared encoder dependencies; no shared environment
is changed. Record exact package versions with each operation.
W&B is disabled. Results are development evidence, not official comparisons.

## Method

For prefix H, native SASRec produces query h=f(H). Item scores are h dot e_i.
The residual control adds learned p_u to h. Its graph treatment adds
lambda times E[(p_u-p_v)^2], averaged over hidden dimensions and eligible anchors.
Query consistency uses lambda times E[(f(H)-f(H_v_train))^2], with no user table.
Target consistency uses lambda times E[((f(H)-f(H_v_train)) dot (e_pos-e_neg))^2].
The same anchor positive and sampled negative appear on both sides. Comparing
each user's score on a different item would confound agreement with item effects.
This transfers ranking supervision; it does not prove a neighbour preferred the
anchor's positive. Each anchor samples one neighbour from fixed normalized cosine
weights. Gradients reach both contexts and, for target loss, the shared item pair.
Both contexts use ordinary independent training dropout masks.

Static pairwise smoothing differs from the older barycentre penalty. All three
new penalties use a mean reduction; vector penalties divide by hidden dimension.
Do not compare their lambda values as equal-strength interventions.

## Data boundary

Raw source SHA256:
`e3ae8a3f0d70bf63242a49539a8847d30216a3aa2938c049c7f43d0473fef1bc`.
Reuse maintained `amazon-instruments-sequential-recbole-v2` preparation:
latest pair, normalized user-text deduplication, iterative 5-core, final two
interactions held out, remaining TRAIN chronological prefixes. Timestamp ties use
item-token order. Full-catalog evaluation masks all TRAIN history at validation,
and TRAIN plus validation at test. TRAIN negative sampling excludes only TRAIN.
The raw catalog and preprocessing use all splits: the protocol is transductive.

Text profiles select exact deduplicated TRAIN pairs. Frozen MiniLM revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, masked mean pooling, 256 tokens,
unit review vectors, mean per user, unit user vectors. Positive cosine top 20,
self and PAD excluded, normalized edge weights. Shuffle whole profiles with
permutation seed11 before rebuilding the graph. Explicit token remapping aligns
graphs and cached TRAIN contexts to RecBole user/item IDs.

Existing EXP011 18-feature user profiles use a different temporal unit split;
its finished graph is not reused. Full TRAIN text can include a historical TRAIN
target's review, and neighbour latest TRAIN contexts may postdate that target.
No validation/test text enters features. Test prediction may append the user's
own validation item, while graph and regularizer contexts stay frozen at TRAIN.
Preparation reports tie and cold-target counts. No strict temporal claim.

## Selection and runs

Backbone: hidden size 64, two blocks, two heads, length 50, dropout 0.2, Adam 0.001,
batch size 256, native BPR with one uniform negative, patience 8.
Evaluation batch size 262144. For this sequential loader, RecBole counts
interactions, so validation fits the full cohort in one batch. The earlier
candidate-budget interpretation was incorrect. Single-GPU pilots passed with
this setting; keep it fixed in the three-arm comparison.
The original serial plan used 150 epochs and an 1800-second training cap. The
parallel amendment below replaces these limits before any full-run outcomes.
Exhaustion is a failed attempt,
not an early-stopped success. The parent allocation also bounds preparation.

Five pilots exercise every mode for two epochs with no test access.
Inspect finite parameters, item/transformer/residual updates, and exact checkpoint
restoration before the full phase. Full launch reuses the same verified source
and preparation and checks the pilot records.

Seed 0 search: plain and residual controls; lambda 0.001/0.01/0.1 for each of the
three penalties. Validation NDCG@10 selects the positive weight; ties use smaller
weight. Compare against the correct zero control; zero wins ties. If zero wins,
retain the positive treatment only as an explicitly labelled diagnostic.
Run all five selected positive/control arms on seeds 1/2, plus shuffled controls
for each penalty on seeds 0/1/2. Freeze every selected checkpoint hash before the
first test call. Selection uses only seed 0 validation; other seeds assess the
fixed configurations. Retries are never treated as new seeds.

## Reviews and evidence

Initial independent review found no development-pilot blocker in the maintained
split, negative sampler, or evaluation masks. It requires the transductive limits,
tie counts, and TRAIN-unseen target counts described above.
New model tests cover native parity, independent penalty arithmetic, gradients,
weighted sampling, PAD/zero-degree checks, and checkpoint continuation with Adam
and Torch RNG under dropout. Implementer reports 16 passing tests.
Fresh independent code/launch review is in progress. Current findings corrected:
reset training RNG after all constructors; distinguish the selected zero control
from a retained positive diagnostic. Exact source binding is pending.

Root executed 36 focused tests: all passed in 62.91 seconds (174 upstream warnings).
Ruff and shell syntax checks passed. The source manifest SHA256 is
`42d13834042498cbcb0044ec398ca5b441917e07bd30b5c94a2a89f720a15c9a`.
The independent reviewer executed 25 tests and approved the unchanged model and
runner for the bounded development pilot. Root verified snapshot identity and
the Slurm script. This is not full-training acceptance.

Delegated Runner and final artifact Reviewer turns failed on account usage limits
before submission. No delegated job was launched. Root took back sole job control
after checking the empty queue. These failures do not count as independent review.
Exact evidence is in artifacts/pilot-review.json and artifacts/pilot-launch.json.

Independent launch review now accepts the exact snapshot for the full phase,
subject to five healthy pilots and measured feasibility for 30 nonpilot fits and
24 test exports before the deadline. The reviewer independently executed the
11 adapter tests and the prior 25 objective/split/training tests. All 61 manifest
files still match. Evidence: artifacts/independent-launch-review.json, SHA256
`9f7c04e567994b707c2bb2e96cd9dfac381ff0e59f874f16c7136ae5d8a5e04c`.
The manifest also includes Python and test cache files created during review;
execution disables bytecode writes and checks the same complete manifest.

Runner resumed after the user requested continuation. Root transferred sole
Slurm control of job 20122 to Runner. No duplicate job was submitted. GPU:
NVIDIA GeForce RTX 3080, 10 GiB, on opus2.

Next: inspect preparation and all five pilot results. Confirm measured runtime
before the full comparison. No test has been read.

## Parallel budget amendment — 2026-11-30

The first two pilots passed. Warm epochs took 19.29 seconds for plain SASRec
and 20.39 seconds for the residual control. The original serial plan cannot
reliably finish 30 full fits in six hours. No full fit has started, and no test
score has been read.

The user explicitly permits unrestricted use of the Slurm queue. The earlier
one-GPU limit was Root's execution choice, not a user resource restriction.
Use at most four concurrent single-GPU workers on opus2/opus3, with a CPU-only
controller on another node. Keep the same absolute stop and six-hour full-phase
elapsed cap. Do not start the full phase until all five pilots pass and the
slowest measured mode supports the plan. Each worker uses four CPUs and 20 GiB.

Freeze a common maximum of 60 epochs and patience 8 for every arm, seed, and
shuffle before the full phase. Each fit gets at most 3600 training seconds.
This compares equal data passes, not equal compute. Best VALID chooses each
checkpoint. Report actual epochs, best epoch, and wall time. Mark a best epoch
near 60 or continued validation improvement as possible nonconvergence. A
negative result means no gain within this training budget.

Researcher endorsed the matched epoch budget before full outcomes. Independent
Reviewer found no scientific blocker in the plan. A new review must check the
external parallel controller and bind its exact source before launch. The
native worker snapshot and its existing manifest remain unchanged.

Three stages: all 11 seed-0 search fits; all 19 fixed replication/control fits;
then all 24 selected checkpoint hashes are frozen before the test stage. All
required fits in a stage must finish before the next stage. Four workers is the
total cap, with no stage overlap. No selective retries or performance-based
omissions. On failure or deadline, preserve all outputs and report incomplete.

## Fast first comparison — user correction, 2026-11-30

The user asks for results as soon as possible and explicitly defers multiple
seeds. The 30-fit plan above is cancelled for this execution. It was never
submitted. Preserve it as a deferred option, not current work.

Run only three fits: native SASRec, query consistency, and target-margin
consistency. Use seed 0, real TRAIN-text graph, fixed lambda 0/0.01/0.01,
maximum 20 epochs, patience 4, and at most 1800 training seconds per fit.
No tuning or selection between methods. Best validation selects a checkpoint
inside each fit. Freeze all three hashes before any of the three TEST calls.
Do not infer seed stability, convergence, or text-graph specificity from this
screen. User residual/static and shuffled controls remain deferred.

At most three actual concurrent GPU tasks (the array scheduler limit is four).
Controller: one CPU and 2 GiB on opus2, at most one elapsed hour. Each GPU task:
one GPU, four CPUs, 20 GiB. Keep the original absolute stop as a second guard.
Measured fit projections: plain 7 minutes, query 13 minutes, target 12 minutes.
With concurrent allocation, allow about 15–20 minutes plus queue delay.

Pilot 20122 passed all five modes in 9 minutes 43 seconds. Probe 20123 passed two
CPU array tasks. Real Slurm accounting needs `sacct --array` and `JobID`, not
`JobIDRaw`. The latter returns underlying numeric IDs. Preserve the virtualenv
Python symlink path; resolving it to `/usr/bin/python3.12` loses its packages.
The quick controller tests cover these execution defects before launch.

Slurm reports both GPUs on opus0 and opus1 allocated. Their GPU models have not
been verified in this session. The confirmed GPUs on opus2/opus3 are RTX 3080.
Use available cards rather than wait for opus0. Sole job control stays with
Runner until an explicit handoff to the scheduled controller after launch.

## Execution repairs — 2026-11-30

Controller job 20125 failed because `sacct` on its compute node returned an
error. It cancelled array 20126 before any fit started. The same accounting
command works on the login host. A reviewed retry moved only the CPU scheduling
controller to a detached login process with a 3510-second timeout. GPU training
still uses Slurm allocations. Old evidence is under attempts/controller-20125.

The next array, 20127, reached training but failed: RecBole replaced Slurm's
`CUDA_VISIBLE_DEVICES` with its default `gpu_id=0`. Two jobs assigned different
cards then used physical GPU 0. Query training ran out of memory. Plain reached
two epochs; all three tasks were cancelled or failed. No result from this
attempt is eligible for comparison. Preserve all outputs and checkpoints under
their original run IDs. No checkpoint is resumed.

The maintained worker now passes the exact Slurm GPU mask through the existing
RecBole settings, records it in `device-binding.json`, and rejects a changed,
missing, empty, or invalid single-card allocation. Original scientific config
is retained. The model, objectives, data recipe, and graph inputs are unchanged.
In particular, sequential.py keeps hash
`81b60b25ddcf2e0961cf1aa0339159c33afe1b249e1a9d42240d596aa49d3ae0`.

The corrected native source manifest is
`1456eb383d36db1953ac12ccc7f0caa914b1b9f8d81830a9de626b82fed2f160`.
The controller separately binds the old scientific pilot snapshot and the new
device-corrected training source. Both old snapshots and the failed operation
are preserved under attempts/controller-a2-20127.

Independent review passed nine device-binding tests against actual RecBole
configuration and 33 scheduler/lineage tests. Acceptance evidence:
quick-gpu-review.json, SHA256
`922ec4f96f56c3cd09930110e29d874ccc14d86856991513eae104280dc7e1e8`.
The required runtime gate is distinct physical GPUs, exact before/after masks,
and actual epoch progress. Root directs this necessary correctness repair;
no blind retry or further model search is authorized.

## Active quick execution — 2026-11-30 21:04 UTC

Launcher evidence: quick-gpu-launch.json. Detached bounded controller PID
2875800 submits and supervises array 20130, then freezes all three checkpoints
and submits the three held-out evaluations. It uses the working login-host
accounting path. The controller handles scheduling; no GPU training runs on the
login host. It obeys a 3510-second timeout and the original absolute stop.

Current fit IDs:

- 20130_0: plain, run c6e5909d1360494f8c28bde565b941a9.
- 20130_1: query, run 2fb858cca1df4ba8ab3a0516943e6bb0.
- 20130_2: target, run e20e899329d4401ca9208748fd9244b1.

Runtime placement was verified through an owned read-only Slurm step. Plain and
query use different physical GPU UUIDs. Their `device-binding.json` records
preserve masks 0 and 1 respectively before and after RecBole configuration.
Do not count mere queue presence as successful training or final results.

Expected elapsed time with two available GPU slots: about 20–25 minutes from
21:04 UTC, plus queue variation. The target starts after a slot becomes free.
All three fits use seed 0, fixed weights, and at most 20 epochs; no full search,
seed repeats, or old checkpoints are used. Results will be written to
parallel-results.json only after all three test tasks finish. State and exact
child array IDs are in parallel-operation.json.

On resume, inspect actual controller/process, queue/accounting, operation state,
and native logs before any action. Do not duplicate this execution. Read final
results and ranking exports, then perform independent result review and write
the short report. Failures remain visible. The user explicitly permits ending
live agent monitoring after verified launch; scheduled control continues.

Launch gate passed at 21:06 UTC: plain completed two finite training epochs;
query was executing on its distinct physical GPU without OOM. Both allocation
masks were preserved. The target remained queued for resources. Expected final
completion with two slots is 21:25–21:30 UTC (22:25–22:30 Europe/Warsaw), subject
to queue and runtime variation. Active agent monitoring ends at this handoff.
The bounded controller continues automatically; final scientific review has
not occurred, and no final test result is claimed yet.

## Completion — 2026-12-01

The quick process ended at 2026-11-30T21:34:17Z (22:34 Europe/Warsaw). All three
fits completed 20 epochs. Best epochs: plain 18, query 20, target 18. Checkpoints
were frozen at 21:25:33Z before evaluation array 20136. All three tests finished.
No earlier failed or cancelled attempt is included in the comparison.

Test NDCG@10: plain 0.019514338552; query 0.024423725854 (+25.2%); target margin
0.021505194105 (+10.2%). Test Recall@10: 0.038249739545, 0.047278860942, and
0.042367415786. These are one-seed, fixed-weight, epoch-limited development
results. The query validation score was still rising at epoch 20. No shuffled
control or seed stability claim is supported.

Independent final review accepted preliminary development evidence, with no
blockers. It verified all source/checkpoint/config/freeze identities and
recomputed every metric from the 60,471 user ranking rows, including full cohort,
correct targets, and complete TRAIN plus validation history exclusions. Review:
artifacts/results-review.json, SHA256
`3803eea1eca72a1ad39e127b1a17da46c145faa6e94849d33100b0e499bd5100`.
Only successful run review metadata is updated to accepted; results, configs,
and checkpoints stay unchanged. These remain development runs, not official.

The short human report is report.md; full-precision values are in results.csv.
No additional experiments or resource allocations were started. The quick
scope is done. A later extension needs a separate user request.

## Overnight amendment - 2026-12-01

Authority: the researcher requested fresh full overnight training, 2-3 seeds,
LightGCN-style shuffle, Slurm submission, a new PR, and a separate Markdown
SASRec audit draft before any integration into the supervisor report.
`research/update_2.md` must remain byte-identical.

Predeclared comparison: 15 fresh runs, five arms (plain-real, query-real,
query-shuffled, target-real, target-shuffled), seeds 0/1/2. Lambda is 0 for plain
and 0.01 otherwise. No test-based method or lambda selection. Maximum 150 epochs,
patience 8, 10800 training seconds per fit. Up to four concurrent single-GPU
workers, four CPUs and 20 GiB each, excluded opus0/opus1 as in the verified quick
run. Total bound is 12 elapsed hours including queue/evaluation, no requeue or
automatic retry. Storage target remains 30 GiB. Normal early stopping is valid;
training timeout is a failed attempt. Queue delay can prevent completion.

Reuse the unchanged reviewed native source, five healthy pilots, prepared split,
real graph and whole-profile shuffled graph (permutation seed 11). No additional
GPU pilot is needed if independent review confirms unchanged native source.
CPU scheduler/audit diagnostics are W&B-disabled. All runs are development,
W&B disabled; retain pending scientific status until independent final review.
Previously inspected quick test outcomes mean this is not confirmatory evidence.

Artifacts: `/Ziob/333490/recsys-research/research/experiments/007-sasrec-profile/
artifacts/overnight-20261201/`. Prior quick artifacts are preserved. Native source
and preparation are immutable shared inputs; all new UUID run outputs are in
the new root. Controller/audit source and exact review are saved beside outputs.
All fifteen best checkpoint hashes must freeze before any new test call.

Independent protocol review found no scientific blocker for this bounded
development extension; exact implementation/deadline review is pending.
Output: generated separate `audit.md`, then bounded local synchronization to
`research/update_2_sasrec_audit.md`; never write the supervisor report.

Independent overnight launch review accepted the exact bounded development
protocol, with no blockers. Reviewer executed 56 controller/audit tests and 42
native objective/adapter/GPU/training tests. It independently reconstructed
profile shuffle and sampled graph rows, checked every native source hash, and
recomputed the previous 60,471 exported prediction rows against independent
split labels/history masks. New final results are not yet accepted.

Review artifact: `overnight-launch-review.json`, SHA256
`459f7dcd3623b82e93e46923040fa9ce21aa4ee27029d878759d498c56b62e49`.
Controller SHA256: `aff79a41c690addbb2414169504a65a08c9a39c8562a2b72f7d8bc745ecd7f09`.
Audit SHA256: `9296e352d8b3c196313361a3aa0ae6062355b0f241b2382f4fde3401d8da731f`.
Supervisor SHA256: `66d9d4339765f28b52c251c5423ef2acc68d788c25821c622c4f019c181c54c4`.
The controller/audit bytes match source commit `c656a7f`; native worker source
remains the separately preserved earlier snapshot. Git pre-commit Ruff format
and check passed. Hard stop: 2026-12-01 12:30 UTC, additionally capped to 12
elapsed hours from launch, with the supervisor reserving 30 seconds for cleanup.

PR: https://github.com/et1141/recsys-research/pull/6 (draft pending results).
A hidden local PowerShell transfer polls only the new remote audit and writes
`research/update_2_sasrec_audit.md` in the primary workspace until 13:00 UTC.
It records transfer state under primary experiment artifacts. This transfer
requires the workstation to remain awake and connected; remote computation
and its generated audit do not depend on the workstation. The supervisor report
SHA256 before launch is
`703fafc9cb38d3fb3b7f3b58cdfb759635d652c6bf78cb3730caa647d5258c75`.

Launch confirmed at 2026-12-01 00:24:43 UTC. Detached supervisor PID 3018732,
timeout PID 3018740, owned fit array 20146 (indices 0-14, concurrency cap 4).
Initial placement: tasks 0/1 on opus2; remaining tasks queue for resources.
The 12-hour elapsed guard gives an effective hard stop at 12:24:43 UTC; TERM is
issued at 12:24:13 UTC to reserve cleanup before that stop. Launch command,
source/review hashes, environment and process IDs are in `launch.json` and
`supervisor-status.json` under the new remote artifact root.

Do not launch duplicates or resume these development attempts. Inspect
`parallel-operation.json`, `supervisor-status.json`, `controller.log` and the
owned Slurm arrays before taking further action. Controller owns job signals.
It will wait for all healthy fits, freeze all 15 checkpoints, run all held-out
evaluations, validate them and generate `audit.md`. On failure it cancels only
its unfinished arrays, retains outputs and writes an incomplete audit.

Runtime gate passed at 00:27:39 UTC: plain completed four finite epochs and query
two finite epochs on distinct physical RTX 3080 GPUs. Both RecBole masks stayed
unchanged (0->0 and 1->1). The other 13 fits remained queued. Exact UUIDs,
process IDs, all 15 run/config IDs, and epoch observations are in `launch.json`.
No failed attempt or automatic retry has occurred in this extension.

Live agent monitoring ended after this verified gate; sole child-job signals
belong to the detached controller. This is a monitored launch handoff, not
completion or scientific acceptance of new results. Final independent review
must inspect all intended runs, frozen checkpoints, prediction exports and the
generated audit. The local transfer also makes one final attempt after wake if
sleep passes its 13:00 UTC polling deadline.

## Result collection diagnosis - 2026-12-01 07:25 UTC

No jobs remain. Slurm arrays 20146 (fit) and 20164 (evaluation) report all 15
tasks completed with exit 0. Every checkpoint, ranking export and evaluation
task record is now present. All fits stopped early after 16-81 epochs.

The controller failed at 03:04:03 UTC because the last evaluation task record
was not visible on its login-host filesystem view. The record now shows a
successful end at 03:03:50 UTC. This is consistent with shared-filesystem
visibility delay; no numerical or GPU failure is observed. Original failed
operation, supervisor state, logs and incomplete audit are retained unchanged.
The ordinary local transfer copied that incomplete audit as designed.

Bounded recovery uses CPU-only validation of retained outputs; no training or
evaluation is rerun, no checkpoint/config/metric is changed, and no new GPU
budget is allocated. Implementer owns the missing-record polling regression
and a separate one-shot finalizer. A fresh independent result reviewer checks
all fifteen fixed arms, manifest/freeze lineage, split labels/history masks,
metric recomputation, seed aggregation and recovery outputs before acceptance.

## Overnight completion - 2026-12-01

The reviewed one-shot CPU-only finalizer completed at 07:35 UTC. Its new
`recovered-operation.json` is finished/exit 0 with arrays 20146/20164 completed;
`recovered-results.json` and `recovered-audit.md` contain all fifteen fixed runs.
All 161 retained original-file hashes stayed unchanged. The original controller
and supervisor still correctly record their collection failure; do not rewrite
those historical records or reuse their attempt IDs. No training/evaluation
was rerun. Original run metadata also stays unchanged; final acceptance is
recorded separately in `independent-results-review.json`.

Recovery source commit: `48a6538`. Controller/audit/finalizer LF hashes are
`b3e1b2683860a0ffd6798bef1e8e3f1caf8e684187b27f393400e066d9bef254`,
`1562aadafa6c0c8db106b1c9634e0d2117a12e474c3da3571bea96d1d1d3917b`,
`ab5644bcd9e059e53c5cfbda199fa57204f731513aa35c0bd6ed2e093b56ea88`.
Recovery review SHA256: `4769b9bcdeb97044de362708d59d3e118048dd2536e2522c5cc6e05596417fb8`.
Independent final result review SHA256:
`65a578ed4a310ae3ee297073930e81fd43ed73fc6c8b54d398f0ffc38e48ba86`.
Both reviews accepted their scope with no blockers. Reviewer independently ran
65 recovery/controller tests and reconstructed all 180 metrics from 302,355
ranking rows against independent split labels, catalogue and history masks.
Maximum metric discrepancy: 4.971e-13. Checkpoint sidecars and selection maxima
were verified. All fits preceded the 02:58:39 UTC freeze and all TEST calls
followed it. All fits stopped through native patience (16-81 epochs; best 7-72),
not epoch/time caps. No global-convergence claim is made.

Accepted mean NDCG@10 +/- sample SD: plain 0.01981918 +/- 0.00090214; query real
0.02384805 +/- 0.00068042; query shuffled 0.02348419 +/- 0.00040518; target real
0.02176604 +/- 0.00100005; target shuffled 0.01868530 +/- 0.00125450. Query
real-minus-shuffle is +0.000363867 +/- 0.000376036; target is +0.003080748 +/-
0.002149324, each positive in all three seeds. Claims remain limited to fixed
weights, three training seeds and one shuffle realization, development class,
prior TEST exposure and retrospective coarse-time boundaries.

The incomplete local audit was preserved in primary ignored artifacts as
`audit-incomplete-before-recovery.md`. The separate human-readable draft
`research/update_2_sasrec_audit.md` now contains accepted summaries, per-seed
values, interpretation, limits and recovery evidence. It is also included in
PR #6. It is not approval to edit the supervisor report: `research/update_2.md`
remains byte-identical to the pre-launch SHA256 recorded above.
