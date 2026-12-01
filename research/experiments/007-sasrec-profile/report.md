# SASRec profile regularization: first comparison

TL;DR: Both tested penalties improved the held-out ranking in this single-seed
screen. Query consistency gave the largest gain: +25.2% NDCG@10. Shared-pair
margin consistency gave +10.2%. These are preliminary development results.

## Results

All three fits and all three test evaluations finished successfully. The process
ended on 2026-11-30 at 22:34 Europe/Warsaw, about 30 minutes after the final launch.
Each fit used seed 0 and completed 20 epochs. Validation NDCG@10 selected the
checkpoint. All three checkpoint hashes were frozen before the test stage.

| Variant | Test NDCG@10 | Change from baseline | Test Recall@10 | Test MRR@10 | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain SASRec | 0.019514 | reference | 0.038250 | 0.013886 | 18 |
| Query consistency | **0.024424** | **+25.2%** | **0.047279** | **0.017502** | 20 |
| Shared-pair margin consistency | 0.021505 | +10.2% | 0.042367 | 0.015265 | 18 |

Relative changes are ratios of metric values, not percentage-point changes.
Query consistency increased Recall@10 by 23.6%; margin consistency increased it
by 10.8%. Full precision and metrics at 5, 10, and 20 are in [results.csv](results.csv).

Native fit times, including validation and final validation export, were 406,
670, and 787 seconds respectively. The target-margin fit waited for a GPU slot.
These are equal-epoch comparisons; their compute costs differ.

## What was tested

The backbone is native RecBole SASRec with BPR loss. All three variants have the
same architecture and parameter count. No extra user embedding is used in this
comparison. Settings: hidden size 64, two blocks, two heads, history length 50,
dropout 0.2, Adam learning rate 0.001, training batch size 256, maximum 20 epochs,
and stopping-step setting 4. Both penalties use fixed lambda 0.01. No search was
run to select that weight.

The fixed user graph uses positive-cosine top-20 neighbours from TRAIN review
text. Frozen MiniLM embeddings are averaged and normalized per user. Each
training anchor samples one neighbour using normalized graph weights.

- Query consistency penalizes the mean squared difference between the anchor's
  sequence output and the neighbour's output for its latest TRAIN history.
- Margin consistency penalizes the squared difference between two BPR margins.
  Both histories score the same anchor positive item and sampled negative item.
  This tests one interpretation of the supervisor's idea about comparing targets.

Gradients reach both histories. Margin gradients also reach the two shared item
embeddings. The penalties do not label a neighbour's observed purchases as new
positive interactions for the anchor.

## Data and evaluation

Amazon Musical Instruments 2018: 20,157 users, 8,863 items, 124,904 TRAIN
interactions, and one validation and one test target per user. Text construction
used only exact TRAIN pairs: 124,863 nonempty reviews. Both the real graph and
the retained shuffled diagnostic graph have 403,100 positive edges. Only the
real graph was used in this three-arm screen.

Evaluation ranks the full catalog. Validation excludes all TRAIN items; test
excludes TRAIN plus the user's validation item. No sampled candidate set is used.
The test population includes all 20,157 users. The graph and neighbour histories
remain fixed at TRAIN when test prediction appends the user's validation item.

The protocol is retrospective and per-user transductive. Full TRAIN profiles can
contain information later than an earlier training prefix. Timestamp ties are
ordered by item token: 9,136 validation boundaries and 7,692 test boundaries have
equal timestamps. There are 42 validation targets and 99 test targets without
TRAIN item support. These cases are retained. The results do not establish
strict event-time performance.

## Interpretation and limits

Query consistency is the strongest of the three tested settings. It also chose
its last permitted epoch, and its validation score rose over the last five
epochs. The run has not established convergence. The other two fits also reached
the epoch cap.

This screen uses one seed, one fixed penalty weight, and a short training budget.
The two penalty scales differ, so their common lambda does not imply equal
regularization strength. No shuffled-graph fit was run. The gains therefore do
not establish repeatability or show that text-based neighbour identity is the
cause of the improvement. The static-user variants, weight search, repeated
seeds, and shuffled controls remain deferred at the user's request. No new runs
are launched by this report.

## Evidence and reproduction

Results are development evidence with W&B disabled. They are not official runs
under the repository tracking policy. Exact source, resolved configuration,
environment, data hashes, checkpoints, and ranking exports are retained under
the [artifact directory](/Ziob/333490/recsys-research/research/experiments/007-sasrec-profile/artifacts).

- [Final machine results](/Ziob/333490/recsys-research/research/experiments/007-sasrec-profile/artifacts/parallel-results.json).
- [Checkpoint freeze](/Ziob/333490/recsys-research/research/experiments/007-sasrec-profile/artifacts/parallel-frozen-selection.json).
- [Completed operation and exact commands](/Ziob/333490/recsys-research/research/experiments/007-sasrec-profile/artifacts/parallel-operation.json).
- [Reviewed GPU-binding repair](/Ziob/333490/recsys-research/research/experiments/007-sasrec-profile/artifacts/quick-gpu-review.json).
- [Execution record and retained failed attempts](agent.md).

Training array 20130 and evaluation array 20136 finished. Earlier attempts 20125,
20126, and 20127 failed or were cancelled during infrastructure repair. They are
excluded from this table, with their logs and partial checkpoints preserved.
The successful fits start from fresh initializations.

The immutable native source manifest is
`1456eb383d36db1953ac12ccc7f0caa914b1b9f8d81830a9de626b82fed2f160`;
the controller source hash is
`490ac0016b3bef40a3ef74ec7b89afae8071b8704c7be920c1ca930641261294`.
Use the per-run config and recorded command for reproduction. The original
controller has a fixed historical stop date and rejects a duplicate operation;
it must not be rerun in place.

Independent final review accepted the results as preliminary development
evidence with no blocking findings. It recomputed all 12 ranking metrics from
60,471 exported user rows, checked identical cohorts and history exclusions,
and verified source, checkpoint, and freeze identities. See
[results-review.json](/Ziob/333490/recsys-research/research/experiments/007-sasrec-profile/artifacts/results-review.json),
SHA256 `3803eea1eca72a1ad39e127b1a17da46c145faa6e94849d33100b0e499bd5100`.
