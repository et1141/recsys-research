# 001 + 002 — First paired comparison

**TL;DR:** MF with text similarity scored **0.027017 test NDCG@10**, compared
with **0.023274** for MF: **+0.003744 absolute, +16.09% relative**. Both runs
passed independent result review. This is one paired seed, without a shuffled
control; it does not establish that meaningful text neighbours caused the gain.

## Results

Shared Musical Instruments 2018 cohort: 20,328 users, 9,145 items; fixed
131,588 / 22,685 / 23,075 train / validation / test interactions. Full ranking,
binary relevance, mean over all held-out users. Validation selects the checkpoint.

| Model | Validation NDCG@10 | Test NDCG@10 | Test Recall@10 | Best / last epoch | Train + evaluation |
|---|---:|---:|---:|---:|---:|
| BPR-MF | 0.029128 | 0.023274 | 0.044113 | 27 / 37 | 92.8 s |
| BPR-MF + text similarity | 0.033245 | 0.027017 | 0.049589 | 119 / 129 | 334.0 s |

BPR-MF ranks observed interactions above uniformly sampled unobserved items
using learned user/item vectors. The text variant adds a penalty pulling each
user vector toward the weighted mean of 20 neighbours from frozen training-review
profiles. Both use 64 factors, Adam 0.001, sampled L2 0.0001 and seed 0; the
text variant adds similarity coefficient 0.01. No hyperparameter search was run.

## Embedding time, storage and cost

On Modal L40S, all-MiniLM-L6-v2 encoded 131,539 training reviews, including
model loading, in **115.76 seconds**. Graph construction took **2.57 seconds**;
all text-feature preparation took 119.55 seconds. Full 002 worker time, including
encoding and training, was **463.66 seconds** (7 min 44 s).

Uncompressed profile arrays use 29.78 MiB and sparse neighbour arrays 4.65 MiB;
a dense matrix was not needed. Three users without usable text remain in
evaluation without a similarity penalty. Peak VRAM was not measured; graph
diagnostics are linked below.

Pilot plus both workers cost **about $0.40** at the configured resource rate;
conservatively using completed L40S app durations gives about $0.45, plus
image-build CPU costs. This is an estimate, not a billing export. All apps were
confirmed stopped, and estimated spending remained far below the $5 stage allowance.

## Verification and limits

Independent review checked provenance and checkpoint selection, reproduced all
users' scores and metrics with zero mismatches, and verified training-only profile
counts/alignment and graph structure. Exact graph membership was sampled on 68 rows.

Both W&B summaries are `review_status=accepted`, with development classification
retained. Data/protocol remain draft, and remote Git's dirty flag reflects wrapper
symlinks. Encoder outputs were not independently regenerated; pretraining overlap
is unknown. There is no multi-seed or shuffled-control evidence yet.

## Artifacts and reproduction

- MF `48dbcdd8`, source `8b139992389370c365f9ce37966ebe27a609b08d`:
  [W&B](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/48dbcdd8),
  [artifacts](../001-pemf-cd-reproduction/artifacts/48dbcdd8/).
- Text `a209efd3`, source `cafc80a67fc55b1c90cedc15735b1c56ad5afeaa`:
  [W&B](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/a209efd3),
  [artifacts](artifacts/a209efd3/a209efd3/),
  [timing/graph diagnostics](artifacts/a209efd3/a209efd3/diagnostics.json).

The commits differ only in documentation/status; code and locks are identical.
Durable checkpoints, predictions and provenance are on Volume `recsysup-ranking`,
`/artifacts/<experiment>/<run-id>/`.

Use the reviewed source bundle and [Modal setup](../../../docs/modal.md), then:

```powershell
& .venv/Scripts/python.exe -m modal run scripts/modal_train.py --mode train --variant mf --max-seconds 2700 --wandb online
& .venv/Scripts/python.exe -m modal run scripts/modal_train.py --mode train --variant mf-text --max-seconds 2700 --wandb online
```

The [fixed protocol](../../eval_protocol_single_run.md) and
[agent state](agent.md) contain manifest hashes, budgets and review evidence.
## Proposed next step

Proposed, not launched: three MF L2 trials (0.001, 0.01, 0.1), two text-penalty
trials (0.003, 0.03), then a matched shuffled control and second paired seed for
the validation-selected configurations. Reuse profiles and hide trial test
metrics during selection. Larger encoders and repurposed 005 can follow.

External context: [jame-RC/recsys-amazon-2023](https://github.com/jame-RC/recsys-amazon-2023#readme)
reports Musical Instruments BPR NDCG@10 0.0211 and advanced BPR 0.0302. It uses
Amazon 2023, and its [metric implementation](https://github.com/jame-RC/recsys-amazon-2023/blob/main/src/evaluation/metrics.py)
evaluates a single target per case. These numbers provide only order-of-magnitude
context; they are not directly comparable to this 2018 fixed-cohort holdout.
