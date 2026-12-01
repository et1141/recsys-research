# SASRec - audit draft for the supervisor report

Draft for researcher approval. Do not copy this section into `research/update_2.md` without approval.

## Proposed report section

TL;DR: Both tested SASRec regularizers improve mean TEST ranking over three training seeds. Query consistency gives the highest mean NDCG@10 (+20.3%), but its shuffled-profile control retains most of the gain (+18.5%). Target-margin consistency improves NDCG@10 by 9.8% with real profiles and loses 5.7% with shuffled profiles. This gives a stronger indication of useful neighbour assignment for the target-margin objective in this fixed configuration.

We compared plain SASRec with two regularizers on Amazon Musical Instruments: consistency of sequence representations (query consistency), and agreement on the preference margin for the same positive-versus-negative item pair (target-margin consistency). The graph uses only TRAIN review profiles. The shuffle control permutes whole profiles with seed 11 and rebuilds the graph. Every arm uses training seeds 0, 1 and 2, the same data/split/backbone, and fixed lambda 0.01 for the two penalties. No weight search was performed.

Means and sample standard deviations are across three training seeds. Percentage changes are ratios of means relative to plain SASRec, not percentage-point changes.

| Variant | TEST NDCG@10 mean +/- sample SD | Change from plain | TEST Recall@10 mean |
| --- | ---: | ---: | ---: |
| Plain SASRec | 0.01981918 +/- 0.00090214 | reference | 0.03937425 |
| Query consistency, real profiles | 0.02384805 +/- 0.00068042 | +20.3% | 0.04643548 |
| Query consistency, shuffled profiles | 0.02348419 +/- 0.00040518 | +18.5% | 0.04536059 |
| Target-margin consistency, real profiles | 0.02176604 +/- 0.00100005 | +9.8% | 0.04412032 |
| Target-margin consistency, shuffled profiles | 0.01868530 +/- 0.00125450 | -5.7% | 0.03793554 |

The additional NDCG@10 gain from real versus shuffled profiles is 1.55% for query consistency and 16.49% for target-margin consistency. Both real-profile treatments beat their same-seed plain baseline and shuffled control in all three seeds. For query consistency, much of the observed benefit can therefore arise from regularization that survives random profile assignment; the specific contribution of the text-neighbour graph is small in this test. For target-margin consistency, the real/shuffled comparison is more favourable to the intended neighbour assignment. Three seeds do not establish statistical significance or a general causal explanation. Only one fixed profile permutation was tested; training seeds do not estimate variability across graph shuffles.

All 15 fresh fits and 15 TEST evaluations completed. The maximum training budget was 150 epochs, with native RecBole patience 8; actual fits stopped after 16-81 epochs. None reached the epoch or time cap. Validation NDCG@10 selected each best checkpoint. All 15 checkpoint hashes were frozen before the new TEST stage. There are no omitted or retried seeds.

These are development comparisons with W&B disabled. The earlier quick TEST scores had already been inspected, so this extension is not a pristine confirmatory test. The protocol is retrospective and transductive: coarse timestamp ties use deterministic ordering, and full TRAIN profiles/neighbour contexts can postdate individual TRAIN targets. The two penalty values have different scales, so equal numerical lambda values do not imply equal intervention strength.

## Per-seed TEST NDCG@10

| Variant | Seed 0 | Seed 1 | Seed 2 |
| --- | ---: | ---: | ---: |
| Plain SASRec | 0.020080733462 | 0.020561639112 | 0.018815166911 |
| Query consistency, real profiles | 0.024423725854 | 0.024023278855 | 0.023097153368 |
| Query consistency, shuffled profiles | 0.023635504618 | 0.023791926788 | 0.023025125382 |
| Target-margin consistency, real profiles | 0.022751527141 | 0.020752046599 | 0.021794558385 |
| Target-margin consistency, shuffled profiles | 0.018114551037 | 0.020123691407 | 0.017817644812 |

## Paired real-minus-shuffle differences

| Objective | Mean NDCG@10 difference | Sample SD | Positive seeds |
| --- | ---: | ---: | ---: |
| query | +0.000363867096 | 0.000376036391 | 3/3 |
| target | +0.003080748290 | 0.002149324211 | 3/3 |

## Execution and audit evidence

Fit array 20146 and evaluation array 20164 each completed all 15 tasks with exit 0. The last TEST task ended at 2026-12-01 03:03:50 UTC. The controller subsequently failed to read that task record during collection; the record was visible on later inspection. This is consistent with shared-filesystem visibility delay. The original failed operation and incomplete audit remain unchanged.

A separately reviewed CPU-only finalizer verified retained lineage, accounting, frozen checkpoints, task records, split labels and history exclusions, and recomputed all 12 ranking metrics from 302,355 user ranking rows. No training or evaluation was rerun and no original configuration, checkpoint, metric, prediction or run record was changed. The controller now polls when accounting is complete but shared files are not yet visible; delayed-record regression tests cover this case.

Final independent artifact review accepted all 15 runs and recovered outputs as development evidence, with no blocking findings. Review SHA256: `65a578ed4a310ae3ee297073930e81fd43ed73fc6c8b54d398f0ffc38e48ba86`. It verified 161 unchanged retained artifacts and all 180 run-level metrics; maximum recomputation discrepancy was 4.971e-13.

Local detailed evidence: `research/experiments/007-sasrec-profile/artifacts/overnight-20261201/recovered-audit.md`, `recovered-results.json`, `recovered-operation.json`, `recovery-review.json`, and `independent-results-review.json`. The detailed machine audit retains its status at generation; the later independent result review records final scientific acceptance.

Durable cluster artifacts: `/Ziob/333490/recsys-research/research/experiments/007-sasrec-profile/artifacts/overnight-20261201/`.

Code and review: https://github.com/et1141/recsys-research/pull/6 . The supervisor report `research/update_2.md` remains unchanged.
