# Results

MF with the neighbourhood penalty improved test ranking in all three seeds.
Mean test NDCG@10 increased by 7.16%.

| Test metric, mean of seeds 0, 1 and 2 | MF | MF + lambda 0.01 | Change |
|---|---:|---:|---:|
| NDCG@10 | 0.024079 | 0.025804 | +7.16% |
| Recall@10 | 0.045106 | 0.048293 | +7.06% |
| HitRate@10 | 0.048144 | 0.051407 | +6.78% |
| MRR@10 | 0.018270 | 0.019420 | +6.30% |

The NDCG@10 gains for the separate seeds were 8.78%, 8.22% and 4.63%.
Validation selected L2 = 0.00001 and lambda = 0.01 before test evaluation.

For seed 0, the real graph gave test NDCG@10 of 0.025391.
The shuffled graph gave 0.024433. The real graph was 3.92% better.
The shuffled graph also improved over MF.
Thus, general smoothing may explain part of the gain.
One shuffled run cannot establish the effect of the features across seeds.

## Additional validation trial

The user requested lambda 0.03 after the first validation results.
This trial did not change the primary selection.

| Seed 0 model | Validation NDCG@10 |
|---|---:|
| MF | 0.029139 |
| MF + lambda 0.01 | 0.031442 |
| MF + lambda 0.03 | 0.032419 |
| MF + lambda 0.1 | 0.029216 |

Lambda 0.03 was 3.11% better than 0.01 on validation.
It was 11.26% better than MF on validation.
It has one seed and no test result.
Do not add this gain to the 7.16% test gain.

## Limits

These are development results from one dataset.
The runs used per-user temporal splits and a fixed item catalogue.
Test includes 39 interactions with items absent from TRAIN.
L2 was selected for MF before the lambda search.

All 18 features entered the similarity rule.
Most of the total similarity came from the ten ordinal features.
Most categorical features had little evidence other than `unknown`.
The result does not show that each feature helps.

The runs used archived code. This PR moves the method into the package.
The PR does not rerun training or claim official result eligibility.
Independent review verified checkpoint links, user populations and ranking metrics.

[Result values](results.json) contain all measured metrics.
[Provenance](provenance.json) identifies the data, code and artifact archive.
