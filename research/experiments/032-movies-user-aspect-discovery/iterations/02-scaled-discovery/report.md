# EXP-032 iteration 02 · Report

**TL;DR.**

- The target of 42 axes was **not reached**. The pipeline found 38 candidates. **15 new axes passed the gates** (selection rules fixed before the pilot). With the 15 earlier axes this makes 30.
- **The 15 new axes are not 15 proven viewer tastes.** An independent LLM reviewer read sample answers and rated 1 axis solid (`director_loyalty`), 6 useful only as film descriptions, 6 in need of a new question and 2 not usable.
- The reason: **the model often gives a preference that the review does not support.** [EXP-034](../../../034-jev-question-grouping/report.md) found this before. Here it also appears in the earlier axes.
- The model's certainty separates good answers from bad ones. Above 0.80, 72–83% of the sampled preferences are supported by the text; at 0.50–0.65 only 20–26%.
- With a certainty cut of 0.8, 6 of the 15 axes still pass: director, star, music, past era, nostalgia and black-and-white. The best supported are **director, music and star**.
- Recommended: do not extract the 15 axes for all reviews. First reduce the unsupported preferences.

**Words used here.** An *axis* is normally two questions: `work` (what the film is like) and `preference` (what the viewer wants). Three of the 15 earlier axes (genre and two questions about the review author) are single questions. *Certainty* is the model probability that the answer is not `unknown`. *Earlier axes* are the 11 of EXP-025, which are in production, and the 4 that [033](../../../033-movies-feature-screening/report.md) kept.

## From reviews to axes

| Step | Result |
|---|---|
| Discovery sample | 1,762 new reviews (iteration 01: 480), 32 subagents |
| Clustering, iterations 01 and 02 together | 1,484 mentions, 175 clusters with 3 or more mentions (iteration 01: 26) |
| Labels, synthesis, independent review | 38 candidate axes; every one lists its review mentions |
| Pilot | Clef-Flash, 7,002 reviews, 76 questions in 8 requests, 11 GPU-hours on opus3 |
| Gates fixed before the pilot | **15 pass, 23 fail** |

Why 23 failed: 15 repeat an accepted or better axis (`|r|` of 0.70 or more), 5 follow the star rating too closely, 2 show no signal, and 1 (workout difficulty) is almost absent from the sample.

## The 15 axes that passed

Coverage is how often the model gives an answer, **not** how often the text supports one. In the 200 reviews with blind labels, for example, annotators saw a star preference in 8.5% of the reviews, but the model answers in 57% of the pilot reviews. Film signal is the film ICC of `work`: do reviews of the same film agree? Viewer signal is the ICC of `preference` after removing the film effect, with its lower 95% bound: does one viewer get the same answer across films? Both signals are computed from model answers, so unsupported answers also enter them. Reading is the number of `preference` answers supported by the text in two samples: 12 read by the independent LLM reviewer, 10 read blind by other subagents.

| Axis | Coverage work / pref. | Film signal | Viewer signal (lower bound) | Reading | Passes at 0.8 | Reviewer verdict |
|---|---|---:|---|---|---|---|
| `star_driven` | 60% / 57% | 0.40 | 0.16 (0.12) | 1/12, 1/10 | **yes** | new question |
| `director_loyalty` | 42% / 46% | 0.32 | 0.12 (0.09) | 7/12, 5/10 | **yes** | **solid** |
| `nostalgia_attachment` | 8% / 23% | 0.30 | 0.06 (0.01) | 3/12, 0/10 | **yes** | film only |
| `music_prominence` | 11% / 11% | 0.63 | 0.10 (−0.03) | 8/12, 9/10 | **yes** | film only |
| `period_immersion` | 47% / 15% | 0.89 | 0.11 (−0.01) | 2/12, 5/10 | **yes** | film only |
| `black_and_white` | 17% / 3% | 0.72 | 0.15 (−0.11) | 6/12, 9/10 | **yes** | do not use as asked |
| `art_house_form` | 82% / 62% | 0.65 | 0.14 (0.11) | 4/12, 2/10 | no | new question |
| `mythic_hero` | 55% / 41% | 0.71 | 0.14 (0.10) | 3/12, 3/10 | no | film only |
| `informational_value` | 95% / 71% | 0.64 | 0.09 (0.07) | 0/12, 1/10 | no | new question |
| `genre_purity` | 71% / 40% | 0.34 | 0.06 (0.02) | 3/12, 3/10 | no | new question |
| `role_reinvention` | 23% / 14% | 0.46 | 0.10 (0.00) | 4/12, 2/10 | no | new question |
| `slapstick` | 14% / 8% | 0.50 | 0.17 (0.00) | 5/12, 1/10 | no | film only |
| `faith_affirmation` | 6% / 3% | 0.54 | 0.26 (−0.20) | 4/12, 7/10 | no | film only |
| `foreign_authenticity` | 17% / 2% | 0.75 | 0.48 (−0.15) | 5/12, 3/10 | no | new question |
| `direct_footage` | 26% / 7% | 0.26 | 0.22 (0.03) | 0/12, 4/10 | no | do not use |

The six axes were read again with answers above 0.8 only, 12 per axis: 56 of 72 were supported (78%) and none had the wrong direction. Director 12, music 12, black-and-white 11, star 10, nostalgia 6, past era 5. At this cut the answers are few: a preference is present in 21% of the reviews for director, 11% for star, 7% for music, 6% for past era, 5% for nostalgia and 1% for black-and-white. Only star, director and nostalgia keep a lower bound above zero for the viewer signal. The other three show no reliable viewer signal.

The other nine axes fail at 0.8 for different reasons. Several (faith, foreign, slapstick, role, footage) fail because too few answers remain, which does not prove that they are wrong. At a cut of 0.65, 10 axes pass.

The viewer signals of `foreign_authenticity`, `black_and_white` and `faith_affirmation` rest on only 7, 13 and 19 viewers.

The reviewer rated the answers at the 0.5 cut, before the 0.8 check. It advises against `direct_footage` (the preference answers are mostly about DVD extras) and against the present `black_and_white` question (a "colour" answer is often praise of the disc picture).

## Low certainty means weak evidence

![Support by certainty](figures/support_by_certainty.png)

Five fresh subagents read 270 answers, 10 per axis, without knowing which axes were new. For 12 earlier axes (8 of EXP-025 and 4 of 033) 54% of the answers were supported, for the new axes 37%. The difference is −18 points with a 95% interval from −36 to +2, so it is not certain that the new axes are worse.

The earlier axes differ much: intensity 10 of 10 and pace 9 of 10, but grounded realism 2 of 10 and vintage style 2 of 10. Ten answers per axis are too few to rank single axes.

The 200 blind-labelled reviews show the same. For 9 of the 15 axes the model answers, on at least one side, in more than 20% of the reviews in which the annotator saw no evidence. The worst case is `informational_value` (93% for `work`), where the model reads "nothing said" as "little information".

EXP-034 measured this problem earlier: about 59% of the preferences at the 0.5 cut had no support, and 43% at 0.7. It recommended certainty as a weight and not a hard 0.5 cut. The 0.5 cut is used here only for screening. The present profiles already count an `unknown` probability as zero, so uncertain answers have less weight there.

## Recommendation

1. **Do not extract the 15 axes for 1 million reviews.** Most low-certainty preferences have no support in the text.
2. **Check 50–100 of the sampled answers by hand.** All judgements in this iteration come from one LLM family. This is the cheapest check of the main finding.
3. **Test stronger use of certainty on existing answers.** Compare the present soft weighting with profiles that ignore answers below 0.8, on the axes in production and with the recommendation metric. No GPU extraction is needed.
4. **Then try to reduce unsupported preferences on a few hundred labelled reviews**, for example with a second pass that must return a quote. Add "supported by the text" as a gate.
5. **Next candidates for extraction: director, music and star**, with the certainty rule from step 3. Nostalgia and past era had 6 and 7 unsupported answers of 12 even above 0.8. Black-and-white needs a new question first.
6. **Repair questions for other axes only after step 4.** The reviewer sees distinct ideas that may be repairable: "so bad it is good", ambiguity, plot twists, romance style, political viewpoint. For humor subtlety and source fidelity a new question was already tried here, and both stayed redundant. A total of 42 independent axes looks unlikely with the present redundancy limit.

## Limitations

- The 0.8 check and the reading samples were added after the pilot results were known. The official selection stays at 0.5. A higher cut leaves fewer answers, so some axes fail only for lack of data.
- The gates have no correction for testing 38 axes. They do not show a gain in recommendation.
- The 4 axes kept by 033 did not pass the gates of this iteration; they were accepted under the rules of 033.
- Redundancy needs 100 reviews with both answers. Rare pairs pass without a real test. EXP-025 answers are missing for 29.5% of the dense reviews.
- Extraction, labels, audit and reading use the same LLM family. No human read the samples.
- Some axes that passed are still close to accepted ones: past era with vintage style (`|r|` = 0.63) and art-house form with originality (0.65).

## Verification and reproduction

- An independent reviewer computed all metrics with separate code. They agree within 1e-5, except the bootstrap bound (up to 0.04; no decision changes). Verdicts per axis: [reading_counts.csv](artifacts/review/reading_counts.csv). A second fresh reviewer checked this report; its corrections are included.
- All 1,168 answer files match their cluster checksums. The tests of this iteration pass.
- Protocol, decisions and run IDs: [agent.md](agent.md). Metrics: [axes](artifacts/pilot/axes.csv), [selected](artifacts/pilot/selected.csv), [cut at 0.8](artifacts/pilot-known-0.8/axes.csv), [reading](artifacts/reading/verdicts.csv), [second reading](artifacts/reading-known-0.8/verdicts.csv). Candidates with evidence: [synthesis.json](artifacts/synthesis.json).
- Run from the repository root with Python 3.12 and `PYTHONPATH=<site-packages>:src`: `analyze_pilot.py`, then `analyze_pilot.py --known 0.8 --out-name pilot-known-0.8`, `reading_check.py score`, `update_registry.py`. Files with review text are not in Git; they are in `data/local/exp032-i2`.
