---
status: done
---
# Mixed review features for MF

Test whether a neighbourhood penalty improves BPR-MF ranking.
Use all 18 extracted features from Amazon Musical Instruments reviews.
Build user profiles from TRAIN reviews only.

Compare MF with MF plus a penalty between neighbour pairs.
Use the same split, candidate items and model settings.
Select settings on validation NDCG@10. Then evaluate the fixed models on test.
Repeat the selected models with three seeds.
Use one shuffled-profile control with seed 0.

The comparison and the user-requested validation trial at lambda 0.03 are complete.
See [the report](report.md) for results and limits.
See [the run guide](README.md) for the method and commands.
