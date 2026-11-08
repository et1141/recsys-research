---
status: clarifying
---

# PEMF-CD baseline and experiments

## TL;DR

Run a matrix factorization (MF) baseline on Amazon first. Then train BERT on TripAdvisor, predict Amazon user personality, and compare PEMF-CD with its original and shuffled user similarity matrices. Track further experiments separately and write one final report.

## Pipeline

PEMF-CD is cross-domain. TripAdvisor (source) provides review texts with ground-truth personality scores. Amazon Magazine Subscriptions (target) provides the recommendation task. Recommendation results are measured on Amazon.

## Main task

1. **Data and reference code.** Check the available data for both domains and fix errors in the reference code that affect training or evaluation. Document each fix with its source location.
2. **MF baseline on Amazon.** Run MF on the Amazon target split. Prefer the PEMF model with the neighbour penalty disabled (`lambda_S=0`). RecBole is an option only if it supports the same rating prediction task; its default BPR model trains for ranking. This step does not need BERT or personality scores and can start first.
3. **Personality transfer.** Train the BERT personality model on TripAdvisor reviews and ground-truth scores. Run the [model and cluster analysis](../005-pemf-cd-model-and-cluster-analysis/005-pemf-cd-model-and-cluster-analysis.md) on these models. Predict personality scores for Amazon users. Use only training-split Amazon reviews to build user profiles.
4. **PEMF on Amazon.** Run PEMF with the user similarity matrix from the predicted personality scores, then repeat with shuffled user assignments. Keep each matrix fixed during training and keep the other settings unchanged.
5. **Comparison.** Compare RMSE and MAE of MF, PEMF and shuffled PEMF on the same Amazon test ratings. Use the same data split and seeds across runs. Keep test ratings and their review texts out of training and personality prediction.

Save the settings, data split, environment versions and run command. Record any differences from the paper. Treat a single run as a preliminary result.

## Optional control

PEMF on TripAdvisor with ground-truth personality scores (in-domain, no BERT). This tests whether personality neighbours help when personality has no prediction error. It is not a reproduction of the cross-domain result. Run it only if agreed.

## Follow-up experiments

- [Text similarity](../002-pemf-cd-text-similarity/002-pemf-cd-text-similarity.md)
- [One BERT](../003-pemf-cd-one-bert/003-pemf-cd-one-bert.md)
- [Clustering](../004-pemf-cd-clustering/004-pemf-cd-clustering.md)
- [Model and cluster analysis](../005-pemf-cd-model-and-cluster-analysis/005-pemf-cd-model-and-cluster-analysis.md)

## Done when

- [ ] MF, PEMF and shuffled-matrix results use the same Amazon evaluation setup.
- [ ] Saved settings and commands allow the runs to be repeated.
- [ ] One final report describes the results

## References

- [Paper audit and implementation specification](../../papers/pemf-cd.md)
- [Paper](../../../references/pemf-cd/pemf-cd.pdf)
- [Reference code](../../../references/pemf-cd/Recommender-Systems/Personality%20Enabled%20MF/)
- [BERT notebook](../../../references/pemf-cd/Recommender-Systems/Model_bert.ipynb)
