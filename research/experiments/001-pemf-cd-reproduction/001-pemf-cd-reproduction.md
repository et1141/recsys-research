---
status: analyzing
---

# MF with a personality-based user similarity matrix

Current stage: the requested single-seed BPR-MF baseline is complete and
independently reviewed. See [results](report.md) and the paired 002 comparison.
Further seeds and shuffled controls are follow-up work; the personality pipeline
below is historical and remains rejected.

## TL;DR

**Goal: a good top-N recommender.** We take one idea from the PEMF-CD paper: add a user–user similarity matrix to plain matrix factorization (MF), as a penalty that pulls each user's latent vector towards the vectors of similar users. The similarity comes from personality predicted from review text.

**The paper is only the source of this idea.** Its code and protocol are weak (see the [paper audit](../../papers/pemf-cd.md)). Do not copy its data processing, training, evaluation, hyperparameters or reported numbers, and do not use them as targets. Make every choice so that the recommender works well and the evaluation is correct. Record important choices in this ticket or in `agent.md`.

## Pipeline

TripAdvisor (source) provides review texts with Big Five personality scores. Amazon Musical Instruments (2018 official 5-core; target) provides the recommendation task. A text model trained on TripAdvisor predicts personality for Amazon users. The predicted personality gives the user similarity matrix. Results are measured on Amazon.

## Main task

1. **Data.** Prepare both datasets ([sources](../../../docs/datasets.md)). Use the official Musical Instruments 5-core for the shared 001/002 benchmark; see the [protocol](../../eval_protocol.md).
2. **TripAdvisor EDA.** Audit Big Five score quality, user-profile similarity, and clustering before transfer ([report](tripadvisor-eda.md)).
3. **MF baseline on Amazon.** Train and evaluate MF without the similarity term. This step does not need personality scores and can start first.
4. **Personality transfer.** Train the personality model on TripAdvisor. Run the [model and cluster analysis](../005-pemf-cd-model-and-cluster-analysis/005-pemf-cd-model-and-cluster-analysis.md) on these models. Predict personality for Amazon users from training-split reviews only.
5. **MF + similarity on Amazon.** Train MF with the similarity matrix from the predicted personality. Repeat with a shuffled matrix (personality vectors permuted among users) as the control. Keep all other settings the same.
6. **Comparison.** Compare MF, MF + similarity and the shuffled control on the same test data, with the [evaluation protocol](../../eval_protocol.md). The personality claim needs MF + similarity to beat the shuffled control.

Steps 3–4 (personality model trained on TripAdvisor) are rejected: the TripAdvisor Big Five labels are text-derived, nearly identical across users and not linked to rating behaviour ([EDA](tripadvisor-eda.md)).

Stack: RecBole ([ADR 0002](../../../docs/decisions/0002-training-stack.md)). Top-N ranking only; no rating prediction. Current scope and decisions: [agent.md](agent.md).

## Optional control

MF + similarity on TripAdvisor with the archive’s text-derived Big Five scores (in-domain, no transfer model). These scores are **not** questionnaire ground truth (see [EDA](tripadvisor-eda.md)). This tests whether personality neighbours help when there is no cross-domain prediction error. Run it only if agreed.

## Follow-up experiments

- [Text similarity](../002-pemf-cd-text-similarity/002-pemf-cd-text-similarity.md)
- [One BERT](../003-pemf-cd-one-bert/003-pemf-cd-one-bert.md)
- [Clustering](../004-pemf-cd-clustering/004-pemf-cd-clustering.md)
- [Model and cluster analysis](../005-pemf-cd-model-and-cluster-analysis/005-pemf-cd-model-and-cluster-analysis.md)

## Done when

- [ ] MF, MF + similarity and the shuffled control use the same evaluation setup.
- [ ] Saved settings and commands allow the runs to be repeated.
- [ ] One short final report answers whether the similarity matrix improves top-N recommendation. It notes in one sentence that the paper evaluates only rating prediction.

## References

- [Paper audit](../../papers/pemf-cd.md) (background only)
- [Paper](../../../references/pemf-cd/pemf-cd.pdf)
- [Reference code](../../../references/pemf-cd/Recommender-Systems/Personality%20Enabled%20MF/) (evidence only; do not port)
