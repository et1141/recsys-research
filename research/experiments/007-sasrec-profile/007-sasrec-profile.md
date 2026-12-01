---
status: done
---

# 007 — SASRec profile regularization

TL;DR: Extend the completed quick screen with full-budget training, three seeds,
and shuffled-profile controls for both sequence regularizers.

First-comparison result: the first comparison is complete. Query consistency improved test
NDCG@10 by 25.2%; shared-pair margin consistency improved it by 10.2%.
Independent review accepted the results as preliminary development evidence.
See [report.md](report.md). The researcher authorized the overnight extension
on 2026-12-01; its results are separate from the quick screen.

## Question

Does similarity between TRAIN review profiles improve SASRec ranking? Does
agreement on a shared target comparison preserve more useful sequence information
than direct agreement between sequence vectors?

## First comparison

Run plain SASRec, query consistency, and shared-item-pair BPR-margin consistency.
Use seed 0, fixed lambda 0.01 for both penalties, maximum 20 epochs, and patience 4.
Select each checkpoint with validation, then freeze all three before test.
These are preliminary results. They do not establish convergence or variation
across seeds. No full hyperparameter search or seed repetition is launched.

## Deferred comparisons

- Native RecBole SASRec with BPR loss.
- The same backbone with an unregularized user residual: a capacity control.
- Pairwise smoothing of user residuals on a fixed text-profile graph.
- Pairwise consistency of sequence queries, without user residuals.
- Consistency of BPR margins on the same positive and negative items, without
  user residuals. Neighbours are not treated as observed positive interactions.

Use Amazon Musical Instruments 2018. Build new frozen MiniLM user profiles from
exact chronological TRAIN pairs. Use the existing per-user final-two holdout
protocol and full-catalog ranking. Select checkpoints and penalty weights with
validation NDCG@10. Compare seeds 0, 1, and 2. Add shuffled-profile controls.
Report NDCG, Recall, Hit Rate, and MRR at 5, 10, and 20.

## First comparison is done when

The data and objective checks pass. All three first-comparison runs finish within
the time cap. All three checkpoints are frozen before test evaluation.
Independent review checks the results and their provenance. Report them as a
preliminary single-seed comparison. Negative and partial results remain visible.

## Scope

This is a retrospective, per-user transductive development experiment. Full
TRAIN profiles and neighbour contexts can postdate earlier TRAIN examples.
It does not test strict event-time deployment. The existing 18-feature graph uses
a different split, so this experiment uses the authorized text alternative.

## Sources

- [SASRec reference implementation](https://github.com/kang205/SASRec/blob/master/model.py).
- [Native RecBole SASRec](https://recbole.io/docs/_modules/recbole/model/sequential_recommender/sasrec.html).
- [Method and execution record](agent.md).

## Overnight extension

Run 15 fresh fits: plain SASRec, query consistency with real/shuffled profiles,
and target-margin consistency with real/shuffled profiles, each at seeds 0, 1,
and 2. Keep lambda 0.01 for the two penalties. Train at most 150 epochs with
patience 8; validation NDCG@10 selects each checkpoint. Freeze all 15 checkpoints
before the first new test evaluation. Shuffle whole profiles with seed 11 and
rebuild the graph, as in the LightGCN control.

Report each seed, mean and sample standard deviation, paired differences from
plain SASRec and from shuffled controls, and training convergence limits.
The previous quick-screen test has already been inspected; this is a development
extension, not an untouched confirmatory experiment. No lambda tuning is added.

Write only the SASRec audit draft to a separate `research/update_2_sasrec_audit.md`
for researcher approval. Do not edit `research/update_2.md` or other report sections.
The extension is done after all planned fits/evaluations and independent result
review; a partial allocation must be reported as incomplete.

## Overnight result

All fifteen fits and evaluations completed and passed independent development
result review. Mean NDCG@10: plain 0.019819; query real 0.023848 (+20.3%),
query shuffled 0.023484 (+18.5%); target real 0.021766 (+9.8%), target shuffled
0.018685 (-5.7%). No run reached the 150-epoch cap.

Query consistency gives the highest mean score, but most of its gain survives
profile shuffle. Target-margin consistency has the larger real-minus-shuffle
difference. These three-seed development results do not establish significance.
See the [separate supervisor audit draft](../../../update_2_sasrec_audit.md).
The supervisor report remains unchanged.
