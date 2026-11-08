---
status: analyzing
---

# Replace personality prediction with user similarity from review embeddings

Replace personality prediction with user similarity based on review embeddings from a newer text encoder.

The first paired seed-0 comparison is complete and independently reviewed:
test NDCG@10 0.023274 for MF and 0.027017 with text similarity (+16.09%).
The fixed shuffled-profile control is also complete: test NDCG@10 0.023921;
real profiles scored 12.95% higher. All three results passed independent review.
See the [short report](report.md). Tuning, additional seeds and further
permutations remain deferred. Current results are development evidence.

- Model: BPR-MF with the user similarity penalty from [001](../001-pemf-cd-reproduction/001-pemf-cd-reproduction.md). Control: the same model with a shuffled similarity matrix.
- Dataset: Amazon Musical Instruments (2018 official 5-core), with exactly the same cleaned cohort and fixed splits as 001.
- User profile: mean embedding of the user's training-split Amazon reviews, from a pretrained encoder (no fine-tuning).
- Depends on the shared base from 001 (data, [evaluation protocol](../../eval_protocol.md), baselines).
- When poor results: try other encoders. 
