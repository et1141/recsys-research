# 001 — First MF baseline result

**TL;DR:** The requested seed-0 BPR-MF run completed and passed independent
result review. Test NDCG@10 is **0.023274**. The paired text model scored higher;
see the [shared comparison](../002-pemf-cd-text-similarity/report.md).

BPR-MF learns user and item vectors by ranking observed interactions above
uniformly sampled unobserved items, with an explicit sampled L2 penalty.

- Dataset: Musical Instruments 2018, fixed cleaned cohort and temporal splits;
  20,328 users, 9,145 items, 131,588 training interactions.
- Run `48dbcdd8`: 37 epochs, best validation epoch 27, patience 10.
- Selected-checkpoint validation NDCG@10: 0.029128.
- Test NDCG@10 / Recall@10 / HitRate@10 / MRR@10:
  0.023274 / 0.044113 / 0.046980 / 0.017440.
- Training plus evaluation: 92.779 seconds; full worker: 100.586 seconds on L40S.
- [W&B run](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/48dbcdd8),
  [Modal app](https://modal.com/apps/et1141/main/ap-NfmAA9qFWP0xfTCczYQcch),
  [local artifacts](artifacts/48dbcdd8/).

The independent reviewer reproduced every validation/test user's top-20 list
from the saved checkpoint and recomputed all user and aggregate metrics with
zero mismatches. Source, lock, data hashes and validation checkpoint selection
were verified. W&B `review_status=accepted`; `run_class=development` is retained.
The separate one-epoch pilot `3e73714d` is diagnostic evidence, not a second seed.

Source commit: `8b139992389370c365f9ce37966ebe27a609b08d`.
Protocol: [amazon-instruments-v2-draft](../../eval_protocol_single_run.md).
Durable checkpoint, predictions and provenance remain on Modal Volume
`recsysup-ranking`, `/artifacts/001-pemf-cd-reproduction/48dbcdd8/`.

The paper motivates the similarity idea but originally evaluates rating
prediction. This run evaluates full-ranking implicit recommendation and is not
a reproduction of the paper's numbers. Additional seeds and controls are deferred.
