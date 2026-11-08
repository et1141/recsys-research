# 002 — Text profiles versus a shuffled control

**TL;DR:** Real text profiles scored **0.027017 test NDCG@10**, versus
**0.023921** with shuffled profiles: **+12.95%**. This supports useful profile
assignment in this one paired-seed test; it is not a robustness claim.

Same Musical Instruments 2018 split: 20,328 users, 9,145 items, full ranking.
All models use training seed 0; validation selects checkpoints. No tuning.

| Model | Test NDCG@10 | Test Recall@10 | Selected epoch |
|---|---:|---:|---:|
| BPR-MF | 0.023274 | 0.044113 | 27 |
| MF + real text profiles | 0.027017 | 0.049589 | 119 |
| MF + shuffled text profiles | 0.023921 | 0.045167 | 36 |

Real profiles improved NDCG@10 by **16.09% versus MF**; the shuffle improved it
by only **2.78%**. The observed real-profile advantage therefore survives this
matched control. More training seeds and permutations are needed before a
stable semantic-benefit claim.

The control kept the same L2, similarity coefficient 0.01, dimensions, optimizer
and evaluation. Permutation seed 0 reassigned the cached vectors and donor counts
among 20,325 profiled users; padding and three users without profiles stayed
fixed. The same top-20 graph construction was applied. No embeddings were re-encoded.

Shuffle training/evaluation took **112.8 seconds** (46 epochs, best 36), plus
**2.2 seconds** for graph construction. All GPU apps are stopped. Estimated
configured-resource cost for the complete stage is about **$0.55**, plus
image-build CPU costs; this is not a billing export.

All three results passed independent review. Every user's checkpoint ranking
and metrics were reproduced with zero mismatches. Results remain development
evidence under the draft protocol, not official paper-reproduction results.

Runs: [MF](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/48dbcdd8),
[real profiles](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/a209efd3),
[shuffle](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/71364fc5).
Checkpoints, mappings, predictions and provenance are stored locally under
`artifacts/<run-id>/` and on Modal Volume `recsysup-ranking`.
[Protocol and exact control](../../eval_protocol_single_run.md),
[review/provenance details](agent.md), [reproduction command](../../../docs/modal.md).

**Next:** discuss tuning or other experiments after this report. None launched.
