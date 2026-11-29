---
status: running
---



# 006 — LightGCN with user profiles

**TL;DR:** Test whether similarity between user profiles improves LightGCN beyond its interaction graph.

Initial comparison complete: real profiles improved test NDCG@10 by 5.25% over baseline and 4.27% over shuffle. [Report](report.md).

**Extension (2026-11-16):** Repeat real/shuffled profiles with raw cosine **>= 0.7**, retaining at most 20 neighbours and renormalizing surviving weights. Reuse the baseline and all other settings. Report coverage and ranking metrics; one seed/permutation, no tuning.

- Reuse exp002's Musical Instruments cohort, fixed splits and training-review profiles.
- Compare LightGCN, LightGCN + real profile graph, and LightGCN + shuffled profiles.
- Add exp002's neighbour-mean penalty to final propagated user embeddings. Keep ordinary LightGCN propagation unchanged.
- Select on validation NDCG@10; evaluate full ranking with the same masking and metrics as exp002.
- This is a transfer experiment. Novelty and SOTA remain unestablished; richer profiles are future work.

Done when the implementation passes independent review and the comparisons have reproducible results. Modal budget: USD 5 total; tuning is deferred.

[Method overview](../lightgcn-profile.md) · [Evaluation](../../eval_protocol_single_run.md) · [Implementation state](agent.md)
