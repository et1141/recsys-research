# 006 — LightGCN with user profiles

**TL;DR:** Real profiles improved test NDCG@10 by **5.25% over LightGCN** and **4.27% over shuffled profiles**

| Variant                                                                                               | Test NDCG@10 | Test Recall@10 |
| ----------------------------------------------------------------------------------------------------- | -----------: | -------------: |
| [LightGCN](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/d65ee6ea)          |     0.031484 |       0.059007 |
| [Real profiles](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/5d180dec)     | **0.033137** |   **0.061356** |
| [Shuffled profiles](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/7f596bd7) |     0.031780 |       0.058787 |

Same Musical Instruments split as 002: 20,328 users, full ranking, validation-selected checkpoints. Profiles influence final user vectors through the neighbour-mean penalty.

One seed, one permutation, no tuning: development evidence, with no established novelty or SOTA claim.

All metrics passed independent review. Small CPU/CUDA near-tie ranking differences changed no metrics; exact cross-device ranking reproduction failed.


[Method overview](../lightgcn-profile.md) · [Protocol, review caveats and reproduction](agent.md)
