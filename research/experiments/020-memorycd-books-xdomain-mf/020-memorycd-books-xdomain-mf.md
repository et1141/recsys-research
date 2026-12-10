---
status: clarifying
---

# 020 — MF on MemoryCD Books with profiles from other domains

TL;DR: Does a user profile built only from the user's *other* domains (Electronics,
Home and Kitchen, Beauty and Personal Care) improve MF in Books? The profile uses the
exp015 review-values-v2 user features (Clef-Flash). This is a small pilot: it can show
a large effect, but a null result does not show that the profiles are useless.

## Why

- Thesis direction: interpretable user profiles for cross-domain transfer.
- The supervisor asked for Books.
- MemoryCD is the only data we have with the same users in several domains and
  finished v2 user features.
- A profile from other domains cannot leak Books review text. It tests transfer
  directly.

## Steps

- Data: MemoryCD Books (HF `WZDavid/MemoryCD`, revision `0c444b9`), iterative 5-core:
  285 users, 1,964 items, 11,291 interactions. Split: leave-last-two, as in 013/014.
- Profile: per user, aggregate v2 features of source-domain reviews written strictly
  before the user's Books VALID interaction. No Books reviews are used.
- Variants (MF only):
  1. `mf`: no profile.
  2. `mf+xdomain`: neighbour penalty with the cross-domain v2 profile.
  3. `mf+xdomain+shuffle`: the same profiles permuted among users (the hypothesis test).
  4. Optional: `mf+books-v2`, the same features from Books TRAIN reviews only
     (in-domain reference).
- Stage 1 on VALID, selection, stage 2 on TEST, as in 013. Paired per-user
  comparison of variant 2 vs 3, with a user bootstrap CI.
- Metrics: as in 013 (NDCG@10 main, plus HR/recall/MRR), full ranking over all
  Books items.

## Limitations (known before running)

- 285 test users: only a large effect is detectable.
- Warm setting: each user has about 38 Books interactions in TRAIN. This is not
  cold-start.
- The users were selected by MemoryCD for long histories in all four domains, so
  the results do not generalize to typical users.

## Done when

- Stage-2 results for variants 1–3 (and 4 if agreed) with 3 seeds, paired test of 2 vs 3.
- `report.md`: answer, table, limitations, reproduction commands.

## References

- MemoryCD: [arXiv 2603.25973](https://arxiv.org/abs/2603.25973),
  [dataset](https://huggingface.co/datasets/WZDavid/MemoryCD),
  [code](https://github.com/AgentMemoryWorld/MemoryCD).
- [013](../013-unified-rerun/013-unified-rerun.md) (protocol), 014 (Books, MiniLM),
  015 (v2 user features, branch `exp015-v2-products-ranking`).
