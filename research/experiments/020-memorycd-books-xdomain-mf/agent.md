# 020 — agent state

## Progress

- Phase: clarifying (2026-12-10). Ticket drafted; no code, data preparation or runs yet.
- Next: researcher decisions below, then implementation and an independent protocol review.

## Evidence gathered (2026-12-06 to 2026-12-10)

- MemoryCD source: `users/cross_domain_users_sampled.jsonl.gz`, SHA-256
  `8edebfecbd7e05e6461c6dfd86296419eca7e1119c1b534985097b7d0bad390a`
  (HF revision `0c444b9`). The cluster copy in
  `009-broad-profiles/exp_temp/memorycd/` is byte-identical.
  The 12-domain release of 2026-11-12 (evaluation windows, candidates) was
  reverted on 2026-11-18; do not use it.
- Official MemoryCD protocol (`eval_core.py:load_cross_domain_jsonl`): test = last 3
  target interactions, memory = all source interactions without a time cutoff,
  19 stored negatives. We do not copy this: no time cutoff is a future leak
  (257 of 323 users have source interactions at or after their first H&K test point),
  and 20 sampled candidates inflate metrics.
- Books 5-core (unique user-item pairs): 11,291 interactions, 285 users, 1,964 items.
- v2 user features: Slurm 20533 `review-values-v2-full-flash`,
  `/Ziob/333490/recsys-runs/015-user-product-profiles/catalog-flash-v1/runs/review-values-v2-full-flash/shard-000/cases.results.jsonl`.
  Slurm state FAILED only because of single row errors (researcher confirmed 2026-12-10).
  Request selection (`015/v2-pilot/build_full.py`): per user and domain, up to 100 most
  recent nonblank reviews strictly before the user's Electronics leave-last-5 cutoff;
  115,193 requests.
- Coverage estimate (selection rule recomputed, row errors ignored): source-domain
  reviews with v2 features before each user's Books VALID time: median 149,
  p10 32; 9 of 285 users have fewer than 10, 5 have none.

## Proposed protocol (not yet agreed)

- Dataset entry: `memorycd-books-5core-l2o-v1`; dedup latest row per (user, item),
  iterative 5-core, leave-last-two with the shared tie-break.
- Profile source: a new precomputed per-user vector table (cross-domain rows are not
  stage-train rows, so the existing `features` source cannot be used). Built from v2
  results joined to source timestamps via `review_id = user:domain:index`. Keep only
  reviews with time < the user's Books VALID time, in both stages. This is stricter
  than needed for stage 2 (TEST time), but one profile for both stages is simpler.
- Aggregation: as in `015/analysis-v2-signal` (expected level per ordinal field,
  review weight, centring within domain and category, shrinkage). Users without
  evidence get a zero profile and no neighbours.
- Graph: k = 20, cosine, as in 013/014. Report `future_leakage/*`.
- Grid and seeds: the MF grid of 013, seeds 0, 1, 42.
- Compute: CPU, local or lab queue; estimated well under 2 CPU-hours.

## Open decisions (researcher)

1. Variant 4 (in-domain Books v2 profile): include or skip.
2. Aggregation: reuse the 015 analysis aggregation or a plain mean of field scores.
3. Compute budget and location.

## Quick pilot (2026-12-10, researcher: "quick pilot, not a full experiment")

- Script: `pilot/pilot.py` (outside the shared runner; exploratory only). Baseline grid
  lr x l2 on VALID, lambda in {0.01, 0.1, 1} per profile on VALID, then seeds 0/1/42 on TEST;
  early stopping on VALID, no TRAIN+VALID refit. Profile centring within domain only
  (015 also centres within category).
- v2 input is PARTIAL: the SSH stream broke (cluster unreachable), 84,624 of 115,193 rows.
  xdomain profiles cover 211/285 users (median 107 reviews); books_v2 210/285 (median 11).
  Rerun on the full file when the cluster is reachable.
- First run: local, outputs in the job tmp dir (`result-partial.json`, `run-partial.log`).
