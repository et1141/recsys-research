---
status: done
---

# EXP-032 — User-differentiating aspect discovery for Amazon Movies & TV 2014

**TL;DR.** Extended EXP-026 Method C to full pre-2012 Amazon Movies & TV 2014 reviews using four discovery streams (`C0` single reviews, `C1` same film / different users, `C2` same user / different films, `C3` CF twins with `>=3★` split), semantic clustering, and a blind held-out audit (`H_natural` 160 + `H_panel` 240 = 400 unseen reviews). The audit filtered out **5 trap dimensions** (`rewatchability_and_binge_habit`, `adult_sophistication`, `family_coviewing_vs_adult_only`, `conciseness_and_tightness`, `absurdist_weirdness_vs_conventional`) and packaged **10 Clef-Flash 8k-safe pilot pairs** into [Pack A](features-movies-pilot-pack-a/README.md) (5 broad/style pairs) and [Pack B](features-movies-pilot-pack-b/README.md) (5 niche/boundary pairs incl. `violence_gore`). **0/15 candidates have statistically proven `user_icc_item_adj_pref > 0.10` yet** (low audit power), so a bounded Clef-Flash pilot + MF/LightGCN/SASRec check is required before any ~1M extraction.

**Iteration 02** (2026-12-23, [report](iterations/02-scaled-discovery/report.md)): a larger discovery gave 38 candidates. **15 passed the pilot gates**, so there are 30 accepted axes, not the 42 that were wanted. Many of their preference answers are not supported by the review text; only 6 also pass with a stricter certainty cut.

**Structure:** one central [candidate registry](candidates.md) ([CSV](candidates.csv)) plus one folder per run in [iterations/](iterations/README.md). Iteration 01: [report](iterations/01-method-c-plus/report.md) · [Pack A](iterations/01-method-c-plus/features-movies-pilot-pack-a/README.md) · [Pack B](iterations/01-method-c-plus/features-movies-pilot-pack-b/README.md) · [ranking](iterations/01-method-c-plus/candidate_ranking.csv) · [agent state](agent.md).

## Research question

Which new interpretable `work + preference` review dimensions for **Amazon Movies & TV 2014** best differentiate users stably across films (high item-adjusted `user_icc`), cover short-history users (`1–5` reviews), stabilize quickly, and complement the 11 existing EXP-025 Movies features?

## Data boundary

- Strictly pre-2012 (`unixReviewTime < 1325376000` exclusive) Amazon Movies & TV 2014 5-core (`905,977` eligible kept after blank, copy, and EXP-025 `smoke` exclusions).
- Independent SHA-256 bipartite split (`D`: `507,364` rows, `52,077` users, `32,367` items; `H`: `57,103` rows, `13,428` users, `9,131` items) with zero shared users or items between `D` and `H`.
- Existing EXP-025 JEV cache (`data/local/exp025-coldstart/reviews.parquet`, read-only) used strictly for Movies `profile-eda` baseline (`n=648,249`) and post-audit complementarity/calibration (`254` overlapping reviews).

## Completion summary

- All automated leakage, disjointness, blinding, `icc1`/`leave_one_out_residual` parity, and JEV 8k schema checks pass (`iterations/01-method-c-plus/test_exp032.py`).
- Independent `research-review` passed (`PASS WITH MINOR NOTES`, 0 blocking findings); outcome prioritization integrated into [report.md](report.md).
- Delivered (iteration 01): `features-movies-pilot-pack-a` (`~5,713` est. tok.), `features-movies-pilot-pack-b` (`~5,734` est. tok.), `features-movies-pilot-all` (reference), and 40 synthetic contrast controls (`iterations/01-method-c-plus/artifacts/controls-pilot/`).
