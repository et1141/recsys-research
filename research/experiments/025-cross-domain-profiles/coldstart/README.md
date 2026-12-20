# EXP-025 cold-start evaluation of the extracted profiles

**TL;DR.** Do JEV profiles extracted from book reviews help recommend movies to users with no movie history? Training-free test on the complete EXP-025 extraction (1,141,021 reviews, core12 + addon-v2). Protocol fixed on 2026-12-20, before any result of this protocol was seen.

## Why a new protocol

The original EXP-025 protocol scored only movies rated after 2012 and kept 280 VALID / 573 TEST users with a relevant film. The VALID diagnostic had 3 users with a hit, so it could not show an effect either way. The hidden users already have at least three movie ratings before 2012. Scoring those too gives about 1,000 VALID and 2,000 TEST users.

## Protocol

- **Main test (standard CDR cold-start).** VALID (1,000) and TEST (2,000) users keep their seeded split. All their movie ratings are hidden. Input: their pre-2012 Books reviews only. Targets: all their movie ratings, of any year, on catalogue films. VALID selects settings. TEST is evaluated once with frozen settings.
- **Second test (chronological).** 3,585 natural cold readers. Input: pre-2012 Books reviews. Targets: movie ratings from 2012 on. Votes and popularity use pre-2012 ratings only.
- **Positives.** Two variants: every rating is a positive (implicit feedback), or only ratings of at least 4 stars. Votes and popularity use the same definition as the targets. Each variant selects its settings on its own VALID run.
- **Catalogue.** 39,132 films with at least one extracted pre-2012 review, from independent film reviewers or TRAIN users. All methods rank the same candidates.
- **Donors.** 13,235 TRAIN users: Books profiles, Books interactions and movie ratings. Popularity counts the ratings of all users outside the VALID, TEST and natural cohorts.

## Compared methods

| Method | Idea |
|---|---|
| Popularity | Most-rated films |
| Books CF | Neighbours who reviewed the same books (no text) |
| Random neighbours | Votes of random TRAIN users (control for the voting itself) |
| JEV neighbours | Neighbours by the Books JEV profile: preferences, properties of the books read, genre, or all |
| Genre neighbours | Neighbours by the Books genre mix only (does JEV add more than genre?) |
| JEV user–item | Similarity of the user's profile to the film's profile (preference → film property, and properties of liked books → film properties), alone and as a re-ranking of the most popular films |

**Profile variants (added 2026-12-20, before results).** JEV often extracts no preference from a review. If a user mentions a property of a work, the user probably cares about it. So the preference methods also run with a combined profile:

- *pref*: the 8 preference axes.
- *prefwork*: the 8 preference axes plus the 8 work-property axes from the user's own Books reviews. Neighbours use all 16 z-scored columns. User–item matching adds the z-scored preference and work values on each axis.

Main comparison: profile {pref, prefwork} × positives {≥4 stars, all}.

Every personalized method is also scored against shuffled users: each user gets another user's list. This tests if the lists are personal and not just good global lists.

Metrics: NDCG@10 (main), Recall@10 and HR@10. Paired bootstrap 95% intervals over users against Popularity, Books CF and Random neighbours. Results are also given by Books history length.

**Profile sanity check.** The 13,235 TRAIN users have profiles from both domains. Per dimension, we correlate a user's Books value with the same user's Movies value, and compare with random user pairs and a within-Books split-half ceiling. Review length is a writing-style reference.

## Deviations from the EXP-025 ticket

- The main test is not chronological. A user's Books profile can include reviews written after a hidden movie rating. This is the standard CDR protocol (CATN, EMCDR, PTUPCDR). The natural cohort keeps the chronological check.
- TRAIN users' movie reviews also describe films. This is valid here: query users are disjoint, and the user–item methods learn nothing on TRAIN. A learned preference → property mapping would need the original separation.
- `eda/reviews.pkl` (667,672 reviews, built before the extraction was complete) and the `eda/` code are not used.

## Results · 20 December 2026

**TL;DR.** Book-review JEV profiles find useful movie neighbours: about twice the popularity NDCG@10, and personal (shuffled-user control p = 0.001). They match but do not beat neighbours from co-reviewed books. Genre gives most of the gain. Direct user–film profile matching does not beat popularity. In the chronological natural cohort, no method beats popularity.

TEST, 2,000 hidden users, NDCG@10 × 1000 (settings frozen on VALID):

| Method | ≥4 stars | All ratings |
|---|---:|---:|
| Popularity | 11.7 | 12.7 |
| Random neighbours | 13.3 | 14.8 |
| Books CF | 22.1 | 27.1 |
| JEV neighbours, pref | 16.9 | 18.7 |
| JEV neighbours, prefwork | 18.8 | 19.2 |
| Genre neighbours | 20.1 | 23.7 |
| JEV neighbours, all | 21.2 | 24.8 |
| User–item, item profile (rerank top 100) | 14.2 | 16.9 |
| User–item, prefwork (rerank top 100) | 11.3 | 14.1 |

- JEV neighbours (all) − popularity: +9.6 [+6.4, +12.8] and +12.1 [+9.0, +15.3]. JEV neighbours (all) − Books CF: −0.9 [−4.3, +2.5] and −2.2 [−5.5, +1.2].
- prefwork − pref is small and positive: neighbours +1.8 [+0.4, +3.3] (≥4 stars) and +0.4 [−1.4, +2.3] (all). This is weak evidence after many comparisons.
- User–item on the whole catalogue is close to 0. As a re-ranking of the 100 most popular films, it is close to popularity.
- Natural cohort (3,585 users, chronological): popularity scores 4.7 (≥4 stars) and 3.9 (all). No method beats it: every CI of the gain includes 0. The best is genre neighbours with all ratings, +1.2 [−0.1, +2.5]. Raw user–item and random neighbours (all ratings) score lower than popularity.
- Profile check: a user's Books and Movies profiles agree at r 0.37–0.52 on most dimensions, against ±0.02 for random pairs. Film properties described by *other* reviewers still correlate 0.13–0.40 with the user's Books profile. Writing style explains part of the preference agreement, most for complexity (0.48 → 0.22).

Figures: [TEST](figures/ranking-test.png) · [VALID](figures/ranking-valid.png) · [natural](figures/ranking-natural.png) · [prefwork − pref, TEST](figures/prefwork-vs-pref-test.png) · [prefwork − pref, VALID](figures/prefwork-vs-pref-valid.png) · [profile consistency](figures/consistency.png). Numbers: `artifacts/*.json`.

**Limitations.** No independent review: the researcher skipped it for time. Several selected settings lie at the edge of the grid (k = 2000, N = 100). Random neighbours show p = 0.004 on VALID ≥4 stars. Its donors do not depend on targets, so this is a chance result (1 of 4 runs).

**Reproduce** (from this folder; outputs go to `data/local/exp025-coldstart`):

```sh
PY=../../../../.venv/bin/python   # repository venv
$PY features.py && $PY -m pytest -q tests test_consistency.py
for s in valid test natural; do for p in all liked; do $PY run.py --split $s --positives $p; done; done
$PY consistency.py
/opt/anaconda3/bin/python plot_ranking.py && /opt/anaconda3/bin/python plot_consistency.py
```
