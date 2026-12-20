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
