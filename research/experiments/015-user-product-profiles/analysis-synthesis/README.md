# 015 — Synthesis: do review-derived user profiles make sense, and what next?

Date: 2026-12-08. Combines the evidence from experiments 011, 013 and 015 with four
analyses made for this synthesis:

| Analysis | File | Kind |
|---|---|---|
| Profile signal test on MemoryCD Electronics | [`../analysis-profile-signal/`](../analysis-profile-signal/) | computed (CPU), new |
| Product feature analysis (Electronics) | [`../analysis-electronics/`](../analysis-electronics/README.md) | computed, earlier |
| Literature review | [`literature.md`](literature.md) | web research, every claim cited |
| Feature redesign (v2) and extraction methods | [`feature-redesign.md`](feature-redesign.md), `*-v2.draft.json` | diagnosis on existing outputs + proposal |
| CATN integration plan | [`catn-plan.md`](catn-plan.md) | code reading + data audit + plan |

No GPU job was started for this synthesis. The draft schemas are proposals; no run uses them.

## TL;DR

1. **The current JEVA user features describe the product more than the person.** In-domain
   user "values" correlate with the mean features of the products the user reviewed
   (ρ = 0.83–0.92), and per review with the reviewed product (ρ = 0.71–0.79). The user
   explains only 0.3–17% of the per-review variance. `not_applicable` is used as "not
   mentioned" (argmax in about half of the cells); `none` is never the argmax.
2. **User-specific signal exists, but it is small and mostly redundant with item features.**
   On 323 MemoryCD users (Electronics, leave-last-5, 99 sampled negatives), a profile that
   needs no LLM — the mean product-feature vector of past items ("revealed preference") —
   beats shuffled users by ΔAUC +0.030 [0.013, 0.048] (same-leaf negatives). MiniLM review
   embeddings give +0.026 in-domain and +0.014 cross-domain. The explicit-feature profiles
   are weaker. mixed18 (all 323 users) gives +0.012 [−0.004, 0.028] in-domain and
   +0.005 [−0.011, 0.019] cross-domain; with random negatives, +0.049 and +0.026. The JEVA
   case20 profile shows no detectable signal, but it covers only 65 users (underpowered).
   Once an item-only model is present, no profile adds more than 0.005 AUC.
3. **Earlier positive results are real but not yet specific to the extracted features.**
   exp011: an 18-feature JEVA user graph improves MF by +10% NDCG@10, but a shuffled graph
   already gives +4.8% (1 permutation). exp013: MiniLM profiles give MF +14% over shuffle;
   no effect on LightGCN. Neither result shows that the *interpretable fields* carry the gain.
4. **The literature agrees on the risk.** Reviews often add little over strong baselines
   (Sachdeva & McAuley 2020). LLM natural-language profiles reach baseline accuracy and gain
   controllability (Ramos et al. 2024), not accuracy. No found paper with LLM profile
   features runs a shuffled-profile control or a field ablation, so a rigorous test is itself
   a contribution.
5. **Verdict on exp015: continue, but change its question.** The question "do 12 Holbrook
   dimensions rank products?" is largely answered: weakly, and mostly via category. Ask
   instead: "do review-derived user features add information beyond (a) what the user
   bought and (b) a dense embedding of the same reviews, and do they make recommendations
   controllable?" This needs v2 questions that estimate person-level traits, and a larger
   dataset for model training.
6. **CATN: possible, but not on MemoryCD alone, and not with the released code.** The code is
   TensorFlow 1.10 with bugs: the auxiliary reviews are empty for the users who are trained
   and tested (verified in `preprocessing.py:176` and `CATN.py:81`). MemoryCD's items are
   too sparse (54% of cold-start test ratings are on items no training user reviewed). Use
   an Amazon 2023 domain pair that contains the MemoryCD users, and start with a plain
   `p^T B q` baseline.

## 1. What the Electronics product analysis means

The product side works as a description of advertised benefits. It is not yet a useful
12-dimensional profile:

- Only 3–4 dimensions apply to most Electronics products. Novelty and Knowledge are N/A for
  98%.
- Category explains 61–77% of the variance of the hedonic dimensions.
- Within a category, scores follow description length and price. They do not follow
  customer rating.

For matching users with products, this means: whatever dimension a user values, the
product side mostly answers "what kind of product is this". A user–product dot product then
reduces to "does the user buy this product type". That is a category signal, which any
recommender already has. The new profile test confirms it: with same-leaf negatives,
which remove the category signal, every profile is weak (AUC 0.49–0.56).

## 2. Evidence so far that profiles make sense

| Evidence | Setting | Result | What it shows | What it does not show |
|---|---|---|---|---|
| exp011 | Instruments, MF + JEVA-18 user graph | +10.2% NDCG@10 vs MF; +5.2% vs 1 shuffled graph (λ 0.03, chosen after test results were known) | Graph smoothing helps MF; part of the gain is feature-specific | That the fields matter; significance across permutations |
| exp013 | Instruments, MiniLM user graph, 4 models | MF +14.4% vs shuffle; SASRec-query +16% vs shuffle; LightGCN, GRU4Rec ≈ 0 | Review text groups users with similar tastes | Freedom from leakage (49.6% of edges use future reviews); value for strong models |
| exp015 products | MemoryCD Electronics, 25k products | Face-valid, category-dominated, Aesthetics ≈ Prestige | Extraction is technically sound at scale | Usefulness for ranking |
| exp015 profile test (new) | 323 users, leave-last-5, sampled negatives, same-leaf ΔAUC vs shuffle | RP +0.030, MiniLM +0.026 / +0.014 cross-domain, mixed18 +0.012 / +0.005 (both n.s.), JEVA case20 n.s. (65 users); nothing adds over the item model | A small personal signal exists in history | That JEVA features add anything beyond RP or MiniLM |
| exp015 feature diagnosis (new) | 200 + 1,300 reviews, Flash and 27B | Users explain 0.3–17% of per-review variance; N/A used as "not mentioned" | Current questions measure the review's product | — |

**Overall:** the data support "review text contains a usable personal signal" (exp013, the
MiniLM rows of the profile test). They do not yet support "*our explicit features* capture
that signal". The likely reason is the question design, not the idea: the questions ask what
the review says about the product's benefits, so the answers inherit the product's features.

The mixed18 result is the most direct test of the current explicit features, because it
covers all 323 users. Within a category it is not distinguishable from shuffled users. The
cross-domain mixed18 profile is the only one that is not a copy of past purchases
(ρ −0.03 to 0.24 with RP), but it helps only against random negatives, that is, as a
category signal.

## 3. Is exp015 worth continuing?

Yes, with a narrower and more testable claim. What to keep, change and stop:

| Keep | Change | Stop or pause |
|---|---|---|
| Product extraction (done for Electronics; cheap at 0.43 s/product) | User questions: estimate a person-level trait; anchored levels; `unknown` only for empty text; no N/A on the user side | Demographics, Big Five, style questions (91–100% unknown or constant) |
| Shuffled-user control; same-leaf negatives | Add the "revealed preference" and MiniLM rungs as mandatory baselines | Headline ranking claims on MemoryCD alone (323 users; low power) |
| MemoryCD as a cross-domain showcase and subgroup | Main training dataset: larger Amazon 2023 pair containing the MemoryCD users | Dimensions that are N/A for a whole domain, unless adapted per domain |

### The thesis claim the evidence can realistically reach

Choose one of these and design the experiments for it:

- **A (accuracy).** "Explicit review features improve ranking over shuffled, random,
  revealed-preference and metadata controls, especially for users with few interactions or
  in cross-domain cold-start." Higher risk: the current data say the margin is small.
- **B (interpretability at no cost; recommended primary).** "Explicit features reach the
  accuracy of a dense embedding of the same reviews (or add to it), and they make
  recommendations controllable: editing a field moves recommendations as expected, and each
  field is supported by evidence in the reviews." Lower risk; supported by Ramos et al. 2024
  and TEARS; testable offline (see `literature.md` §3).

B does not exclude A: if the fused model gains, report it.

## 4. How to test it next (ranked)

1. **Done: the mixed18 row of the profile test.** The decision gate failed: with same-leaf
   negatives, mixed18 is not better than shuffled users (in-domain and cross-domain). The v1
   questions cannot carry the claim, so prefer steps 2–3 over more v1 extraction.
2. **Residual test without new extraction.** Subtract from each user feature the part that
   the reviewed products explain (centre within category, or regress the review value on the
   product's features). Does the residual still beat shuffled users, and does it add to RP?
   This separates "what the user values" from "what the user bought".
3. **v2 pilot** (needs your GPU approval; about 4–4.5 GPU-hours on one RTX 3090).
   80 users × 4 domains × 16 reviews, v1 vs v2 on the same reviews. Measure sparsity,
   between-user variance, split-half reliability, false detection on information-poor
   reviews, cross-domain consistency and held-out ranking AUC against RP, MiniLM and the
   category/price/length baselines. Design: `feature-redesign.md` §4.
4. **Bigger dataset for training.** Amazon 2023 Home_and_Kitchen → Electronics (or another
   pair where products have many reviews), including the MemoryCD users as a reported
   subgroup. Extraction cost estimate: 1–2 GPU-days per pair on one RTX 3090
   (`catn-plan.md` §3.3).
5. **Interpretability tests, offline.** Field ablation (drop one field, measure the loss);
   counterfactual edits (set durability = high, measure Coverage@k shift and flip rate);
   evidence check (the review passages support the value; LLM judge plus a small manual
   audit).
6. **CATN** (after step 4). Port it to PyTorch with corrected auxiliary reviews (keep the
   released behaviour as an ablation). Variants, in order:
   - V5: plain `r̂ = μ + b_i + φ(p_u)^T B φ(q_i)` — CATN must beat this;
   - V0: CATN plus the same B term as a residual head;
   - V3: interpretable user-value × product-benefit correlation matrix;
   - V2: alignment loss toward the explicit features.

   Controls: shuffled user features, shuffled item features, random features of the same
   shape. See `catn-plan.md` §4.

### Controls every future claim needs

The ladder (from `literature.md` §4):

1. popularity and bias-only baselines, and a tuned MF/LightGCN;
2. random features of the same size;
3. shuffled profiles;
4. a metadata-only user profile (category and price mix — "revealed preference");
5. a dense embedding of the same reviews;
6. the explicit features;
7. explicit features + the dense embedding.

The claim holds only if rung 6 beats rungs 2–4 clearly and closes the gap to rung 5 or adds
to it. Use full-ranking metrics where the model allows; with sampled negatives, also report
same-leaf negatives. Build profiles only from reviews before the target time.

## 5. Other features, definitions and extraction methods

Full proposal: [`feature-redesign.md`](feature-redesign.md). In short:

- **v2 user dimensions (14; 12 paired with a product question):** `price_value`,
  `quality_reliability`, `convenience`, `aesthetics_image`, `sensory_comfort`, `enjoyment`,
  `learning_depth`, `health_sustainability`, `exploration` (directional: familiar ↔ novel,
  including brand/author loyalty), `expertise`, `risk_caution`, `usage_intensity`; user-only
  `criticality` and `usage_context` (gift reviews get less weight).
- **Wording:** "estimate how much this person cares about X when choosing products like
  this", five anchored levels. `unknown` only when the text has no relevant content. On the
  product side, "uncommon for this product type" is `none`/`low`, not N/A.
- **Free structured signals** (no LLM): rating leniency, price tier of purchases, brand
  repeat rate, verified-purchase share, review length. These already separate users
  (leniency p10–p90: −0.15 to +0.55; brand repeat rate 0.16–0.55). Every LLM feature must
  beat these too.
- **Extraction method:** primary is per-review v2 extraction with per-user aggregation
  (centred within category, with evidence counts); about 26 GPU-hours for MemoryCD with
  Flash, capped at 100 reviews per user-domain. Cheap fallback and complement: one request
  per user and domain over 30–40 sampled permitted reviews, for trait-like dimensions
  (exploration, expertise, criticality); about 1–3 GPU-hours. Also compared: written NL
  profiles, aspect–sentiment triples, open-vocabulary aspects + clustering, pairwise
  questions.

## 6. Using the features in CATN

Full plan: [`catn-plan.md`](catn-plan.md). Key points:

- Code: https://github.com/AkiraZC/CATN (TF 1.10, Python 3.6, no licence, last commit 2020).
  It does not run on our stack; no PyTorch port exists, and RecBole-CDR has no CATN.
- Verified bug: auxiliary documents are built only for non-overlapping users
  (`dataset/preprocessing.py:176`), but training and test look them up for overlapping users
  (`utils/CATN.py:81`), who get zero rows. Other issues: vocabulary fitted on test reviews; the
  bias of cold-start users is never trained; the best test MSE over epochs is printed.
- The paper reports MSE only, with no bias-only baseline; an independent rerun (MuSiC,
  arXiv 2507.04000) does not reproduce a clear win.
- Export format so that extraction can start now: raw per-review distributions (including
  `unknown`/`not_applicable` mass) with review time and domain; a per-product table
  `item_features/<name>.npz`; a `pairs.toml` that maps user to product dimensions. The
  pipeline builds per-stage aggregates (`degree`, `known_mass`, `unknown_mass`, `na_mass`,
  `evidence`, `n_reviews`) only from reviews before the split cutoff.

## 7. Decisions for you

1. **Thesis claim:** A (accuracy) or B (interpretability at no accuracy cost, recommended)?
2. **Running GPU jobs:** case20 Electronics users (job 20490, about 19% after 3 h) and Books
   users (job 20488) hold both GPUs. Let them finish as the full-coverage v1 comparator, or
   stop one to run the v2 pilot (step 3)? Books product features are not available yet, so
   the Books user profiles cannot be tested against Books products.
3. **v2 pilot:** approve about 4.5 GPU-hours? Review the draft questions first
   (`review-values-v2.draft.json`, `product-values-v2.draft.json`).
4. **CATN:** a second protocol inside `recsysup` (cross-domain cold-start, MSE) or a
   separate module? MSE as in CATN, or ranking metrics? Amazon 2023 or 2018? Should "CATN"
   mean the version with corrected auxiliary reviews? This is a major architecture decision;
   record it in `docs/decisions/`.
5. **MemoryCD framing:** a third-party summary describes the MemoryCD task as predicting
   Home & Kitchen from the other three domains (unverified). Our Books → Electronics
   direction is our own protocol choice; state it as such.

## Limitations

- The profile test uses sampled negatives (99 per positive) and 323 users. Item-level
  baselines use 2023 metadata (rating count, average rating), which can include the held-out
  reviews. This affects the item-only model, not the real-minus-shuffled differences.
- JEVA case20 coverage is partial (the first 65 and 121 users by ID) because the jobs are
  still running.
- The v2 coverage figures are estimates by the redesign analysis, not measurements.
- The literature memo marks claims taken from abstracts or third-party summaries as
  unverified.
- No independent reviewer has checked the profile-test code yet. I read the split,
  sampling, metric and cross-validation code; profiles use only reviews before each user's
  cutoff, and the shuffled control reuses the same candidates.
