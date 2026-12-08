# Do the existing user profiles carry personalization signal? MemoryCD Electronics

**TL;DR.** We ranked each user's 5 most recent Electronics purchases against 99 sampled negatives. Users' profiles came only from reviews written before those purchases. We compared every profile with the same profile given to a random other user (shuffled control).

1. **Some user-specific signal exists, but it is small.** The revealed-preference profile (mean product-benefit vector of the user's past items) beats its shuffled control by ΔAUC +0.030 [0.013, 0.048] with same-leaf negatives and +0.080 [0.063, 0.098] with random negatives. A dense text baseline (MiniLM, past Electronics reviews) gives about the same: +0.025 [0.018, 0.033] and +0.079 [0.068, 0.090].
2. **It adds almost nothing to an item-only model.** A logistic regression on item features (rating, price, length, the 12 product scores, category affinity) reaches AUC 0.679 (same leaf) and 0.715 (random). Adding any user profile, by any method we tried, changes AUC by at most +0.005. The full 144-weight user × product interaction is worse than the item model alone.
3. **The review-derived JEVA (case20) profiles show no measurable signal yet.** On the 65 users with complete in-domain coverage: ΔAUC −0.003 [−0.042, 0.035] (same leaf). From Books, 121 users: +0.010 [−0.014, 0.035]. These subsets are too small to detect an effect of the size RP shows: RP on the same 65 users is +0.023 [−0.020, 0.065].
4. **In-domain JEVA "user values" mostly repeat the reviewed product.** At review level, the extracted value correlates with the reviewed product's score at ρ = 0.79 (Sensory) and 0.71 (Entertainment). At user level, JEVA values correlate with the revealed-preference profile at ρ = 0.92 and 0.83. They are a noisy copy of what the user bought, not independent evidence about the user.
5. **mixed18 user values** (5 dimensions with a matching product dimension, all 323 users) show weaker signal. From past Electronics reviews: +0.012 [−0.004, 0.028] (same leaf) and +0.049 [0.033, 0.065] (random). From the other 3 domains only (cross-domain): +0.005 [−0.011, 0.019] and +0.026 [0.007, 0.044]. The cross-domain signal therefore appears only when negatives come from other categories. It is not detectable within a category. In-domain mixed18 values also echo the reviewed product (ρ up to 0.71).

**Verdict.** The existing profiles carry a weak, real personalization signal. It is not yet useful beyond item-side baselines on this data. The review-derived features do not add to the revealed-preference baseline or to MiniLM in any test we could run. This is a negative result for the current profiles, not for the method. See "Next tests".

---

## Data

| Item | Value |
|---|---|
| Users | 323 MemoryCD cross-domain users (HF revision `0c444b9a`), 4 domains, 314,116 reviews |
| Electronics | 44,268 reviews (50–1,034 per user, median 101); 99.94% join to products with features |
| Product features | Clef-Flash benefits12 v1: 25,424 products × 12 dimensions × 6 options. Score = expected degree (P(low) + 2P(moderate) + 3P(high)) / 3 |
| Item overlap | 25,441 items: 17,134 reviewed by 1 user, 8,307 by ≥ 2. Only 34% of held-out items occur in any other user's history, so item-item CF cannot score most positives |
| Ratings | 58.5% five stars, 2.3% one star. Time span 2001–2023; median held-out cutoff 2022.6 |
| JEVA case20 (partial) | Electronics: 9,886 reviews. Complete history for the first 65 users by user-id order. Books: 21,709 reviews, first 121 users. The extraction jobs were still running |
| mixed18 | 314,116 reviews, store `memorycd-18-20261206`. 10 score features exported (`export_mixed18.py`), window means of score/4 |
| MiniLM | `all-MiniLM-L6-v2`, 128 tokens, CPU. Items: title + features + description. Reviews: title + text (`embed.py`) |
| Books products | The benefits12 run for Books is empty, so no Books-side product test was possible |

## Protocol

- **Split.** Per user: sort featured Electronics reviews by time and hold out the last 5. History = reviews strictly before the first held-out timestamp, in all domains. Held-out items already in the history are dropped (24). Total: 1,591 positives.
- **Candidates.** Each positive is ranked against 99 negatives that the user never reviewed, drawn from the 25,424-product catalog in 3 ways:
  - *same leaf*: same full category path (68% of cases); if fewer than 99 items remain, the nearest parent category;
  - *popularity-matched*: same Amazon rating-count bin (20 quantile bins);
  - *random*: uniform over the catalog.
- **Metrics.** AUC, NDCG@10 and HR@10 per positive, then averaged per user. 95% CIs come from a bootstrap over users (2,000 resamples). Differences are paired per user.
- **User profiles** (12-dimensional, in the product space):
  - **RP**: revealed preference, the mean product vector of history items;
  - **JEVA-E / JEVA-B**: case20 author values averaged over history reviews (Electronics / Books). Expected degree; unknown and N/A contribute 0; novelty is P(novelty_preferred);
  - **M18-E / M18-X**: mixed18 values (play, aesthetics, sensory, durability, environmental) from Electronics / non-Electronics history reviews, mapped to the matching product dimension;
  - **MiniLM-E / MiniLM-X**: mean embedding of history reviews (Electronics / other domains), scored by cosine to the item embedding.
- **Scorers.**
  - Zero learning: dot product p·q, and the centered dot (p − mean p)·q, which removes the part shared by all users.
  - Controls: equal weights (Σq), and the same profile given to another user (20 random derangements, averaged).
  - Learned: logistic regression with 5-fold cross-validation over users on item features [log Amazon rating count, log price, price missing, log description words, average rating, the 12 product scores q, user's category affinity (share of history items in the same leaf / level-3 category)] plus one of: the centered dot (1 weight), the 12 matched products p_d·q_d, or all 144 products p_i·q_j.
  - Late fusion: z(item model score) + α·z(profile score) per candidate list, with α ∈ {0, 0.1, …, 2} chosen on training users.

## Results

![Ranking](fig1_ranking_auc.png)

*Fig. 1. AUC per method, all 323 users. Grey = control (random scores averaged over 20 draws; shuffled profiles averaged over 20 derangements, MiniLM over 5). Learned and fusion models were not run for pop-matched negatives (empty rows). The item-only logistic regression is far above every zero-learning scorer, but part of its advantage is item recency and future metadata (see Limitations).*

![Gain over shuffled control](fig2_personalization_gain.png)

*Fig. 2. Real profile minus the same profile given to another user. "alone": zero-learning score. "+ item model": late fusion with the item-only regression. Numbers in brackets: users in the subset.*

### Key comparisons (ΔAUC, real minus shuffled profile, [95% paired bootstrap CI])

| Profile | Users | Same-leaf, alone | Random, alone | Same-leaf, + item model | Random, + item model |
|---|---|---|---|---|---|
| Revealed preference (RP) | 323 | +0.030 [+0.013, +0.048] | +0.080 [+0.063, +0.098] | -0.000 [-0.002, +0.001] | +0.003 [-0.001, +0.007] |
| mixed18 values, in-domain | 323 | +0.012 [-0.004, +0.028] | +0.049 [+0.033, +0.065] | +0.000 [+0.000, +0.000] | +0.001 [-0.001, +0.003] |
| mixed18 values, cross-domain | 323 | +0.005 [-0.011, +0.019] | +0.026 [+0.007, +0.044] | -0.001 [-0.002, +0.000] | -0.000 [-0.002, +0.001] |
| MiniLM, in-domain | 323 | +0.025 [+0.018, +0.033] | +0.079 [+0.068, +0.090] | +0.000 [+0.000, +0.000] | +0.005 [+0.002, +0.008] |
| MiniLM, cross-domain | 323 | +0.014 [+0.007, +0.021] | +0.012 [+0.004, +0.019] | +0.002 [+0.000, +0.003] | +0.001 [-0.000, +0.003] |
| JEVA case20, in-domain | 65 | -0.003 [-0.042, +0.035] | +0.029 [-0.008, +0.065] | -0.000 [-0.003, +0.003] | +0.003 [-0.004, +0.011] |
| RP, same users | 65 | +0.023 [-0.020, +0.065] | +0.085 [+0.051, +0.117] | +0.003 [-0.001, +0.007] | +0.007 [-0.003, +0.017] |
| MiniLM in-domain, same users | 65 | +0.022 [+0.007, +0.037] | +0.062 [+0.042, +0.082] | +0.000 [+0.000, +0.000] | +0.002 [-0.002, +0.006] |
| JEVA case20, from Books | 121 | +0.010 [-0.014, +0.035] | +0.010 [-0.018, +0.040] | -0.001 [-0.003, +0.001] | +0.000 [+0.000, +0.000] |
| RP, same users | 121 | +0.044 [+0.013, +0.074] | +0.093 [+0.065, +0.122] | +0.002 [-0.001, +0.004] | +0.005 [-0.000, +0.011] |
| MiniLM cross-domain, same users | 121 | +0.016 [+0.005, +0.028] | +0.010 [-0.002, +0.023] | +0.001 [-0.002, +0.004] | +0.001 [-0.000, +0.003] |
| LR + RP + JEVA-E (12 matched) minus LR + RP (12 matched) | 65 | – | – | -0.000 [-0.006, +0.005] | +0.002 [-0.005, +0.011] |
| LR + RP + mixed18-E (matched) minus LR + RP (matched) | 323 | – | – | +0.000 [-0.001, +0.001] | +0.000 [-0.001, +0.001] |

"+ item model" = late fusion with the item-only regression, real minus shuffled profile. "+0.000 [+0.000, +0.000]" means α = 0 was chosen in every fold: the profile was not used. The last two rows compare learned models (12 matched weights) with and without the review-derived profile.

Full tables: [`tables.md`](tables.md) (Table 1: all methods; Table 2: all paired differences). Raw values: `results.csv`, `differences.csv`; audit and T2 numbers: `stats.json`.

### Interpretability (T2)

![Interaction weights](fig3_interaction_weights.png)

*Fig. 3. Learned 144-weight user × product interaction, same-leaf negatives. Left: revealed preference, 323 users. Right: JEVA in-domain, 65 users.*

- For RP, the matched dimensions get slightly positive weights on average (diagonal mean 0.10 vs off-diagonal −0.01; random negatives: 0.24 vs −0.02). This agrees with "users buy products like their past products". The largest weights are off-diagonal and hard to explain, for example user Sensory × product Ease of use −0.53. Because this model does worse than the item model alone, read these weights as noise.
- For JEVA (65 users), the diagonal mean is about 0 (−0.03). The weights do not show interpretable value–benefit matching.

![Values vs products](fig4_values_vs_products.png)

*Fig. 4. Spearman correlation between an extracted user value and the same product dimension. Dark: review level, value from one review vs the product of that review. Light: user level, JEVA profile vs revealed-preference profile. Grey: JEVA profile vs (mean product score of items rated 5 − items rated ≤ 3), 64 users. With 64 users, |ρ| < 0.25 is within noise.*

- The extracted "author value" mostly describes the reviewed product (dark bars, up to ρ = 0.79). Averaged over a user's history, it reproduces the revealed-preference profile (light bars).
- Stated values hardly predict which products the user rated high or low (grey bars). Durability is −0.23, opposite to the expected sign; with 64 users this is within noise.
- mixed18 shows the same echo. Review level, value vs reviewed product: Play–Entertainment ρ = 0.71, Sensory 0.67, Aesthetics 0.48, Durability 0.32, Environment 0.32. User level, in-domain profile vs RP: 0.75, 0.83, 0.53, 0.14, 0.42. The **cross-domain** mixed18 profile (Books, Home, Beauty reviews only) correlates with the user's Electronics RP at only ρ = −0.03 to 0.24. This is the only profile here that is clearly not a copy of the Electronics purchases. Its signal is small: +0.026 AUC with random negatives, no detectable signal within a category, and no gain on top of the item model.

## Limitations

1. **Item metadata contains future information.** `rating_number` and `average_rating` come from the 2023 metadata snapshot. They can include the held-out reviews themselves. This inflates the item-only regression (and fusion models built on it). It does not affect the real-minus-shuffled deltas, because both sides use the same item features.
2. **Popularity sampling artifact.** The catalog consists only of items that the 323 users reviewed. Held-out items are recent and are often reviewed by no other user, while every sampled negative was reviewed by someone. Popularity counted from training interactions therefore ranks positives *below* negatives (AUC 0.24). We removed it from all learned models.
3. **Recency confound.** The item-only regression gives the largest weights to average rating (+0.40), price missing (−0.38) and Amazon rating count (−0.24, fewer ratings → more likely positive). This pattern fits "held-out items are newer", not item quality. Negatives were not restricted to items available at the cutoff time.
4. **Partial case20 coverage.** JEVA profiles exist only for the first 65 (Electronics) and 121 (Books) users in user-id order, because the extraction jobs were still running. These users look similar to the rest (median history 94 vs 97 reviews), but we did not test for bias. With 65 users, a ΔAUC of ±0.04 is within the CI.
5. **Learned-model controls** use one permutation, not 20. The zero-learning controls use 20.
6. **One domain, one product schema.** Electronics only. Seven of 12 product dimensions are mostly "not applicable" for Electronics (see `../analysis-electronics/`), which limits any matched-dimension score.
7. **The leaf variant falls back to a parent category in 32% of cases.**
8. **Small grid for fusion.** α was chosen from {0, 0.1, 0.25, 0.5, 1, 2}; the chosen α was mostly 0.1–0.25.

## Do not claim

- That JEVA / case20 user profiles improve recommendation. No test showed this.
- That the extracted user values are independent evidence about the user. In-domain, they mostly restate the reviewed products.
- That the item-only regression (AUC 0.68–0.72) shows that product features predict preference. It uses future metadata and recency signals.
- That cross-domain review features help Electronics recommendation. The Books test covers 121 users and is not significant. The cross-domain mixed18 profile helps only against random negatives (+0.026 AUC) and not on top of the item model.
- That the absence of signal for JEVA is proven. The 65-user test is underpowered.
- Any result on Books products, NDCG levels as absolute benchmark numbers, or comparisons with published MemoryCD results. The candidate design differs.

## Next tests

1. Restrict negatives to items that existed before each positive, and add an item-recency baseline. This removes the confound in Limitations 2–3.
2. Extract user values only from reviews of *other* domains, or from text with product mentions masked. Then test whether they predict Electronics choices beyond RP.
3. Rerun the JEVA tests when case20 covers all 323 users (power), and report ΔAUC against RP and MiniLM on the same users.

## Reproduce

From the repository root. scikit-learn, scipy, matplotlib and sentence-transformers are not project dependencies.

```bash
E=research/experiments/015-user-product-profiles/artifacts
A=research/experiments/015-user-product-profiles/analysis-profile-signal
S=<scratch>
# 1. MiniLM embeddings (CPU, about 30 min)
uv run --with sentence-transformers python $A/embed.py \
  --reviews $E/clef-case-study-20261208/review-selection/sources/cross_domain_users_sampled.jsonl.gz \
  --products $E/memorycd-products-20261207/sources/Electronics.jsonl.gz --out $S/embeddings.npz
# 2. case20 slim files (slim_case20.py on a lab host) from runs/{electronics,books}-users-split-flash-case20-v1/shard-000/cases.results.jsonl
#    (partial results, copied 2026-12-08 ~22:10 CET)
# 3. mixed18 scores: on a lab host, copy extraction.sqlite to local disk first (NFS random reads are ~1 MB/s), then
python3 $A/export_mixed18.py /tmp/extraction.sqlite $S/mixed18.scores.jsonl.gz
# 4. Analysis (about 5 min)
uv run --with scikit-learn --with scipy --with matplotlib --with pandas python $A/analyze.py \
  --reviews $E/clef-case-study-20261208/review-selection/sources/cross_domain_users_sampled.jsonl.gz \
  --products $E/electronics-flash-benefits12-v1-results/results-slim.jsonl \
  --meta $E/memorycd-products-20261207/sources/Electronics.jsonl.gz \
  --case20-electronics $S/elec.slim.jsonl.gz --case20-books $S/books.slim.jsonl.gz \
  --embeddings $S/embeddings.npz --mixed18 $S/mixed18.scores.jsonl.gz
```

All random draws use fixed seeds (numpy `default_rng(0)` for sampling, 1–2 for the bootstraps).
