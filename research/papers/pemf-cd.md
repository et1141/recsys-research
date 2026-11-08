# PEMF-CD — paper audit

Paper: Acharyya and Pervin, "Enhancing cross-domain recommendations: Leveraging personality-based transfer learning with probabilistic matrix factorization", Expert Systems With Applications 263 (2025) 125667, doi:10.1016/j.eswa.2024.125667. Local copy: [pemf-cd.pdf](../../references/pemf-cd/pemf-cd.pdf).
Reference code: [Recommender-Systems](../../references/pemf-cd/Recommender-Systems/).
Ticket: [001 — PEMF-CD reproduction](../experiments/001-pemf-cd-reproduction/001-pemf-cd-reproduction.md).

Labels: **[paper]** = stated in the paper; **[code]** = behaviour of the reference notebooks; **[assumption]** = our decision or inference. Audit date: 2026-11-08.

**Scope:** experiment 001 uses only the core idea of this paper (MF + user similarity matrix). The [evaluation protocol](../eval_protocol.md) and the [ticket](../experiments/001-pemf-cd-reproduction/001-pemf-cd-reproduction.md) supersede the defaults and open questions in this note.

Review record: 2026-11-08, independent review, verdict **changes required**. Findings B1–B3 and the non-blocking items are addressed in this revision (re-check pending).

# TL;DR

- **Question.** Do Big Five personality neighbours improve rating prediction in a target domain (Amazon) that has no personality labels? [paper §1]
- **Mechanism.** BERT regressors trained on TripAdvisor reviews with per-user Big Five scores predict scores for Amazon reviews. Cosine similarity on the scores selects neighbours (threshold γ). PEMF adds a penalty that pulls each user latent vector to the similarity-weighted sum of the neighbour vectors (λ_S). [paper §4, Eq. 7–17, Alg. 1]
- **Inputs.** TripAdvisor reviews with per-user Big Five scores (LIWC-derived, range 0–1); Amazon 2019 reviews and 1–5 ratings. [paper §5]
- **Main limitations.**
  - **No paper number is a valid target.**
    - Reported RMSE values are 5.1–24.9. Standard RMSE on a bounded 1–5 scale is at most 4.
    - Several baseline MAE values exceed 4.
    - In 7 of 8 PEMF-CD cells, RMSE = 5.000 × MAE.
    - The cause is unknown (see "Paper-reported numbers"). MAE is descriptive only.
  - The paper gives no epochs, no stopping rule, no seeds, no recommender validation protocol, and no BERT sequence length, learning rate or batch size.
  - The reference code cannot run end to end. It has undefined names, wrong call arguments, a test set equal to the full table, and it evaluates freshly initialised (untrained) factors. Both known issues from the ticket are confirmed. The saved outputs do not come from the current source. The code cannot reproduce any number in the paper.
  - The paper has no MF/PMF result on Amazon (Table 7 has no PMF row).
  - **The paper calls PEMF-CD a recommender, but it evaluates only rating prediction.** It measures RMSE/MAE on observed test ratings. It never ranks items or builds top-N lists, and it reports no ranking metrics. [paper §6.1.2] Probable reason [assumption]: PEMF extends the PMF family (PMF 2008, SocialMF 2010), where RMSE/MAE on explicit ratings was the standard protocol, and the compared baselines (e.g. P2MF) report the same metrics. A low rating error does not imply good top-N recommendation (Cremonesi et al., 2010), so the paper does not show that PEMF-CD is a useful recommender.
- **Consequence for 001.**
  - Report standard RMSE/MAE and ranking metrics, and compare them with sanity baselines, not with the paper.
  - The test of the personality hypothesis is PEMF vs shuffled PEMF. MF is context.

# Explanation

TripAdvisor (source) has review texts and per-user Big Five scores. Amazon Magazine Subscriptions (target) has review texts and ratings, but no personality scores. The pipeline transfers a text→personality regressor from source to target. The predicted personality is used only to build a user–user similarity matrix for MF.

Symbols: n users, m items, k latent dimension; U (n×k), I (m×k); R ratings with indicator 𝕀; P_u ∈ ℝ⁵ = (o, c, e, a, n) personality of user u; SimPers, SimRate, S (n×n); N_u = neighbours of u; g = bounded sigmoid.

```mermaid
flowchart LR
  TA["TripAdvisor reviews<br/>+ per-user Big Five (0..1)"] --> CL["K-means on source<br/>review embeddings (z=6)"]
  AZ["Amazon Magazine reviews<br/>(train split only — ticket)"] --> AS["assign each target review<br/>to most similar cluster"]
  CL --> AS
  AS --> BERT["per cluster × per trait:<br/>BERT-base regressor<br/>train on source, predict target<br/>(6×5 = 30 models)"]
  BERT --> AGG["per-user Amazon personality<br/>(aggregate review predictions)"]
  AGG --> SP["SimPers = cosine(P_u, P_v)<br/>N_u = {v : SimPers ≥ γ}"]
  RT["Amazon train ratings"] --> SR["SimRate = cosine(R_u, R_v), v ∈ N_u"]
  SP --> S["S = β·SimPers + (1−β)·SimRate"]
  SR --> S
  S --> PEMF["PEMF (Eq. 15):<br/>MF + λ_S‖U_u − Σ S_uv U_v‖²"]
  RT --> PEMF
  PEMF --> EV["RMSE / MAE + ranking<br/>on Amazon test ratings"]
```

# Implementation specification

Each line gives the source. "Not stated" means the paper and the code are both silent.

## Data and preprocessing

| Item | Specification | Source |
|---|---|---|
| Source data | TripAdvisor (Roshchina et al. 2015): 32,580 reviews, 1,098 users, 26,386 POIs; Big Five per user in [0,1], from LIWC on the same users' reviews. | [paper §5, Table 3] |
| Source file | `tripadvisor_reviews_with_country.csv` with columns `username`, `taObject`, `rating`, `open`, `cons`, `extra`, `agree`, `neuro`, `processed_text`. This is an author-derived file. No code in the repo creates it. | [code] PEMF-S c8, BERT-S c4 |
| Target data | Amazon 2019 (Ni et al.) Magazine Subscriptions; ratings 1–5. Table 3: 11,070 users, 1,196 items, 28,223 reviews. | [paper §5, Table 3] |
| Target file | `Amazon_Text_Magazine_Subscriptions.json` (JSON lines; `reviewerID`, `asin`, `overall`, `reviewText`). The name differs from the official `Magazine_Subscriptions.json.gz`. | [code] PREP c4–c5 |
| Filtering, Magazine | "For Fashion and Magazine Subscriptions datasets, we take the users and items rated at least twice and once, respectively." Two readings: (R1) Fashion ≥2 and Magazine ≥1 for both users and items; (R2) users ≥2 and items ≥1 for both datasets. Digital Music and Video Games: users ≥5 and items ≥5. | [paper §6] — ambiguity D17 |
| Filtering, code | One pass: users with ≥5 reviews, then rating in 1..5, then items with ≥5 reviews. This is not an iterative k-core, so after the item filter some users can have <5 ratings. | [code] PREP c5 |
| **Disagreement D1** | Paper ≥1 (R1) or users ≥2 / items ≥1 (R2), vs code ≥5/≥5 for Magazine. Not checkable against Table 3 without the data. | — |
| Duplicates, code | `drop_duplicates()` on the five columns `rating, userId, itemId, reviewText, processed_text`. It drops only rows identical in all five. Rows with the same (user, item) but a different rating or text survive. Identical (user, text) on several items also survives; Amazon often copies one review to related product variants [assumption]. | [code] PREP c5 |
| **Dedup rule (ours)** | (1) One row per (user, item). Keep the latest by `unixReviewTime`, and use the first row on ties. (2) Rows with identical (user, normalised text) on different items form a group. Put each group in one split (group-aware split), or keep one row per group (see Q13). (3) Report the counts for (1) and (2) before and after. Counts are unmeasured (no data). | [assumption] |
| Text preprocessing | Remove stop words, URLs, hashtags; tokenize; lemmatize. | [paper §6] |
| Text preprocessing, code | NLTK word_tokenize, remove English stop words, TextBlob lemmatize, remove `-.?&!,:;()|` and digits, lowercase. `tweet-preprocessor` options are set but `p.clean` is never called, so URLs and hashtags are **not** removed. | [code] PREP c3, c5 |
| Split | Random 80:20 and 90:10 train:test; 5 repetitions, average reported. No seed. Split unit not stated. | [paper §6.1.4] |
| Split, code | Row sample `df.sample(frac=0.8)` with no seed, after filtering. The test set is the full table (see A10). | [code] PEMF-S c17 |
| Our default | Filter, then dedup, then a random split over rating rows (group-aware for duplicate texts). Fixed seeds. The splits are identical across all models and baselines. Validation = a fixed 10% of train. | [assumption] |

## Personality transfer (Algorithm 1, §4.2, §6)

| Item | Specification | Source |
|---|---|---|
| Embedding for clustering | Word2Vec on preprocessed text. | [paper §6] |
| Embedding, code | TF-IDF (100 features, BERT-S) or CountVectorizer (1000 features, BERT-R). The vectorizer is **refit separately** on source and target, so the vectors use different vocabularies and the cosine between them has no meaning. | [code] BERT-S c10, BERT-R c12 |
| Clusters | K-means, z = 6, chosen by best silhouette score. | [paper §6, Alg. 1 step 3] |
| Clusters, code | Elbow plot, then `input()` asks for the number of clusters. No silhouette score. | [code] BERT-S c8 |
| Target→cluster | L_z = mean cosine similarity of the target review to all reviews in cluster z; assign to argmax_z L_z. | [paper Alg. 1 steps 4–11] |
| Target→cluster, code | Three variants (c16–c18). The variant that runs last sets `li_total`. Assignment uses `index(min(i))` (c20). For v3 in BERT-S (plain mean cosine), this is **argmin** (the least similar cluster). | [code] BERT-S c16–c20 |
| Model | BERT-base (12 layers, 110M), regression head (pooling + dense with dropout). One model per cluster per trait = 30 models. Train on the source reviews of the cluster; predict the target reviews of the cluster. | [paper §4.2.2, §6, Alg. 1 steps 13–17] |
| "Joint embedding" reading | The paper says "the embedding is done jointly on the text from both domains, while the training ... only on the source domain data". We read this as one shared encoder fine-tuned on source labels only and then applied to target texts. Under this reading, the encoder sees no target text during training (no domain-adaptive pretraining, no target-side loss). | [assumption] |
| Model, code | simpletransformers `ClassificationModel("bert", "bert-base", num_labels=1, regression=True)`, 1 epoch, CPU. `"bert-base"` is not a valid Hugging Face model ID. BERT-R uses `roberta-base`. | [code] BERT-S c29, c31; BERT-R c32 |
| Targets | All five traits (o, c, e, a, n), real-valued regression. Labels are user-level scores repeated on each of the user's reviews. | [paper §6]; [code] BERT-S c30 |
| Input text | Paper: "input the text directly into the model" (§6), after a preprocessing paragraph that removes stop words and lemmatizes. Code: `processed_text` (stop words removed, lemmatized). | [paper]/[code] — ambiguity D18 |
| Input text risk | LIWC, which produced the labels, relies heavily on function words and pronouns. Stop-word removal deletes most of them, so `processed_text` may remove the signal that the labels encode. Raw text is the alternative (see Q9). | [assumption] |
| Max length, lr, batch, seed | Not stated. simpletransformers defaults apply in code (max_seq_length 128, lr 4e-5, batch 8; values from library defaults, not checked against a pinned version). | [code, library default] |
| Validation | "it is essential to maintain a validation set" — no split, size or metric given. Code has none. The paper reports no personality-prediction error. | [paper §4.2.2]; [code] |
| Per-user profile | Not stated. Code: BERT writes one row per target review with `userId`. PEMF takes the mean per user over the rows (`groupby('userId').mean()`). | [code] BERT-S c31; PEMF-S c17 |
| Our default | Mean of review-level predictions over the user's **training-split** reviews only (ticket step 3). | [assumption] |

## Neighbourhood and similarity (§4.1.1, Eq. 7–11)

| Item | Specification | Source |
|---|---|---|
| SimPers | Cosine similarity of P_u and P_v (Eq. 7). | [paper] |
| Neighbours | N_u = {v : SimPers_uv ≥ γ}, γ ∈ (0,1) (Eq. 8). Threshold, not top-k. The paper does not say whether u ∈ N_u. | [paper] |
| SimRate | Cosine of the rating rows R_u, R_v for v ∈ N_u (Eq. 9). Treatment of missing entries is not stated (zeros implied by the dense matrix). | [paper] |
| S | S_uv = β·SimPers + (1−β)·SimRate for v ∈ N_u, else 0 (Eq. 10). | [paper] |
| Aggregation | U′ = Σ_{v∈N_u} S_uv U_v (Eq. 11): a weighted **sum**. The text says "weighted average". There is no normalisation in any equation. | [paper] — ambiguity D16 |
| Code | `calc_distance` returns cosine **similarity** (checked), but the code uses `1 − calc_distance`, which is cosine **distance**. The binary γ mask is built but not used. The final S is `s_uv >= (s_uv − min)/(max − min)`. Since min ≈ 0 and max ≤ 1, the right side is ≥ s_uv, so S is almost all zeros. Only exact-zero or maximum entries become 1, which gives all zeros or a near-identity matrix. A synthetic check (300 users, 3 seeds) gave all zeros. In PEMF-R, `t_uv = trust_uv_s` overrides the β mix. | [code] PEMF-S c5, c17; PEMF-R c31 |
| Code, S used in training | `pemf(...)` gets `T` (an empty n×n matrix), not `S`. With S = 0 the penalty becomes λ_S‖U − 0‖² = λ_S‖U‖², and the gradient term is λ_S·U. So the code's "PEMF" is MF with user L2 strength λ_U + λ_S. It has **no neighbour effect**, but it does have **extra shrinkage**. | [code] PEMF-S c17 last line, c4 `gradient` |
| Empty N_u | Literal Eq. 15 with N_u = ∅ also gives λ_S‖U_u‖² (extra shrinkage). This also applies to our implementation: users without personality and users with no neighbour above γ. Then MF (λ_S = 0) vs PEMF mixes the personality effect with a regularisation effect. See Q14. | [paper]; [assumption] |
| Our default | Eq. 7–10 as written; exclude u from N_u; row-normalise S over N_u (follows "weighted average" and the SocialMF convention). No λ_S term for users with N_u = ∅ (Q14). Build S from training data only. Keep S fixed during training. | [assumption] |
| Density note | Big Five vectors are positive, so cosine similarities are high. For uniform random 5-vectors in [0,1], 49% of pairs have cosine ≥ 0.8. With γ = 0.8, neighbourhoods can be large. A dense 11,070² float64 matrix needs ≈ 0.98 GB. Report neighbourhood sizes. | [assumption; synthetic check] |

## Model, objective and training (§4.1.2, Eq. 12–17)

| Item | Specification | Source |
|---|---|---|
| Prediction | r̂_ui = g(U_u·I_iᵀ), g(x) = r_min + (r_max − r_min)/(1 + e^{−x}), bounded to [1,5]. | [paper Eq. 15 note]; [code] uses fixed 1 and 5 |
| Objective (Eq. 15) | L = ½ Σ_{u,i} 𝕀_ui (R_ui − g(U_u I_iᵀ))² + (λ_U/2) Σ_u ‖U_u‖² + (λ_I/2) Σ_i ‖I_i‖² + (λ_S/2) Σ_u ‖U_u − Σ_{v∈N_u} S_uv U_v‖². All terms are **sums**, not means. λ_U = σ²_R/σ²_U, λ_I = σ²_R/σ²_I, λ_S = σ²_R/σ²_S. | [paper]; [code] `costL` matches |
| Gradient U (Eq. 16) | Σ_i 𝕀 I_i g′(·)(g(·) − R_ui) + λ_U U_u + λ_S(U_u − Σ S_uv U_v) − λ_S Σ_{v: u∈N_v} S_vu (U_v − Σ_w S_vw U_w). | [paper]; [code] matches in matrix form: `λS(U−SU) − λS Sᵀ(U−SU)` |
| Gradient I (Eq. 17) | Σ_u 𝕀 U_u g′(·)(g(·) − R_ui) + λ_I I_i. The paper prints `U_v`; this is a typo for `U_u`. | [paper]; [code] uses U_u |
| Init | "normal noise with zero mean"; σ not stated. Code: N(0, 0.01²) (std 0.01). | [paper]; [code] |
| Update | "gradient descent" over U and I. Code: full-batch GD, momentum 0.9. If max(dU) > 1, dU is divided by max(dU) (max, not max-abs). Same rule for dI. lr × 0.95 per step while lr > 0.001. | [paper]; [code] PEMF-S c4 |
| Epochs / stopping | Not stated in the paper. Code: `steps=10`. The `step>150` break never runs. | [paper]; [code] |
| Magazine hyperparameters (Table 9, PEMF-CD) | 90:10 → α = 0.0001, k = 20, β = 0.8, λ_U = λ_I = 0.02, λ_S = 0.8, γ = 0.8. 80:20 → α = 0.0001, k = 30, β = 0.8, λ_U = λ_I = 0.02, λ_S = 0.3, γ = 0.8. Confirmed on the rendered page. | [paper Table 9] |
| Magazine PMF (Table 9) | 90:10 → α = 0.01, k = 10, λ = 0.01. 80:20 → α = 0.01, k = 20, λ = 0.02. Table 7 has no PMF result. | [paper Table 9] |
| Tuning | "grid search" from "pre-run experiments". No validation set is stated, so tuning was probably on test. | [paper §6.1.1, §6.1.4]; [assumption] |
| Code defaults | c19 grid: α 1e-4, k 40, β 0.5, λ_U 0.02, λ_S 0.5, γ 0.7, split 0.8. c20: 1e-4, 20, 0.5, 0.03, 0.8, 0.8. Neither matches Table 9 Magazine. | [code] PEMF-S c19–c20 |
| Effect of α | With α = 1e-4, 10 steps and the max-normalised gradient, each step moves a parameter by ≤ ~1e-4 (≤ ~1e-3 with momentum). The factors stay near init, so g(U·Iᵀ) ≈ g(0) = 3. | [assumption; from code arithmetic] |
| Models compared in 001 | MF = Eq. 15 with λ_S = 0. PEMF = Eq. 15 with the predicted-personality S. Shuffled PEMF = the same with S rebuilt after permuting personality vectors (several permutation seeds, Q7). **PEMF vs shuffled PEMF tests the personality hypothesis.** MF and the sanity baselines are context. Hyperparameter policy: Q15. | [assumption]; ticket |

## Evaluation (§6.1.2)

| Item | Specification | Source |
|---|---|---|
| RMSE | √(Σ_{T}(R − R̂)² / \|T\|) over test ratings T (global, not per user). | [paper §6.1.2] |
| MAE | Σ_T \|R − R̂\| / \|T\|. | [paper §6.1.2] |
| RMSE, code | PEMF-S: `sqrt( sum(sqrt(e²)) / sqrt(nnz) )` = √(Σ\|e\| / √N) = √(MAE·√N). This is not RMSE and grows with N. PEMF-R: `5*sqrt(MSE)` (the ×5 comes from SocialMF code that divides ratings by 5; here ratings are not divided). | [code] PEMF-S c4, PEMF-R c4 |
| Factors evaluated, code | PEMF-S evaluates `rmse(Utest, Itest, R_test)` with **new random** factors, not the trained factors. PEMF-R evaluates trained factors on a test matrix with a different user/item index map. | [code] PEMF-S c4; PEMF-R c31 |
| Clipping | No explicit clipping. g bounds predictions to [1,5] by construction. | [paper]; [code] |
| Cold start | Not stated. Code builds separate train and test pivots, so test users/items have no link to the train index. | [paper]; [code] |
| Ranking metrics | The paper reports none. **No ranking metric code** (MRR, NDCG, Recall, Precision, HR) exists in the PEMF-CD notebooks (PEMF-S, PEMF-R, BERT-S, BERT-R, PREP). In the whole folder, the only ranking code is a BPR "top-N ranked items" helper in the baseline notebook `DCDCSR_...ipynb` (not reviewed). "MRR" matches elsewhere are substrings of Amazon user IDs. | [paper]; [code] grep 2026-11-08 |
| Our default | Standard global RMSE/MAE on held-out ratings, using trained factors with one shared ID map. Report the all-test and warm-only subsets as co-primary (Q3). Ranking protocol: Q16. Sanity baselines: Q1. | [assumption] |

## Paper-reported numbers

PEMF-CD (proposed) on Amazon [paper Tables 5–8], and PEMF on TripAdvisor [Table 4]. Ratio = RMSE/MAE. Values were re-read from the PDF text and the rendered pages on 2026-11-08.

| Dataset | Test | RMSE | MAE | Ratio | Table |
|---|---|---|---|---|---|
| Magazine | 10% | 9.567 | 1.913 | 5.001 | 7 |
| Magazine | 20% | 9.623 | 1.925 | 4.999 | 7 |
| Music | 10% | 18.879 | 3.175 | 5.946 | 5 |
| Music | 20% | 15.079 | 3.015 | 5.001 | 5 |
| Fashion | 10% | 6.96 | 1.392 | 5.000 | 6 |
| Fashion | 20% | 6.98 | 1.396 | 5.000 | 6 |
| Video Games | 10% | 7.74 | 1.548 | 5.000 | 8 |
| Video Games | 20% | 7.897 | 1.579 | 5.001 | 8 |
| TripAdvisor (PEMF) | 10% | 6.665 | 1.233 | 5.41 | 4 |
| TripAdvisor (PEMF) | 20% | 6.540 | 1.208 | 5.41 | 4 |

Magazine baselines, 10% / 20% test, RMSE (MAE) [Table 7]: P2MF 10.547 (2.515) / 10.59 (2.488); APAR 18.683 (3.444) / 18.687 (3.446); PTUPCDR 5.112 (3.45) / 5.101 (4.406); CDRIB 11.297 (3.306) / 10.135 (3.289); UniCDR 10.453 (1.985) / 10.778 (2.204); RealHNS 11.050 (5.120) / 10.352 (4.042); NMCDR 10.321 (2.032) / 9.952 (2.165); MAN 12.003 (5.910) / 11.430 (5.456). No PMF/MF row. Table 7 RMSE/MAE ratios range from 1.16 (PTUPCDR 20%) to 5.42 (APAR 10%).

Saved code outputs:
- PEMF-S c21: rmse 7.5146, mae 2.8780. Under the PEMF-S formula, N = (rmse²/mae)² = **385.000**, an exact integer. This output was therefore produced by a PEMF-S-style metric on 385 test ratings.
- PEMF-R c35: rmse 10.3326, mae 1.7433, ratio 5.93.

Interpretation [assumption unless marked]:
- **RMSE values are not standard RMSE.** All reported RMSE values are > 4 (5.101–24.912), and standard RMSE with predictions bounded to [1,5] cannot exceed 4.
- **Near-untrained factors do not explain the exact-5 cells.**
  - Predictions ≈ 3 on integer ratings give |e| ∈ {0, 1, 2}.
  - With MAE = 1.913, the minimum √MSE/MAE is 1.011, so 5·√MSE ≥ 9.668. Table 7 reports 9.567 (checked numerically).
  - So "5·√MSE with near-constant predictions" does not fit the Magazine 10% cell.
- **Two formulas may be mixed (unproven).**
  - The exact-5 cells (7 of 8 PEMF-CD cells) look like 5 × an MAE-like quantity.
  - TripAdvisor PEMF (5.41), Music 10% (5.95) and the PEMF-R saved output (5.93) fit 5·√MSE with √MSE/MAE ≈ 1.08–1.19.
  - The data cannot confirm this.
- **Many MAE values are implausible.**
  - MAE > 4: TripAdvisor PMF 4.012/4.025 and PCF 4.985/4.791 (Table 4); Magazine PTUPCDR 4.406 (20%), RealHNS 5.120/4.042, MAN 5.910/5.456 (Table 7); also MAN on Music 7.210/7.123, Fashion 5.984/5.885 and Video Games 5.432/4.304 (Tables 5, 6, 8).
  - These are impossible if predictions are bounded to [1,5]. Baselines with unbounded outputs can exceed 4, but that is implausible for a working model.
- **The PEMF-S saved output also shows a data bug.** Its MAE of 2.878 is > 2, although its evaluated factors are random (predictions ≈ 3). That is possible only if some test "ratings" lie outside 1..5. This supports the summed-duplicate bug (A3).
- **Conclusion.** No paper number (RMSE, MAE or "Improvement %") is a valid target for 001. MAE is descriptive only.

## Paper-vs-code disagreements

| ID | Topic | Paper | Code |
|---|---|---|---|
| D1 | Magazine filter | ≥1 (R1) or users ≥2 / items ≥1 (R2) | users ≥5, items ≥5, one pass (PREP c5) |
| D2 | Clustering embedding | Word2Vec | TF-IDF(100) / Count(1000), refit separately per domain |
| D3 | Number of clusters | 6, silhouette | elbow + manual `input()` |
| D4 | Target→cluster | argmax mean cosine | `min` of the score list; argmin for cosine variant v3 |
| D5 | Similarity | cosine similarity (Eq. 7, 9) | 1 − cosine (distance) |
| D6 | Neighbourhood / S | threshold γ on SimPers; S weighted by Eq. 10 | γ mask unused; S ≈ 0 or near-identity from a min-max comparison; `T` (empty) passed instead of S, so the code adds λ_S‖U‖² shrinkage and no neighbour effect |
| D7 | BERT model | BERT-base, 5 traits × 6 clusters | `"bert-base"` (invalid ID), trait loop over characters; BERT-R: RoBERTa, only `cons` |
| D8 | BERT target texts | Amazon reviews | BERT-S: TripAdvisor rows 90–100 used as "target" (debug state) |
| D9 | Validation | "essential" | none |
| D10 | Text cleaning | URLs/hashtags removed | `p.clean` never called |
| D11 | RMSE | standard (§6.1.2) | √(Σ\|e\|/√N) (PEMF-S) or 5·√MSE (PEMF-R) |
| D12 | Evaluated model | trained PEMF | random `Utest`, `Itest` (PEMF-S) |
| D13 | Train/test | disjoint 80:20 / 90:10 | test = full table (PEMF-S); overlapping drop-by-index (PEMF-R) |
| D14 | Hyperparameters | Table 9 Magazine | c19/c20 values differ (k 40 or 20, β 0.5, λ 0.02/0.03, λ_S 0.5/0.8, γ 0.7/0.8) |
| D15 | Eq. 17 | `U_v` | `U_u` (code is correct; paper typo) |
| D16 | Eq. 11 text | "weighted average" | sum (equation and code) |
| D17 | Filter sentence | "twice and once, respectively": R1 or R2 | — (paper-internal ambiguity) |
| D18 | BERT input text | "input the text directly" after a stop-word-removal paragraph | `processed_text` (stop words removed, lemmatized) |

# Implementation audit

Notebook keys:
- **PEMF-S** = `Personality Enabled MF/PEMF.ipynb` (23 cells). **Canonical** for intent: readme.txt points to it, it uses the Magazine data and the paper symbols (β, γ, λ_S), and it reads the BERT-S output file `magazine_output_final.csv`.
- **PEMF-R** = root `PEMF.ipynb` (40 cells). An older SocialMF-derived exploratory version (Fashion / Video Games / Movies paths).
- **BERT-S** = `Personality Enabled MF/Personality prediction from text using bert.ipynb` (43 cells). Canonical for intent, but in a debug state.
- **BERT-R** = root `Model_bert.ipynb` (35 cells). Older: RoBERTa, only `cons`, writes `magztest.csv`.
- **PREP** = `Personality Enabled MF/Preprocessing.ipynb` (7 cells).

Provenance:
- `Personality Enabled MF/readme.txt` cites the 2022 workshop paper ("Towards Cross Domain Recommendations: A Personality Based Probabilistic Matrix Factorization Approach", WITS 2022), not the 2025 journal paper. The code may predate the published method; for example, the paper describes silhouette selection and Word2Vec, but the code has neither.
- All `execution_count` values are `null` in all five notebooks, so the execution order cannot be recovered. "Cell" = 0-based index in file order.
- **Saved outputs do not come from the current source.**
  - PEMF-R c35 prints `lambdaU:0.03, lambdaV:0.03, lambdaT:0.8` and per-step "mae … rmse …" lines. The current `tgt_pred` resets the lambdas to 0.02, 0.02, 0.1 before the call (c31), and `train` prints `step, e, time`. Also, `sample(df_copy, frac=…)` (`random.sample`) raises TypeError.
  - That run trains on only the first 10% of the item columns (`ru.iloc[:, :int(ru.shape[1]/10)]`; output: 2,344 users × 44 items, Fashion data).
  - The PEMF-S c21 output (385 test ratings, see above) cannot come from the current c17, which raises NameError/TypeError (A12, A18).

| ID | Requirement | Location | Status | Evidence |
|---|---|---|---|---|
| A0 | Cell order | all notebooks | unchecked (not recoverable) | `execution_count` cleared. |
| A1 | **Known issue (a):** personality predictions read with `nrows=100` | PEMF-S c9 (`magazine_output_final.csv`); also BERT-S c37 reads Amazon with `nrows=100`; BERT-R c5 `nrows=10000` | **verified (bug)** | Only the first 100 prediction rows (review-level) are used. All other Amazon users are lost in the inner merge (c11). |
| A2 | **Known issue (b):** userId/itemId/rating overwritten after merge | PEMF-S c13 (same pattern in PEMF-R c20) | **verified (bug)** | `arr['userId'] = az['userId']` and `arr['rating'] = az['rating']` align by index label (here, position). The merge reorders rows by the left table (`df`), so personality rows get the wrong users (synthetic test: user `b`'s personality moved to user `a`). `arr['itemId'] = np.array(az['itemId'])` raises `ValueError` if `len(t) != len(az)`, which is expected with `nrows=100`. In file order, c13 crashes or misassigns. |
| A3 | Merge cardinality | PEMF-S c11 | verified (bug) | The inner merge on `userId` of review-level predictions × review-level ratings is many-to-many. Without the c13 overwrite, ratings are duplicated, and `groupby(...).sum()` (c15, c17) gives ratings > 5. The saved output (MAE 2.878 > 2 with predictions ≈ 3) is consistent with this. |
| A4 | Filtering §6 | PREP c5 | mismatch (D1, D17) | Thresholds 5/5 vs paper 1 (or users 2 / items 1). `json` is not imported in PREP (NameError). `value_counts().reset_index()` column names depend on the pandas version (pandas ≥ 2 breaks the renames). |
| A4b | Duplicates | PREP c5 | gap | Exact-row dedup only; (user, item) and (user, text) duplicates survive (see the dedup rule). |
| A5 | Text cleaning §6 | PREP c3, c5 | mismatch (D10) | No `p.clean`. |
| A6 | Clustering, Alg. 1 step 3 | BERT-S c8, c10–c11 | mismatch (D2, D3) | Separate vectorizer fits; manual k. |
| A7 | Cluster assignment, Alg. 1 steps 4–11 | BERT-S c16–c20 | mismatch (D4) | `min` on similarity for v3. |
| A8 | BERT training/prediction, steps 13–18 | BERT-S c29–c31 | mismatch, does not run (D7, D8) | See the list below this table. |
| A9 | Per-user aggregation | PEMF-S c17 (`groupby('userId').mean()`) | verified (code), paper silent | Mean over the rows of the merged table. |
| A10 | Train/test split §6.1.4 | PEMF-S c16–c17 | **mismatch (D13)** | `split_data(df_copy, (1−0.8)·10, 1)` slices the 8 **columns** of the long table. Test = all rows for both 0.8 and 0.9 (synthetic check: 50/50 rows). Train = an unseeded 80% sample, so it is a subset of the test set. |
| A11 | SimPers Eq. 7 | PEMF-S c5, c17 | mismatch (D5) | `1 − cosine`. Checked: `calc_distance` = cosine similarity. |
| A12 | N_u Eq. 8 | PEMF-S c17 | mismatch (D6) | The mask is built from undefined `trust_uv` (NameError) and is not used. |
| A13 | SimRate Eq. 9 | PEMF-S c17 | mismatch (D5) | `1 − cosine` on training rating rows (dense, zeros for missing). Computed for all pairs, not only N_u. |
| A14 | S Eq. 10–11 | PEMF-S c17 | mismatch (D6) | The min-max comparison gives S ≈ 0 or a near-identity matrix (synthetic: all zeros). S is not passed to `pemf`; the empty `T` is passed, so the λ_S term becomes λ_S‖U‖², which is extra user L2 shrinkage. The code's "PEMF" is MF with λ_U + λ_S on users. |
| A15 | g(x), objective Eq. 15 | PEMF-S c4 `sigmoid`, `costL` | verified | Fixed bounds 1 and 5 equal the paper's min/max for 1–5 ratings. |
| A16 | Gradients Eq. 16–17 | PEMF-S c4 `gradient` | verified, with extra max-normalisation | Matrix form matches. The normalisation is code-only. |
| A17 | Update / lr / epochs | PEMF-S c4 `train` | does not run | `rate` is used before assignment (UnboundLocalError). `k` is read from global scope. 10 steps. |
| A18 | `pemf` call | PEMF-S c17 last line | does not run | 14 positional arguments for 15 parameters (TypeError). Order is shifted: `lambdaU` goes into `alpha`, and so on. `lambda_a` is undefined. |
| A19 | Evaluation §6.1.2 | PEMF-S c4 `rmse`, `mae` | **mismatch (D11, D12)** | Non-standard RMSE; random untrained factors evaluated. |
| A20 | Hyperparameters Table 9 | PEMF-S c19–c20 | mismatch (D14) | — |
| A21 | Repetitions (5 runs) | PEMF-S c21 (`fold = 1`); PEMF-R c35 (5 runs) | mismatch / partial | No seeds anywhere. |
| A22 | BERT validation | — | missing (D9) | — |
| A23 | Ranking metrics | all PEMF-CD notebooks | not present | None found (grep for MRR/NDCG/recall/precision/hit/rank). |

A8 details (BERT-S c29–c31):
- **c31 crashes at once.** `z` and `lx` are undefined in iteration 1, which raises NameError before the `try`.
- **Wrong user IDs.** In later iterations, `t['userId'] = z['userId'][lx:]` uses the **previous** cluster's `z` and `lx`.
- **The trait loop never trains.** With `s = "open"`, `for j in range(len(s))` indexes the characters `'o','p',...`. This raises KeyError, and a bare `except` prints "error".
- **Invalid model ID** (`"bert-base"`).
- **Wrong target texts.** The "target" is TripAdvisor rows 90–100 (c6).
- **Duplicated training rows.** c30 `source_clusters.merge(tr1[['userId', traits]])` merges on `userId` only. It is many-to-many: each source review repeats once per review of the same user.
- **Malformed output.** `target[tr] = target_output` assigns a whole DataFrame to a single column.

## Leakage checks

| Check | Finding | Status |
|---|---|---|
| Amazon test review texts in personality prediction | BERT-S predicts on all filtered Amazon reviews, before any rating split. Algorithm 1 also uses all of R_target. The per-user mean (PEMF-S c17) uses predictions from reviews that belong to test ratings. | **leak in code and paper protocol** [code, paper]. The ticket forbids it: predict from training-split reviews only. |
| Duplicate ratings/texts across splits | PREP keeps (user, item) duplicates and identical (user, text) on several items. A random row split can then put the same rating or the same review text in both train and test. A test review's text then enters personality prediction through its training-split copy. | **leak risk** [code; unmeasured, no data]. Fix: the dedup rule plus a group-aware split (Q13). |
| Test texts in clustering / vectorizer | The target vectorizer is fit on all target texts (c10), including test reviews. Unsupervised, but still exposure. | leak (minor) [code]. Our default: fit on training texts only. |
| S built from test ratings | PEMF-S builds S from `train_set` only (good). `St` is built from test data but not used. Because test = full table (A10), training rows are also test rows. | no S leak, but a **train/test overlap** [code] |
| Split vs filtering order | Filtering runs on the full data before the split, in both paper and code. Standard practice; minor count leakage. | accepted [assumption] |
| Prediction clipping | None besides g ∈ [1,5]. | no issue |
| Hyperparameter tuning on test | The paper states no validation set for the recommender grid search. | probable [assumption]; avoid: tune on a validation split of the training data |
| TripAdvisor BERT validation | Labels are per user. A random review-level split would put the same user in train and validation. | [assumption] split by user |
| Label origin | TripAdvisor scores come from LIWC on the same users' reviews. BERT learns to imitate LIWC, not questionnaire personality. | limitation [paper §5] |

## Data availability (2026-11-08)

A repo-wide search for csv/json/jsonl/gz/parquet/zip/pkl/npy/h5 found **no data**. The only matches are skill template files. `references/` is git-ignored. Missing files that the code reads:
- `tripadvisor_reviews_with_country.csv` (author-derived, with `processed_text` and Big Five columns; no code creates it).
- `Amazon_Text_Magazine_Subscriptions.json` (raw Amazon 2019 Magazine reviews) and its derivative `Amazon_magazine_filtered.csv` (from PREP).
- `magazine_output_final.csv` (BERT-S output), `tripcluster.csv`, `magz_clusters1.csv` (intermediate files).
- Root notebooks also read Fashion / Video Games / Movies files and `Aaamzon_fashion_ru_tf.csv`, `pers_fashion_filtered.csv`. These are not needed for 001.

Not checked [assumption, unverified, from memory]: the official 2019 Magazine_Subscriptions file has about 89.7k reviews and its 5-core has about 2.4k. If so, neither "≥1" nor "≥5" filtering obviously gives the 28,223 reviews in Table 3. Verify after download.

# Open questions

Status: open unless marked. Each item gives the impact on 001, the options, and a recommended default. User-owned decisions stay open until the user answers.

Resolved or partially resolved:
- [x] **Goal of 001 (user, 2026-11-08).** Reproduce PEMF-CD **and** test whether the model learns at all and is useful. Report RMSE/MAE (the paper task) plus ranking metrics, which the paper does not report (e.g. NDCG, Recall, MRR). The user suspects bugs in the authors' metric code, and mentioned MRR. *Finding:* the PEMF-CD notebooks contain no MRR or other ranking-metric code (A23). The authors' RMSE code is non-standard (D11). *Impact:* adds a ranking protocol (Q16).
- [~] **Q1 — Metrics and sanity baselines (partially resolved, user, 2026-11-08).**
  - *Decided:*
    - No paper number is a valid target.
    - RMSE/MAE are reported as standard metrics and compared with sanity baselines on the same splits, not with the paper.
    - Sanity baselines are included; the final report explains each in one sentence.
  - *Open:* the exact baseline list. Candidates:
    - constant 3 = g(0), which shows what an untrained PEMF predicts;
    - global mean;
    - user mean (global-mean fallback for unseen users);
    - item mean (same fallback);
    - user+item bias model;
    - popularity, for ranking.
  - *Recommended default:* constant 3, global mean, user mean, item mean, popularity (ranking). Add the bias model only if cheap.
  - *Impact:* these baselines show whether MF/PEMF learn anything beyond rating marginals.
- [x] **Which PEMF notebook is canonical?** PEMF-S, from readme.txt, the Magazine paths, and the paper notation. PEMF-R is an older SocialMF-based draft. 2026-11-08. *Impact:* the audit uses PEMF-S; PEMF-R is evidence only.
- [x] **Do the two known issues exist?** Yes, both confirmed (A1, A2). Issue (b) misassigns personality or crashes, depending on the row counts. 2026-11-08. *Impact:* do not reuse the merge logic. Join personality to users by ID after aggregation.

Open (need the user's decision):
- [ ] **Q2 — Magazine filtering.**
  - *Options:* (a) ≥1 for users and items (R1); (b) users ≥2, items ≥1 (R2); (c) one-pass 5/5 as in the code; (d) iterative 5-core.
  - *Impact:* data size, sparsity and the cold-start share.
  - *Recommended default:* after download, compute the counts for (a)–(d) and use the option that matches Table 3 (11,070 / 1,196 / 28,223). If none matches, use (a) and record the mismatch.
- [ ] **Q3 — Cold-start test ratings and reporting subsets.** Test users with no training rating have no training review, so they have no personality (Q10) and N_u = ∅. PEMF cannot help them. They get only shrinkage toward U = 0, that is, predictions near g(0) = 3, or g(U·Iᵀ) with a shrunk U.
  - *Options:* (a) evaluate all test ratings; (b) warm-only (user and item seen in train); (c) report both.
  - *Impact:* with ≥1 filtering many users have one rating, so the all-test numbers mostly measure cold-start behaviour.
  - *Recommended default:* (c). The **warm-only subset is co-primary**. Report the counts of cold users, cold items, and warm users without personality neighbours. The test set is the same for all models.
- [ ] **Q4 — S normalisation and self-loops (PEMF).** Eq. 11 is a sum; the text says "weighted average".
  - *Options:* (a) the literal sum; (b) row-normalise S over N_u.
  - *Impact:* with large neighbourhoods, an unnormalised sum makes the penalty target very large, which is unstable.
  - *Recommended default:* (b) and exclude u. Record it as a deviation from the literal Eq. 11.
- [ ] **Q5 — Optimiser and stopping.** The paper gives no epochs. The code runs 10 full-batch steps at α = 1e-4 (nearly untrained), and adds max-normalisation and lr decay that the paper does not mention.
  - *Options:* (a) the code optimiser as is (momentum + max-normalisation + decay); (b) full-batch GD + momentum 0.9 without the code-only max-normalisation and decay; (c) another optimiser (for example Adam), a larger deviation.
  - *Recommended default:* (b), with early stopping on validation RMSE (patience 10 epochs, a max epoch cap). Record the dropped code-only steps as deviations. If (b) diverges, add global gradient-norm clipping and record it.
  - *Impact:* determines whether any model learns. It interacts with Q15.
- [ ] **Q6 — Split ratio, seeds, repetitions.**
  - *Options:* 90:10 only; 90:10 and 80:20; 1 or 5 seeds.
  - *Recommended default:* 90:10 (the paper's main setting, §7), 5 split seeds (0–4), and the init seed = the split seed. The same splits for all models and baselines. Hyperparameters follow Q15, not fixed Table 9 values.
- [ ] **Q7 — Shuffled-matrix control.**
  - *Options:* (a) permute the personality vectors among the users that have personality, then rebuild S with the same procedure (SimRate unchanged); (b) permute the rows and columns of the final S.
  - *Impact:* which information the control removes. Under (a), the SimPers neighbour graph is only relabelled, so the |N_u| distribution is kept.
  - *Recommended default:* (a), with **several permutation seeds** (for example 5 per split seed). Report the mean and spread. Shuffled PEMF uses the hyperparameters selected for PEMF ("keep the other settings unchanged", ticket).
- [ ] **Q8 — Clustering protocol for 001.** Paper: Word2Vec + K-means, z = 6. Code: TF-IDF/Count.
  - *Impact:* the cluster assignment feeds 30 BERT models. Exp 004 studies clustering in depth.
  - *Recommended default:* follow the paper. Use mean Word2Vec vectors trained on source + target **training** texts (one shared vocabulary), z = 6 fixed, and argmax mean cosine. Report the silhouette score but do not re-select z.
- [ ] **Q9 — BERT settings and input text.** The paper does not state max length, lr, batch size, epochs, or input text (D18).
  - *Options for the input:* (a) `processed_text` as in the code; (b) raw review text.
  - *Risk:* stop-word removal deletes function words, which LIWC-derived labels depend on.
  - *Recommended default:* `bert-base-uncased`, regression with MSE loss, max length 128, lr 4e-5, batch 8, 1 epoch (code / library defaults). Input (a) for the reproduction run. Use a user-level 10% TripAdvisor validation split. Report the per-trait validation RMSE for (a), and for (b) if the budget allows.
- [ ] **Q10 — Personality aggregation.** *Recommended default:* the mean of review-level predictions over the user's training-split reviews. A user with no training review has no personality (N_u = ∅, Q14) and is counted in the Q3 subsets.
- [ ] **Q11 — TripAdvisor source file.** The code needs an author-derived CSV that the repo does not have. *Impact:* blocks step 3. *Recommended default:* the user provides the original dataset. We rebuild the CSV with PREP-equivalent cleaning and document the column mapping.
- [ ] **Q12 — Neighbourhood density.** Positive Big Five vectors give high cosines, so γ = 0.8 may select many neighbours. *Impact:* memory (≈1 GB dense at float64) and the effect of the penalty. *Recommended default:* keep γ (tuned per Q15, with 0.8 in the grid). Use a float32 or sparse S, and report the distribution of |N_u|. Do not add top-k (a protocol change).
- [ ] **Q13 — Duplicate handling (B1).**
  - *Options for (user, item) duplicates:* (a1) keep the latest by `unixReviewTime`; (a2) drop all copies.
  - *Options for identical (user, text) on several items:* (b1) group-aware split, so the whole group goes to one split; (b2) keep one row per group.
  - *Impact:* without a rule, the same rating or text can be in both train and test, which breaks the ticket rule on test reviews.
  - *Recommended default:* (a1) + (b1). Report the counts before and after.
- [ ] **Q14 — Users with empty N_u (B2).** Literal Eq. 15 gives these users λ_S‖U_u‖² (extra shrinkage). This is exactly what the reference code does for all users (A14).
  - *Options:* (a) no λ_S term when N_u = ∅; (b) keep the literal term and report it.
  - *Impact:* under (b), MF vs PEMF differs in regularisation as well as in personality.
  - *Recommended default:* (a), and report the count of users with empty N_u. PEMF vs shuffled PEMF stays the primary personality test under both options, because both arms have the same structure.
- [ ] **Q15 — Hyperparameter policy and MF baseline (B3).**
  - *Options:*
    - (a) fixed Table 9 values: PEMF-CD 90:10 (α 1e-4, k 20, β 0.8, λ_U = λ_I 0.02, λ_S 0.8, γ 0.8); MF = the same with λ_S = 0;
    - (b) fixed Table 9 values, with MF = Table 9 PMF (α 0.01, k 10, λ 0.01);
    - (c) an equal tuning budget on the validation split for MF and PEMF, with the Table 9 values inside the grid. Shuffled PEMF uses PEMF's selected values, per the ticket.
  - *Impact:* (a) and (b) probably leave the models under-trained under Q5 (α = 1e-4). In (b), k and λ also differ between MF and PEMF, which confounds the comparison.
  - *Recommended default:* (c). Fixed for all models: g, init std 0.01, the optimiser per Q5. Tuned for MF: α, k, λ_U = λ_I. Tuned for PEMF: the same plus λ_S, β, γ, with the same number of trials as MF plus the extra PEMF axes declared up front. Optional: one run with fixed Table 9 values (a), labelled "paper config".
- [ ] **Q16 — Ranking protocol (new, user-owned).**
  - *Options:*
    - Candidate set: (a) full ranking over all items, excluding the user's training items (cheap: 1,196 items); (b) sampled negatives (for example 99 per positive), which biases the metrics.
    - Relevance: (r1) any test interaction; (r2) test rating ≥ 4; (r3) graded NDCG with gain = rating.
    - Metrics and K: NDCG@K, Recall@K, MRR@K with K ∈ {10, 20}.
    - Users: those with ≥1 training rating and ≥1 relevant test item.
  - *Caveat:* MF/PEMF are trained with squared loss on observed ratings only, with no negatives. Predicted scores may be high for all items, so ranking may be weak, and popularity can beat them. Amazon Magazine ratings are skewed toward 5 [assumption], so (r1) and (r2) may differ little.
  - *Recommended default:* (a) + (r2) as primary, (r1) as secondary; NDCG@10, Recall@10, MRR@10 (also @20); popularity as the ranking sanity baseline; the same users for all models.
