# PEMF-CD — paper audit

Paper: Acharyya and Pervin, "Enhancing cross-domain recommendations: Leveraging personality-based transfer learning with probabilistic matrix factorization", Expert Systems With Applications 263 (2025) 125667, doi:10.1016/j.eswa.2024.125667. Local copy: [pemf-cd.pdf](../../references/pemf-cd/pemf-cd.pdf).
Reference code: [Recommender-Systems](../../references/pemf-cd/Recommender-Systems/).
Ticket: [001 — PEMF-CD reproduction](../experiments/001-pemf-cd-reproduction/001-pemf-cd-reproduction.md).

Labels: **[paper]** = stated in the paper; **[code]** = behaviour of the reference notebooks; **[assumption]** = our decision or inference. Audit date: 2026-11-08.

# TL;DR

- **Question.** Do Big Five personality neighbours improve rating prediction in a target domain (Amazon) that has no personality labels? [paper §1]
- **Mechanism.** BERT regressors trained on TripAdvisor reviews with per-user Big Five scores predict scores for Amazon reviews. Cosine similarity on the scores selects neighbours (threshold γ). PEMF adds a penalty that pulls each user latent vector to the similarity-weighted sum of the neighbour vectors (λ_S). [paper §4, Eq. 7–17, Alg. 1]
- **Inputs.** TripAdvisor reviews with per-user Big Five scores (LIWC-derived, range 0–1); Amazon 2019 reviews and 1–5 ratings. [paper §5]
- **Main limitations.**
  - The paper RMSE values cannot be standard RMSE. On a 1–5 scale RMSE ≤ 4, but the paper reports 6.5–21. In 7 of 8 PEMF-CD cells, RMSE = 5.000 × MAE (±0.002). Compare only MAE with the paper, and with caution. [paper Tables 4–8; analysis below]
  - The paper gives no epochs, no stopping rule, no seeds, no validation protocol for the recommender, and no BERT sequence length, learning rate or batch size.
  - The reference code cannot run end to end. It has undefined names, wrong call arguments, and a test set equal to the full table. It evaluates freshly initialised (untrained) factors. It contains the two known issues from the ticket, which are confirmed. The code cannot reproduce any number in the paper.
  - The paper has no MF/PMF result on Amazon (Table 7 has no PMF row), so the step-2 MF baseline has no paper target.

# Explanation

TripAdvisor (source) has review texts and per-user Big Five scores. Amazon Magazine Subscriptions (target) has review texts and ratings, but no personality scores. The pipeline transfers a text→personality regressor from source to target, then uses the predicted personality only to build a user–user similarity matrix for MF.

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
  PEMF --> EV["RMSE / MAE on<br/>Amazon test ratings"]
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
| Filtering, Magazine | Users and items "rated at least ... once" (that is, no filter). Digital Music and Video Games use 5, Fashion uses 2. | [paper §6] |
| Filtering, code | One pass: users with ≥5 reviews, then rating in 1..5, then items with ≥5 reviews. Not iterative k-core, so after the item filter some users can have <5 ratings. Then exact-duplicate rows are dropped. | [code] PREP c5 |
| **Disagreement D1** | Paper ≥1 vs code ≥5/≥5 for Magazine. Neither can be checked against Table 3 counts without the data. | — |
| Text preprocessing | Remove stop words, URLs, hashtags; tokenize; lemmatize. | [paper §6] |
| Text preprocessing, code | NLTK word_tokenize, remove English stop words, TextBlob lemmatize, remove `-.?&!,:;()|` and digits, lowercase. `tweet-preprocessor` options are set but `p.clean` is never called, so URLs and hashtags are **not** removed. | [code] PREP c3, c5 |
| Split | Random 80:20 and 90:10 train:test; 5 repetitions, average reported. No seed. Split unit not stated. | [paper §6.1.4] |
| Split, code | Row sample `df.sample(frac=0.8)` with no seed, after filtering. The test set is the full table (see A10). | [code] PEMF-S c17 |
| Our default | Random split over rating rows, after filtering, fixed seeds, identical across MF / PEMF / shuffled PEMF. | [assumption] |

## Personality transfer (Algorithm 1, §4.2, §6)

| Item | Specification | Source |
|---|---|---|
| Embedding for clustering | Word2Vec on preprocessed text. | [paper §6] |
| Embedding, code | TF-IDF (100 features, BERT-S) or CountVectorizer (1000 features, BERT-R). The vectorizer is **refit separately** on source and target, so the vectors use different vocabularies and the cosine between them has no meaning. | [code] BERT-S c10, BERT-R c12 |
| Clusters | K-means, z = 6, chosen by best silhouette score. | [paper §6, Alg. 1 step 3] |
| Clusters, code | Elbow plot, then `input()` asks for the number of clusters. No silhouette score. | [code] BERT-S c8 |
| Target→cluster | L_z = mean cosine similarity of the target review to all reviews in cluster z; assign to argmax_z L_z. | [paper Alg. 1 steps 4–11] |
| Target→cluster, code | Three variants (c16–c18). The variant that runs last sets `li_total`. Assignment uses `index(min(i))` (c20). For v3 in BERT-S (plain mean cosine), this is **argmin** (the least similar cluster). | [code] BERT-S c16–c20 |
| Model | BERT-base (12 layers, 110M), regression head (pooling + dense with dropout). One model per cluster per trait = 30 models. Train on the source reviews of the cluster; predict the target reviews of the cluster. | [paper §4.2.2, §6] |
| Model, code | simpletransformers `ClassificationModel("bert", "bert-base", num_labels=1, regression=True)`, 1 epoch, CPU. `"bert-base"` is not a valid Hugging Face model ID. BERT-R uses `roberta-base`. | [code] BERT-S c29, c31; BERT-R c32 |
| Targets | All five traits (o, c, e, a, n), real-valued regression. Labels are user-level scores repeated on each of the user's reviews. | [paper §6]; [code] BERT-S c30 |
| Input text | "input the text directly into the model" (§6). Code feeds `processed_text` (stop words removed, lemmatized). | [paper]/[code] — ambiguity D7 |
| Max length, lr, batch, seed | Not stated. simpletransformers defaults apply in code (max_seq_length 128, lr 4e-5, batch 8; values from library defaults, not checked against a pinned version). | [code, library default] |
| Validation | "it is essential to maintain a validation set" — no split, size or metric given. Code has none. Paper reports no personality-prediction error. | [paper §4.2.2]; [code] |
| Per-user profile | Not stated. Code: BERT writes one row per target review with `userId`. PEMF takes the mean per user over the rows (`groupby('userId').mean()`). | [code] BERT-S c31; PEMF-S c17 |
| Our default | Mean of review-level predictions over the user's **training-split** reviews only (ticket step 3). | [assumption] |

## Neighbourhood and similarity (§4.1.1, Eq. 7–11)

| Item | Specification | Source |
|---|---|---|
| SimPers | Cosine similarity of P_u and P_v (Eq. 7). | [paper] |
| Neighbours | N_u = {v : SimPers_uv ≥ γ}, γ ∈ (0,1) (Eq. 8). Threshold, not top-k. The paper does not say whether u ∈ N_u. | [paper] |
| SimRate | Cosine of the rating rows R_u, R_v for v ∈ N_u (Eq. 9). Treatment of missing entries is not stated (zeros implied by the dense matrix). | [paper] |
| S | S_uv = β·SimPers + (1−β)·SimRate for v ∈ N_u, else 0 (Eq. 10). | [paper] |
| Aggregation | U′ = Σ_{v∈N_u} S_uv U_v (Eq. 11): a weighted **sum**. The text says "weighted average". There is no normalisation in any equation. | [paper] — ambiguity D5 |
| Code | `calc_distance` returns cosine **similarity** (checked), but the code uses `1 − calc_distance`, which is cosine **distance**. The binary γ mask is built but not used. The final S is `s_uv >= (s_uv − min)/(max − min)`, which gives a dense 0/1 matrix. γ is not applied, values are not weighted, and rows are not normalised. In PEMF-R, `t_uv = trust_uv_s` overrides the β mix. | [code] PEMF-S c5, c17; PEMF-R c31 |
| Code, S used in training | `pemf(...)` gets `T` (an empty n×n matrix), not `S`, so the neighbour term is zero. | [code] PEMF-S c17 last line |
| Our default | Eq. 7–10 as written; exclude u from N_u; row-normalise S over N_u (follows "weighted average" and the SocialMF convention). Build S from training data only. Keep S fixed during training. | [assumption] |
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

## Evaluation (§6.1.2)

| Item | Specification | Source |
|---|---|---|
| RMSE | √(Σ_{T}(R − R̂)² / \|T\|) over test ratings T (global, not per user). | [paper §6.1.2] |
| MAE | Σ_T \|R − R̂\| / \|T\|. | [paper §6.1.2] |
| RMSE, code | PEMF-S: `sqrt( sum(sqrt(e²)) / sqrt(nnz) )` = √(Σ\|e\| / √N). This is not RMSE and grows with N. PEMF-R: `5*sqrt(MSE)` (×5 comes from SocialMF code that divides ratings by 5; here ratings are not divided). | [code] PEMF-S c4, PEMF-R c4 |
| Factors evaluated, code | PEMF-S evaluates `rmse(Utest, Itest, R_test)` with **new random** factors, not the trained factors. PEMF-R evaluates trained factors on a test matrix with a different user/item index map. | [code] PEMF-S c4; PEMF-R c31 |
| Clipping | No explicit clipping. g bounds predictions to [1,5] by construction. | [paper]; [code] |
| Cold start | Not stated. Code builds separate train and test pivots, so test users/items have no link to the train index. | [paper]; [code] |
| Our default | Standard global RMSE/MAE on held-out ratings. Use trained factors with one shared ID map. Cold-start handling: see Q3. | [assumption] |

## Paper-reported numbers

PEMF-CD (proposed) on Amazon [paper Tables 5–8], and PEMF on TripAdvisor [Table 4]. Ratio = RMSE/MAE.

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

Magazine baselines, 10% / 20% test, RMSE (MAE) [Table 7]: P2MF 10.547 (2.515) / 10.59 (2.488); APAR 18.683 (3.444) / 18.687 (3.446); PTUPCDR 5.112 (3.45) / 5.101 (4.406); CDRIB 11.297 (3.306) / 10.135 (3.289); UniCDR 10.453 (1.985) / 10.778 (2.204); RealHNS 11.050 (5.120) / 10.352 (4.042); NMCDR 10.321 (2.032) / 9.952 (2.165); MAN 12.003 (5.910) / 11.430 (5.456). No PMF/MF row.

Interpretation [assumption]:
- The paper RMSE values are not standard RMSE. With predictions in [1,5], standard RMSE ≤ 4.
- RMSE = 5·MAE fits a `5*sqrt(MSE)` formula (PEMF-R) only when √MSE ≈ MAE, that is, when the absolute errors are almost constant. Nearly untrained factors (predictions ≈ 3, see "Effect of α") can produce this.
- This is a hypothesis, not proven. A constant-3 predictor and a global-mean predictor on the same split can test it cheaply.
- All Magazine baseline RMSE values are also > 4 (minimum 5.101, PTUPCDR 20%), and their RMSE/MAE ratios vary from 1.2 to 5.3. The baseline metrics are therefore also not standard and not comparable.
- "Improvement %" values compare these non-standard numbers. Do not use them as targets.

## Paper-vs-code disagreements

| ID | Topic | Paper | Code |
|---|---|---|---|
| D1 | Magazine filter | users/items ≥1 | users ≥5, items ≥5, one pass (PREP c5) |
| D2 | Clustering embedding | Word2Vec | TF-IDF(100) / Count(1000), refit separately per domain |
| D3 | Number of clusters | 6, silhouette | elbow + manual `input()` |
| D4 | Target→cluster | argmax mean cosine | `min` of the score list; argmin for cosine variant v3 |
| D5 | Similarity | cosine similarity (Eq. 7, 9) | 1 − cosine (distance) |
| D6 | Neighbourhood / S | threshold γ on SimPers; S weighted by Eq. 10 | γ mask unused; S binary from a min-max comparison; `T` (empty) passed instead of S |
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

# Implementation audit

Notebook keys:
- **PEMF-S** = `Personality Enabled MF/PEMF.ipynb` (23 cells). **Canonical** for intent: readme.txt points to it, it uses the Magazine data and the paper symbols (β, γ, λ_S), and it reads the BERT-S output file `magazine_output_final.csv`.
- **PEMF-R** = root `PEMF.ipynb` (40 cells). An older SocialMF-derived exploratory version (Fashion / Video Games / Movies paths). Its only output is a Fashion run: 2,344 users × 44 items, rmse 10.33, mae 1.74.
- **BERT-S** = `Personality Enabled MF/Personality prediction from text using bert.ipynb` (43 cells). Canonical for intent, but in a debug state.
- **BERT-R** = root `Model_bert.ipynb` (35 cells). Older: RoBERTa, only `cons`, writes `magztest.csv`.
- **PREP** = `Personality Enabled MF/Preprocessing.ipynb` (7 cells).

All `execution_count` values are `null` in all five notebooks. Some outputs are saved, but the execution order cannot be recovered from the metadata. "Cell" = 0-based index in file order.

| ID | Requirement | Location | Status | Evidence |
|---|---|---|---|---|
| A1 | **Known issue (a):** personality predictions read with `nrows=100` | PEMF-S c9 (`magazine_output_final.csv`); also BERT-S c37 reads Amazon with `nrows=100`; BERT-R c5 `nrows=10000` | **verified (bug)** | Only the first 100 prediction rows (review-level) are used. All other Amazon users are lost in the inner merge (c11). |
| A2 | **Known issue (b):** userId/itemId/rating overwritten after merge | PEMF-S c13 (same pattern in PEMF-R c20) | **verified (bug)** | `arr['userId'] = az['userId']` and `arr['rating'] = az['rating']` align by index label (here, position). The merge reorders rows by the left table (`df`), so personality rows get the wrong users (synthetic test: user `b`'s personality moved to user `a`). `arr['itemId'] = np.array(az['itemId'])` raises `ValueError` if `len(t) != len(az)`, which is expected with `nrows=100`. In file order, c13 crashes or misassigns. The saved output in c21 must come from another state. One possibility: `arr` still holds TripAdvisor data from c8, which has the same columns. Cell order is not recoverable (A0). |
| A0 | Cell order | all notebooks | unchecked (not recoverable) | `execution_count` cleared. |
| A3 | Merge cardinality | PEMF-S c11 | verified (bug) | The inner merge on `userId` of review-level predictions × review-level ratings is many-to-many. Without the c13 overwrite, ratings are duplicated. `groupby(...).sum()` (c15, c17) then gives ratings > 5. |
| A4 | Filtering §6 | PREP c5 | mismatch (D1) | Thresholds 5/5 vs paper 1. `json` is not imported in PREP (NameError). `value_counts().reset_index()` column names depend on the pandas version (pandas ≥ 2 breaks the renames). |
| A5 | Text cleaning §6 | PREP c3, c5 | mismatch (D10) | No `p.clean`. |
| A6 | Clustering, Alg. 1 step 3 | BERT-S c8, c10–c11 | mismatch (D2, D3) | Separate vectorizer fits; manual k. |
| A7 | Cluster assignment, Alg. 1 steps 4–11 | BERT-S c16–c20 | mismatch (D4) | `min` on similarity for v3. |
| A8 | BERT training/prediction, steps 13–18 | BERT-S c29–c31 | mismatch, does not run (D7, D8) | `z`, `lx` are undefined in iteration 1 (NameError before the `try`). `for j in range(len(s))` with `s = "open"` indexes the characters `'o','p',...` → KeyError → bare `except` prints "error". Invalid model ID. Target = TripAdvisor rows 90–100 (c6). |
| A9 | Per-user aggregation | PEMF-S c17 (`groupby('userId').mean()`) | verified (code), paper silent | Mean over the rows of the merged table. |
| A10 | Train/test split §6.1.4 | PEMF-S c16–c17 | **mismatch (D13)** | `split_data(df_copy, (1−0.8)·10, 1)` slices the 8 **columns** of the long table. Test = all rows, for both 0.8 and 0.9 (synthetic check: 50/50 rows). Train = an unseeded 80% sample, so it is a subset of the test set. |
| A11 | SimPers Eq. 7 | PEMF-S c5, c17 | mismatch (D5) | `1 − cosine`. Checked: `calc_distance` = cosine similarity. |
| A12 | N_u Eq. 8 | PEMF-S c17 | mismatch (D6) | The mask is built from undefined `trust_uv` (NameError) and is not used. |
| A13 | SimRate Eq. 9 | PEMF-S c17 | mismatch (D5) | `1 − cosine` on training rating rows (dense, zeros for missing). Computed for all pairs, not only N_u. |
| A14 | S Eq. 10–11 | PEMF-S c17 | mismatch (D6) | Binary min-max comparison; S is not passed to `pemf` (`T` is passed). |
| A15 | g(x), objective Eq. 15 | PEMF-S c4 `sigmoid`, `costL` | verified | Fixed bounds 1 and 5 equal the paper's min/max for 1–5 ratings. |
| A16 | Gradients Eq. 16–17 | PEMF-S c4 `gradient` | verified, with extra max-normalisation | Matrix form matches. The normalisation is code-only. |
| A17 | Update / lr / epochs | PEMF-S c4 `train` | does not run | `rate` is used before assignment (UnboundLocalError). `k` is read from global scope. 10 steps. |
| A18 | `pemf` call | PEMF-S c17 last line | does not run | 14 positional arguments for 15 parameters (TypeError). Order is shifted: `lambdaU` goes into `alpha`, and so on. `lambda_a` is undefined. |
| A19 | Evaluation Eq. §6.1.2 | PEMF-S c4 `rmse`, `mae` | **mismatch (D11, D12)** | Non-standard RMSE; random untrained factors evaluated. |
| A20 | Hyperparameters Table 9 | PEMF-S c19–c20 | mismatch (D14) | — |
| A21 | Repetitions (5 runs) | PEMF-S c21 (`fold = 1`); PEMF-R c35 (5 runs) | mismatch / partial | No seeds anywhere. |
| A22 | BERT validation | — | missing (D9) | — |

## Leakage checks

| Check | Finding | Status |
|---|---|---|
| Amazon test review texts in personality prediction | BERT-S predicts on all filtered Amazon reviews, before any rating split. Algorithm 1 also uses all of R_target. The per-user mean (PEMF-S c17) uses predictions from reviews that belong to test ratings. | **leak in code and paper protocol** [code, paper]. The ticket forbids it: predict from training-split reviews only. |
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

Status: open unless marked. Each item gives the impact on 001 and a proposed default.

- [ ] **Q1 — Metric comparability (blocking for the report).** Paper RMSE is not standard (RMSE ≈ 5·MAE; values > 4). *Impact:* RMSE cannot be compared with the paper. *Default:* report standard global RMSE and MAE. Compare only MAE with Table 7, and flag it as weak evidence. Add constant-3 and global-mean predictors as sanity rows (this adds rows: Orchestrator decision).
- [ ] **Q2 — Magazine filtering (blocking).** Paper says ≥1; code says ≥5/≥5 (one pass). *Impact:* data size, sparsity and the cold-start share all change. *Default:* after download, compute the user/item/review counts under ≥1, one-pass 5/5, and iterative 5-core. Use the setting that matches Table 3 (11,070 / 1,196 / 28,223). If none matches, use the paper text (≥1) and record the mismatch.
- [ ] **Q3 — Cold-start test ratings (blocking).** Paper and code are silent. With ≥1 filtering, many test users have no training rating. *Impact:* this changes RMSE/MAE, and PEMF can help unseen users only through the neighbour prior. *Default:* evaluate on all test ratings. Unseen users/items keep their initial factors, since no gradient reaches them. Also report the warm-only subset and the cold-start counts. The test set is the same for all variants.
- [ ] **Q4 — S normalisation and self-loops (blocking for PEMF).** Eq. 11 is a sum; the text says "weighted average". *Impact:* with large neighbourhoods, an unnormalised sum makes the penalty target very large, which is unstable. *Default:* row-normalise S over N_u and exclude u. Record this as a deviation from the literal Eq. 11.
- [ ] **Q5 — Stopping and optimiser (blocking).** Paper: no epochs. Code: 10 full-batch steps at α = 1e-4, which leaves the model nearly untrained. *Impact:* Table 9 α with the code optimiser probably gives near-constant predictions. *Default:* implement Eq. 15–17 with full-batch GD + momentum 0.9 (code). Hold out 10% of the training ratings for validation. Early stop on validation RMSE, with a max epoch cap. Tune α on validation with the same budget for MF and PEMF. Record Table 9 α as the starting point.
- [ ] **Q6 — Split ratio, seeds, repetitions (blocking).** *Impact:* protocol and compute. *Default:* 90:10 (the paper's main setting, §7) with the Table 9 90:10 hyperparameters. 5 seeds (0–4) for the split and the init. The same splits for MF, PEMF and shuffled PEMF. 80:20 only if agreed.
- [ ] **Q7 — Shuffled-matrix control definition (blocking).** The ticket says "shuffled user assignments". *Impact:* which information the control removes. *Default:* permute the personality vectors across users, then rebuild S with the same procedure (SimRate unchanged). This removes the personality→user link and keeps the distribution of personality values. Alternative: permute the rows and columns of the final S.
- [ ] **Q8 — Clustering protocol for 001.** Paper: Word2Vec + K-means, z = 6. Code: TF-IDF/Count. *Impact:* the cluster assignment feeds 30 BERT models. Exp 004 studies clustering in depth. *Default:* follow the paper. Use mean Word2Vec vectors trained on source + target **training** texts (one shared vocabulary), z = 6 fixed, and argmax mean cosine. Report the silhouette score but do not re-select z.
- [ ] **Q9 — BERT settings.** The paper does not state max length, lr, batch size, epochs, or input text. *Default:* `bert-base-uncased`, regression with MSE loss, max length 128, lr 4e-5, batch 8, 1 epoch (code / library defaults). Input = `processed_text` as in the code (D7 ambiguity recorded). Use a user-level 10% TripAdvisor validation split, and report the per-trait validation RMSE.
- [ ] **Q10 — Personality aggregation.** *Default:* mean of review-level predictions over the user's training-split reviews. A user with no training review has no personality: N_u = ∅ for that user, and the user is reported in the cold-start count.
- [ ] **Q11 — TripAdvisor source file.** The code needs an author-derived CSV that the repo does not have. *Impact:* blocks step 3. *Default:* the user provides the original dataset. We rebuild the CSV with PREP-equivalent cleaning and document the column mapping.
- [ ] **Q12 — Neighbourhood density.** Positive Big Five vectors give high cosines, so γ = 0.8 may select many neighbours. *Impact:* memory (≈1 GB dense at float64) and the effect of the penalty. *Default:* keep γ from Table 9. Use a float32 or sparse S, and report the distribution of |N_u|. Do not add top-k (it would be a protocol change).

Resolved:
- [x] **Which PEMF notebook is canonical?** PEMF-S (`Personality Enabled MF/PEMF.ipynb`), from readme.txt, the Magazine paths, and the paper notation. PEMF-R is an older SocialMF-based draft. 2026-11-08. *Impact:* the audit uses PEMF-S; PEMF-R is evidence only.
- [x] **Do the two known issues exist?** Yes, both confirmed (A1, A2). Issue (b) misassigns personality or crashes, depending on the row counts. 2026-11-08. *Impact:* do not reuse the merge logic. Join personality to users by ID after aggregation.
