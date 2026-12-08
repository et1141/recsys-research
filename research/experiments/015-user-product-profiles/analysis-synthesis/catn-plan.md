# CATN with LLM-extracted interpretable features: thesis plan

Date: 2026-12-08. Status: plan only. No GPU jobs, no repository edits.
Marks: **[verified]** means read in code or data, or computed by me. **[paper]** means the paper reports it. **[unverified]** means it comes from memory, a search snippet, or an estimate.

## TL;DR

- **Code:** <https://github.com/AkiraZC/CATN> has 2 commits (last 9ff8c62, 2020-12-07), 825 lines, TensorFlow 1.10, Python 3.6, gensim<4, and no license. A mirror is at <https://github.com/WHUIR/CATN>. Three open issues say that it "cannot run". I found no PyTorch port, and RecBole-CDR has no CATN. **Port it to PyTorch 2.6** inside `recsysup`.
- **Critical code findings [verified by reading, not executed]:**
  1. **The auxiliary-review mechanism has no effect.** Auxiliary documents are built only for *non-overlapping* users. Training and evaluation use only overlapping users, so their auxiliary input is all-padding, and its aspect representation is exactly 0. "Full CATN" in the code is therefore CATN-separate plus one extra tanh layer.
  2. The preprocessing `--info` flag is `type=bool` with default True, so the script always exits before it writes the pickle (issue #1).
  3. The stop-word list is `{'english'}`, so no stop words are removed.
  4. The TF-IDF vocabulary is fit on all text, including test reviews. This is a minor leak.
  5. The bias of cold-start users is random and untrained.
  6. The script prints the "best test MSE" next to the test MSE at the best validation epoch. It is unclear which value the paper reports.
- **Leakage:** target item documents and item biases exclude cold-start users' reviews (correct). There is no temporal cutoff: source documents of cold-start users include reviews written after their target ratings.
- **MemoryCD verdict: CATN cannot be trained or evaluated on MemoryCD alone.** In a simulated CATN split, 54% of the cold-start users' Electronics test ratings are on items that no training user reviewed. Only 3.9% are on items with ≥5 reviews, and only 3 Electronics items (0 Books items) pass CATN's ≥30-review filter. Item documents would be empty.
- **MemoryCD can be used as a subset of a larger Amazon-2023 pair.** MemoryCD comes from Amazon Reviews 2023, so its 323 users can be a named case-study subgroup.
- **Recommended order:**
  1. Port CATN and check the port on **Amazon-2018 Movies→CDs**. This needs no LLM.
  2. Run **V5** (`p^T B q`, no neural network).
  3. Run **V0**, a residual explicit head: CATN + `p^T B q`, trained jointly.
  4. Do these on an **Amazon-2023 Home_and_Kitchen→Electronics** pair, where the product-benefit schema applies.
  5. Then run V3, then V2. Run V4 last.
- **Export format:** store raw per-review and per-item distributions, not pre-aggregated profiles. The pipeline aggregates per stage, with a per-user cutoff. The details are in §5.
- **Decisions that need the researcher:** see §7.

## 1. CATN: paper and official code

Sources:
- Paper: <https://arxiv.org/abs/2005.10549>, DOI <https://doi.org/10.1145/3397271.3401169>
- Code: <https://github.com/AkiraZC/CATN>, cloned to `refs/CATN` (outside the repository)
- Issues: <https://github.com/AkiraZC/CATN/issues/1>, <https://github.com/AkiraZC/CATN/issues/3>

### 1.1 Architecture (paper equations; code file `utils/CATN.py`)

| Part | What it does | Code detail [verified] |
|---|---|---|
| Documents | User document = concatenation of the user's reviews in one domain. Item document = concatenation of the item's reviews. Each is cut or padded to 500 tokens. | Concatenation follows dataframe order, then truncation, so only the first reviews of popular items are used. Tokenization is `split(' ')` with no lowercasing or punctuation removal, so many tokens fall outside the vocabulary. |
| Vocabulary and embeddings | Top 20k TF-IDF words with max_df 0.5. GoogleNews word2vec, 300-d. | The vectorizer is fit on **all** reviews, test reviews included. The stop-word list is `{'english'}` (bug). Embeddings are a trainable `tf.Variable`. |
| CNN | n=50 filters, window 3, ReLU. | `conv2d` with the full embedding width. |
| Aspect gate (Eq. 1) | For each aspect m: `g = (W_m c + b) ⊙ σ(W^g_m c + b^g)`, with k=32. | M=5 aspects. Each aspect has its own gate and projection. |
| Aspect attention or memory (Eq. 4–5) | `a_m = Σ_j softmax_j(g_mj^T v_m) g_mj`. The global query vectors are `V_s` and `V_t`, one set per domain. | The user side uses the user-document domain's `V`, and the item side uses the item domain's `V`. CNN, gate and projection parameters are shared between user and item **within one learning flow**. There is a separate parameter set for each flow (`score_way=aux_doubleS`). |
| Auxiliary reviews (Eq. 6–8) | For each (u, i, r), take the review of another, non-overlapping user who rated i with r (else r±1). Concatenate these into `D_u^aux`. Process them with an extra conv layer. Gate with `σ(W[(A−A_aux) ⊕ (A⊙A_aux)])`, then merge with `tanh(W[A ⊕ g⊙A_aux])`. | **The mechanism has no effect** (see TL;DR). `get_documents` assigns auxiliary documents to the non-overlapping users themselves. Overlapping users get zeros with mask 0, so `A_aux=0`. In addition, the match pool can include the row itself. Building the documents is very slow: a pandas filter runs for every row (issue #1 reports 5 days). |
| Global correlation (Eq. 9) | `S = LeakyReLU(V_u^T W V_i)`, M×M. | Independent of the (u,i) pair. `W` is shared with Eq. 10. In the target→source flow, `W` is transposed. |
| Prediction (Eq. 10–12) | `S_ui = A_u^T W A_i`. `r̂ = mean_{p,q}(S_ui ⊙ S) + b_u + b_i`. | `b_i` starts from the item's training mean. `b_u` starts from N(0, 0.1); for cold-start users it is never trained (noise). There is no global mean term. |
| Loss and training | MSE + λ‖Θ‖² (λ=1e-5). Adam, lr 1e-3, batch 256, keep-prob 0.8. | **Bidirectional:** source ratings are predicted from the user's *target* document and source item documents, and target ratings the other way round. The two flows alternate batch by batch, with \|O_s\|/\|O_t\| = \|R_s\|/\|R_t\|. Only overlapping training users' ratings are used. Early stopping: patience 4 on validation MSE, maximum 200 epochs. |

### 1.2 Data and protocol

| Item | Value |
|---|---|
| Data | Amazon 2014 5-core [paper]: Books, Movies_and_TV, CDs_and_Vinyl. Records without review text are removed. Filter: users ≥10 and items ≥30 interactions in each domain. In the code, the target filter is hard-coded to 30. |
| Pairs | Book→Movie (6,074 overlapping users), Movie→Music (2,782), Book→Music (1,705) [paper Table 2]. The domain with more users is the source. |
| Domain sizes | Book: 126,666 users, 63,202 items, 3.49M ratings. Movie: 27,822 users, 12,287 items, 779k ratings. Music: 11,053 users, 7,710 items, 296k ratings [paper Table 1]. |
| Cold start | 50% of overlapping users are cold-start (seed 666); 40% of them are validation and 60% are test, which is 20% and 30% of all overlapping users. Training uses a fraction η ∈ {100, 50, 20, 10, 5}% of the other 50%. At η=5%, Book→Movie trains on 151 overlapping users. |
| Metric | MSE over cold-start users' target ratings (micro average). Hyperparameter search: k ∈ {16,32,64,128}, M ∈ {3,5,7,9}. Reported as the mean of 5 runs. |
| Config mismatch | The preprocessing default ratio is 1.0, but the runner loads `_0.20.pkl` by default. |

**CATN results [paper, MSE]:**

| Pair | η=100% | 50% | 20% | 10% | 5% |
|---|---|---|---|---|---|
| Book→Movie | 1.049 | 1.072 | 1.079 | 1.093 | 1.097 |
| Movie→Music | 1.042 | 1.075 | 1.102 | 1.126 | 1.144 |
| Book→Music | 0.862 | 0.868 | 0.875 | 0.896 | 0.899 |

The best baseline (ANR) is 1.123, 1.122 and 0.895 at η=100% for the three pairs. The paper reports **no global-mean or item-mean baseline**.

**Ablation [paper Table 4]:** the "auxiliary reviews" gain claimed there cannot come from auxiliary reviews in the released code (finding 1).

### 1.3 Reproducibility and leakage issues

| # | Issue | Severity | Fix in our port |
|---|---|---|---|
| 1 | Auxiliary documents are keyed by non-overlapping users, so they have no effect for every user the model trains or evaluates on. | High (claimed component) | Build the auxiliary document **for each overlapping user** from reviews by *other*, non-overlapping users of the same item with the same rating (±1 fallback). Use a seeded sample, exclude the user, and use only stage-visible rows. Also report the "as released" variant (no auxiliary input). |
| 2 | Python 3.6, TF 1.10, gensim<4, `scipy.sparse.csr`. Cannot be installed with the repo's Python 3.12 stack. | High | PyTorch port. Optionally run a forward-equivalence check against TF1 in a Linux conda environment with Python 3.6 (CPU). |
| 3 | The `--info` bool bug stops the pipeline before it writes data. The runner's ratio default does not match. | Medium | Not needed in the port. |
| 4 | The stop-word list is `{'english'}`. There is no lowercasing or punctuation handling before the vocabulary lookup. | Medium | Use real stop words and the same normalizer for the vocabulary and the documents. |
| 5 | Vocabulary and IDF use test text. | Low leak | Fit on stage-visible text only. |
| 6 | Cold-start `b_u` is random noise. | Low | Set `b_u=0` for users not seen in the target domain. |
| 7 | Both test at the best validation epoch and minimum test are printed. | Reporting | Report test at the selected epoch only. |
| 8 | There is no temporal cutoff. Source documents of cold-start users can postdate their target ratings, and item documents include future reviews. | Protocol | Main protocol: as in CATN. Sensitivity variant: per-user cutoff at the user's first target rating (§5). |
| 9 | One fixed cold-start split (seed 666). Test users are few for small pairs. | Statistics | Use ≥3 user splits × ≥3 seeds and a paired bootstrap over test users. |

Item documents correctly exclude cold-start users' target reviews: `train_t` drops cold-start users [verified].

### 1.4 Later papers

- **MuSiC** (<https://arxiv.org/abs/2507.04000>) [verified from its PDF] re-runs CATN on Amazon Movie/Book/Music. It uses a PTUPCDR-style split with β = 20/50/80% test users, users with ≥20 reviews, and RMSE.
  - Book→Movie CATN RMSE: 1.110, 1.128, 1.122. EMCDR: 1.087, 1.122, 1.136. On this pair, CATN does **not** clearly beat EMCDR.
  - Movie→Music CATN RMSE: 1.001, 1.010, 1.039. This is the best baseline there.
  - Book→Music CATN RMSE: 1.003, 1.016, 1.017.
  - The paper does not say whether it used the official code. The Amazon version is unclear.
- **DSAM** (UMUAI 2024, <https://link.springer.com/article/10.1007/s11257-024-09416-y>): CATN is the strongest baseline in some settings, with MAE 0.857 [unverified, search snippet].
- **EviSnap** (<https://arxiv.org/abs/2604.06172>) does not compare with CATN.
- I found no independent reproduction that reaches the paper's MSE. **[Partly verified]** I could not open the ACM full text of the 2022 "two-tier attention" paper.

## 2. Fit with the `recsysup` pipeline

The current pipeline is built around one protocol (`core.PROTOCOL`):
- one domain;
- leave-last-two split;
- BPR training and full-catalogue ranking;
- selection by VALID NDCG@10, where higher is better;
- RecBole `Trainer`.

`docs/decisions/0007` already says: "A non-RecBole model needs a custom fit path in `training/engine.py`". CATN differs on every axis: two domains, a user-level cold-start split, rating MSE, review documents and a non-RecBole model.

**Minimal fit (proposal; this is a major decision, so it needs a decision record):**

| Layer | Change |
|---|---|
| `datasets.py` | `DatasetEntry` gets `protocol="cdr-user-coldstart-v1"` and a source/target pair of raw files plus metadata. `prepare-split` writes `source.tsv` and `target.tsv` (user, item, time, review_id, rating) and `users.json` (train/valid/test user lists for η, split seed). It also writes a manifest with pinned hashes. Review ids get a domain prefix (`src:<line>`, `tgt:<line>`). |
| `core.py` | Make the protocol a per-dataset value. Add `SELECTION_METRIC="mse"` with direction "minimize"; `exp select` currently assumes higher is better. |
| Stages | **Stage 1:** train on training users' ratings in both domains, early-stop on valid users' target MSE. **Stage 2:** add valid users as training overlapping users, refit for a fixed number of epochs, rebuild documents and profiles from those rows, evaluate test users once. This keeps the "TRAIN+VALID" logic. |
| View | New view `cross_domain_documents`. It builds stage-visible user, item and auxiliary token documents and the feature profiles. Cache them by content hash. |
| Model | `recsysup/models/catn.py` (PyTorch). `METHODS["catn"]` with no RecBole base. The extras are `num_aspects`, `latent_dim`, `num_filters`, `window`, `dropout`, `l2`, `aux` (`fixed` or `released`) and `feature_mode` (`none`, `v0`, `v1`, `v2`, `v3`). Add `METHODS["explicit_bilinear"]` for V5. |
| Engine | `fit_rating()`: Adam, alternating source and target batches, early stopping on validation MSE. It keeps the same deadline, non-finite loss and checkpoint-reproduction checks. |
| Tracking | Summary keys `valid/mse`, `test/mse`, `test/rmse`, `test/mae` and `test/mse_user_macro`. Keep the W&B config keys unchanged. |
| Spec | Unchanged: arms × grid × profile (`+shuffle`), plus new profile controls `+random` and `+item_shuffle`. |

The existing feature-table machinery (`profiles/features.py`: window-level `.npz`, stage-train-only aggregation, `unit_dedup`) can be reused for user profiles. It needs an item-side table (§5).

## 3. Data feasibility

### 3.1 MemoryCD (computed from `cross_domain_users_sampled.jsonl.gz`) [verified]

All 323 users have ≥50 reviews in each of the 4 domains, 314,116 reviews in total. The 4 domains share no items.

| Domain | Reviews | Items | Items ≥5 reviews | Items ≥30 | Test ratings on items with ≥1 / ≥5 training reviews* | Global-mean MSE* | Item-mean MSE* |
|---|---|---|---|---|---|---|---|
| Beauty | 76,094 | 33,475 | 3,359 | 37 | 59% / 10.9% | 0.895 | 1.089 |
| Books | 79,874 | 48,054 | 2,215 | **0** | 43% / 1.0% | 0.873 | 1.013 |
| Electronics | 44,268 | 25,441 | 1,348 | **3** | 46% / 3.9% | 0.871 | 1.023 |
| Home | 113,880 | 60,900 | 3,896 | 35 | 50% / 8.7% | 0.757 | 0.889 |

\* Mean of 5 random 50% cold-start user splits. "Training reviews" means reviews by the non-cold users. Script: `scripts/memorycd_coldsplit.py`.

**Verdict:** standalone CATN is **not feasible**. Item documents are empty for most test items, and the CATN split leaves about 161 training, 65 validation and 97 test users. Item-mean prediction is worse than the global mean, which confirms that the item side is too sparse. These users are also atypical: they are heavy reviewers, probably Vine-like [unverified].

**Usable form:** MemoryCD is a subset of Amazon Reviews 2023. Build item documents and the extra overlapping users from the full 2023 category files. Keep MemoryCD users as a reported subgroup. The running Electronics user extraction (44,267 reviews) can then be reused.

### 3.2 Candidate datasets

| Option | Size | Schema fit (benefit features) | LLM cost | Note |
|---|---|---|---|---|
| Amazon 2014 media pairs (paper) | See §1.2 | Poor: durability, ease of use and environmental mostly N/A | — | Download availability of the 2014 files is unverified; the old URLs are dead (`docs/datasets.md`). |
| **Amazon 2018 Movies→CDs 5-core** | Movies_5 ≈3.4M rows, CDs_5 ≈1.4M rows [unverified] | Poor | None needed for the port check | Cheapest CATN-native pair. Use it to validate the port and baselines. |
| Amazon 2018 Books→Movies | Books_5 27.2M rows [verified in the exp-014 docs]. Exceeds lab-PC memory. | Poor | High | We only have a 10% user sample of Books (`books-2018-l2o-v1`). That sample breaks the overlap structure, so it is not usable for cross-domain work. |
| Instruments 2018 (we have it) | 231k rows | Good | — | One domain only, so no CDR pair. |
| **Amazon 2023 Home_and_Kitchen→Electronics** | Full files 67.4M / 43.9M ratings (<https://amazon-reviews-2023.github.io/>) | Good | Bounded by subsampling the overlapping users | Contains the MemoryCD users and domains. Needs streaming preprocessing on the cluster. The overlapping-user count is not yet measured; measure it with a CPU script first. |

### 3.3 LLM extraction cost (one RTX 3090, Clef-Flash 9B) [estimate]

- **Product schema (12 questions):** 0.43 s per item.
- **User schema:** about 25k grouped requests in about 3 h gives 0.43 s per request. Each review has 3 groups (values, demographics, traits_style), so about **1.3 s per review** for all groups.
  - Values only: about **0.43–0.65 s per review**. The groups are not equally heavy [unverified].
  - Books reviews are about 1.5× longer (median 161 words vs 107), so they are slower.
- **Only overlapping users need user features.** CATN trains and evaluates only on overlapping users. Bidirectional training needs features for training users in both domains; cold-start users need only source features.
- **Items need features only if overlapping users rated them.**

| Scenario | User reviews (cap 20 latest per user per domain) | Items | Values-only GPU-h | All-groups GPU-h |
|---|---|---|---|---|
| Movie→Music scale (2,782 overlapping users) | ≈111k | ≈20k | 13–20 + 2.4 | ≈40 |
| Book→Movie scale (6,074) | ≈243k | ≈75k | 29–44 + 9 | ≈90 |
| 2023 Home→Electronics, 5,000 sampled overlapping users | ≈200k | ≈100–150k (unmeasured) | 24–36 + 12–18 | ≈80 |
| V4 (features for non-overlapping neighbours) | 10⁶ or more | — | ≥5 GPU-days | — |

With 2 GPUs, time is about halved. A CATN-scale dataset therefore costs about **1–2 GPU-days** with values-only user features.

## 4. Integration variants (least to most invasive)

**Notation:**
- `p_u ∈ R^{K×F}` is the user source-domain profile.
- `q_i` is the target product profile, built from metadata.
- `φ(p)` = [expected degree, known mass, unknown mass, N/A mass, log(1+evidence)] for each dimension (§5).

| Variant | Change in CATN | Hypothesis | Extra controls | Cost |
|---|---|---|---|---|
| **V5** explicit bilinear (no CATN) | None. Separate model: `r̂ = μ + b_i + φ(p_u)^T B φ(q_i)`. B is diagonal on paired dimensions plus low-rank or L2-regularized full matrix. Trained on training users' target ratings with source profiles. | Explicit features carry cold-start signal beyond item bias. **CATN must beat V5.** | Diagonal B vs full B. Item-only `w^T φ(q_i)` model (separates attractiveness from personalization). | Small. Minutes on CPU. |
| **V0** residual explicit head | Add `φ(p_u)^T B φ(q_i)` to CATN's logit and train jointly. | The features add information that is complementary to the learned aspects. B stays interpretable. | CATN with a free extra bias head of the same size. | Low: about 30 lines. |
| **V1** extra aspect slots | Embed each dimension k into `e_k ⊙ MLP(φ_k)` (latent dim) and append K slots to `A_u` and `A_i`, giving (M+K)×(M+K) `S_ui`. Append K query vectors to `V_s` and `V_t`. | Explicit dimensions take part in the aspect-pair matching, and S shows which explicit pairs matter. | **K extra learned slots without features** (capacity control). | Low to medium. |
| **V4** feature-based auxiliary neighbours | Fix auxiliary reviews (§1.3), then choose auxiliary reviewers by profile similarity among the item's raters, instead of by same rating. | Value-similar users give better auxiliary documents. | Fixed-auxiliary CATN; random-neighbour auxiliary reviews. | **High.** Needs profiles of non-overlapping users (§3.3). Do it last or drop it. |
| **V2** alignment loss | Set M=K. Add a probe from `a_{m,u}` to the distribution of dimension m. The loss is cross-entropy on the known options, weighted by known mass, × α. Apply it on the item side too. | Supervising the aspects regularizes extraction when few users overlap (small η), and gives the aspects names. | Alignment to **shuffled** targets. α=0. | Medium. Can initialize `V` from the features. |
| **V3** interpretable matching | Replace the learned aspects with explicit ones (`A_u := emb(φ(p_u))`, `A_i := emb(φ(q_i))`) and S with a learned K×K matrix B (paired diagonal initialized). Optional: keep the text-CNN gate as a residual. | An interpretable user-value × product-benefit matrix keeps most of CATN's accuracy. This tests the cost of interpretability. | V5 (no text). CATN (no features). | Medium. This is V5 inside CATN's training regime with bidirectional training. |

**Controls for every variant:**
- CATN without features, with the same tuning budget;
- **shuffled user profiles**, permuted within each user partition;
- **item-shuffled** product profiles;
- **random features** with the same shape, drawn per dimension from the empirical mean distribution (Dirichlet);
- user-only and item-only ablations;
- global mean and item bias.

**Statistics:** use ≥3 cold-start user splits × 3 seeds. Report MSE (micro), user-macro MSE and RMSE/MAE, with a paired bootstrap over test users. Report the MemoryCD subgroup separately.

**Recommended first steps:**
1. Port CATN with the fixed auxiliary reviews, plus the "released" mode. Check it on 2018 Movies→CDs. Expect CATN < item-bias MSE, and that the ablation ordering roughly holds. Do not expect the paper's absolute numbers, because the data version differs.
2. Run **V5** on 2023 Home→Electronics. If V5 does not beat item bias and the shuffled controls, the features carry no cold-start signal; stop and fix the extraction before building neural variants.
3. Run **V0**. It is the least invasive change and gives the clearest attribution. B is the same object as in V5 and in the exp015 plan ("learn `p^T B q`").
4. Run **V3**, the main thesis question about interpretability vs accuracy. Then run V2.

V1 adds capacity, so it needs the extra-slot control. Its interpretation is weaker than V0 or V3.

## 5. Feature export format

**Principle:** the extraction exports raw distributions per review and per item, with ids that join to the split files. It does **no** aggregation and **no** split filtering. The training pipeline aggregates per stage, using only stage-visible rows and an optional cutoff. This is already how `profiles/features.py` works.

### 5.1 User review table

Use the existing `features/<name>.npz` format (FORMAT 1), with these additions:
- `review_ids` with a domain prefix (`src:<line>` or `tgt:<line>`). MemoryCD-style `user:Domain:n` ids are also accepted through a mapping file.
- `values [W,F,L]` holds full distributions **including `unknown` and `not_applicable`**. Do not renormalize them away.
- `meta` gains: `side="user"`, `group` (values, demographics, traits_style), model, quantization, backend build, prompt/state hash, and `options_order` (ordinal levels: none < low < moderate < high).
- Time, user, item and rating stay in the split files, joined by review_id.

### 5.2 New product table (`item_features/<name>.npz`)

| Array | Content |
|---|---|
| `item_ids` [I] | `parent_asin` |
| `domain` [I] | Domain of each item |
| `feature_ids` [K] | Feature ids |
| `options` [K,L] | Option ids |
| `values` [I,K,L] | Float32 distributions, NaN padding |
| `status` [I] | `ok`, `no_metadata` or `failed` |
| `input_sha256` [I] | Hash of the exact metadata text sent to the model |
| `meta` | Recipe, model and metadata snapshot sha |

Add windows if descriptions are split.

### 5.3 Pairing config (`configs/features/pairs.toml`)

- Maps user feature ↔ product feature, e.g. `durability` ↔ `offers_durability`.
- Defines the level→score map: none=0, low=1/3, moderate=2/3, high=1.
- Defines special cases: `novelty_discovery` is directional (−1 familiarity … +1 novelty). On the product side it is a degree.

### 5.4 Derived arrays the model consumes

These are built by the pipeline per stage and cached by hash. They are not exported by the extraction. For each user × {source, target} domain, and for each item:

| Array | Shape | Definition |
|---|---|---|
| `dist` | [N,K,L] | Mean distribution over the user's reviews (unit-deduplicated) |
| `degree` | [N,K] | E[score \| known], NaN if no known mass |
| `known_mass`, `unknown_mass`, `na_mass` | [N,K] | Mean masses |
| `evidence` | [N,K] | Σ known mass over reviews (effective count) |
| `n_reviews` | [N] | Number of reviews used |
| `cutoff_time`, `max_used_time` | [N] | Audit of the time cutoff |

Rules:
- Use only stage-visible reviews.
- **Main protocol:** cold-start users use all their source reviews, as in CATN.
- **Temporal variant:** use only source reviews written before the user's first target rating.
- Keep the source-domain user profile separate from the target-domain profile. The target profile exists only for training users.
- Products: the same arrays, with `evidence=1` from metadata. An optional review-based item profile uses training-visible reviews only.
- `φ` = [degree (0 if unknown), known, unknown, N/A, log1p(evidence)].

### 5.5 What extraction must produce now

- Every (review, dimension) answer with the complete distribution.
- Stable review ids that map to the raw file line and domain.
- Per item, the metadata answers and the input hash.
- No pre-averaged profiles.

## 6. Risks

- The benefit schema fits physical products better than media, so the paper's pairs are poor feature testbeds.
- With small η or a small MemoryCD subgroup, expect effects of 1% MSE or less; this needs many splits.
- Product metadata is a current snapshot, not the version at review time.
- The quality of the LLM features is unvalidated (exp015 report: affordability is always unknown, and there are spurious N/A answers).

## 7. Questions for the researcher

1. **Protocol:** extend `recsysup` with a second protocol (`cdr-user-coldstart-v1`, MSE, custom fit path), or keep CATN in a separate module? I recommend extending it, and recording the decision in `docs/decisions/`.
2. **Metric:** CATN's rating MSE, or the ranking metrics planned in exp015? V5 and V0 can report both, but CATN is trained for rating prediction.
3. **Data:** Amazon 2023 Home→Electronics as the main pair, which reuses the MemoryCD extraction? Or 2018 Home→Electronics, which is smaller and matches the port-check data version but has no MemoryCD users?
4. **Auxiliary reviews:** use the fixed auxiliary reviews as "CATN" and report the released behaviour as an ablation?
