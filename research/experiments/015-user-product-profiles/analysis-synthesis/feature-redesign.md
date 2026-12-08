# User–product feature redesign (v2) — diagnosis, proposal, pilot

Status: draft proposal for the researcher. Nothing was run on a GPU. All numbers come from existing outputs (read-only) and local Python.

## TL;DR

1. **The current user questions are sparse because of how they are worded, but the bigger problem is that the profiles hardly differ between users.**
   - In the 11 case20 degree questions, `not_applicable` is the argmax for 56% of cells with Flash and 48% with 27B (200 reviews, 4 domains). `unknown` is the argmax in only 0.6% and 4%. The model uses N/A as its "no evidence" answer, although the instruction forbids this. `none` is never the argmax, so "does not care" and "not mentioned" cannot be told apart.
   - Trait and direction questions are almost always unknown: novelty 76–88%, Big Five cues 94–100%, demographics 91–99%. Style questions are near-constant: `neutral` 88–91%, `mixed` 76–81%.
   - Domains do not share dimensions. Books are N/A for durability, effectiveness, monetary, time saving, sensory and environment in 86–100% of reviews. Electronics, Home and Beauty are N/A for knowledge and entertainment in 63–98%. Few dimensions can carry a signal across domains.
   - Per-user aggregates are flat. The user explains 0.3–17% of the per-review variance. For example, the mean environmental degree mass ranges from 0.27 to 0.30 across 8 Books users. Users differ mostly in which products they review, not in the profile.
2. **v2 has 14 user dimensions, 12 of them paired with a product question.** Its questions ask for an estimate instead of detecting a declaration. Each has five anchored levels, and `unknown` is only for text with no relevant content. v2 removes `not_applicable` on the user side, merges near-duplicates (Aesthetics+Prestige, Effectiveness+Durability, Ease+Time saving), gives every dimension cues for each domain, and adds revealed-behaviour dimensions: price/value weight, expertise, exploration vs familiarity (including brand/author loyalty), criticality, risk caution, usage intensity and usage context. Demographics, Big Five and style move out of the LLM set. Rating leniency, price tier, brand repeat rate and verified share come from data at no cost, and they already vary between users.
3. **Extraction method.** Primary: per-review v2 extraction (JEVA, Clef-Flash), then aggregation with evidence counts and centring within category. Cheap fallback and complement: one request per user and domain over a sample of about 30–40 permitted reviews, for the trait-like dimensions (exploration, expertise, criticality). Cost: about 1–3 GPU-hours for all 323 users.
4. **Pilot:** 80 users × 4 domains × 16 history reviews (5,120 reviews), plus 3 temporally held-out items per user-domain. The pilot compares v1 and v2 on the same reviews: sparsity, over-inference on information-poor sentinels, split-half reliability, between-user variance, cross-domain consistency and held-out ranking AUC against category and popularity baselines. Cost: about 4–4.5 GPU-hours on one RTX 3090.

Draft schemas (pilot only; neither is used by any run): `review-values-v2.draft.json` (case20 format, 14 choice features) and `product-values-v2.draft.json` (product-benefits12 format, 12 questions, six alternatives as the product job requires).

---

## 1. Diagnosis

### 1.1 Data used

| Source | Reviews | Users | Model | Note |
|---|---|---|---|---|
| `user-features-sample2-20261208` (local) | 200 (50 per domain) | many | Flash and 27B, same requests | All 20 case20 fields in one request |
| `electronics-users-split-flash-case20-v1` shard-000, first lines (streamed) | 640 | 4 | Flash | Request groups: values / traits_style / demographics |
| `books-users-split-flash-case20-v1` shard-000, first 2,000 lines (streamed) | 667 | 8 | Flash | Same |
| `cross_domain_users_sampled.jsonl.gz` | 314,116 | 323 | — | Read ~80 reviews in full; lexical and structured statistics |

The partial runs are ordered by user, so their head covers few users. One user provides 482 of 640 Electronics reviews. Use the per-user numbers below as an indication, not as an estimate for the population.

### 1.2 Answer mass of the case20 user questions

Argmax shares in % (`unk` = unknown, `N/A` = not_applicable). `miss` = mean probability mass of unknown + N/A. `deg>.5` = share of reviews whose low+moderate+high mass exceeds 0.5.

| Feature | Flash-200 unk / N/A | miss | deg>.5 | 27B-200 unk / N/A | miss | deg>.5 | Elec-640 N/A | Books-667 N/A |
|---|---|---|---|---|---|---|---|---|
| monetary_economy | 6 / 62 | .55 | .23 | 36 / 21 | .51 | .24 | 65 | 86 |
| time_saving | 0 / 78 | .53 | .14 | 0 / 66 | .55 | .28 | 79 | 89 |
| ease_of_use | 0 / 50 | .41 | .41 | 0 / 40 | .37 | .59 | 23 | 77 |
| effectiveness_reliability | 0 / 32 | .33 | .72 | 0 / 11 | .18 | .96 | 2 | 90 |
| durability | 0 / 58 | .45 | .34 | 8 / 50 | .46 | .42 | 40 | 97 |
| aesthetics | 0 / 23 | .34 | .58 | 0 / 14 | .34 | .52 | 25 | 62 |
| sensory_pleasure | 0 / 58 | .42 | .35 | 0 / 52 | .43 | .46 | 53 | 89 |
| entertainment | 0 / 63 | .41 | .33 | 0 / 66 | .48 | .34 | 85 | 19 |
| knowledge_growth | 0 / 85 | .53 | .13 | 0 / 79 | .60 | .18 | 94 | 40 |
| environmental_responsibility | 2 / 72 | .53 | .10 | 0 / 94 | .82 | .06 | 85 | 94 |
| prestige_image | 0 / 38 | .45 | .12 | 2 / 33 | .53 | .07 | 36 | 69 |
| novelty_discovery (unk) | 76 | .48 | — | 88 | .58 | — | 78 | 49 |
| bigfive_openness_cues (unk) | 96 | .76 | — | 100 | .84 | — | 99 | 86 |
| bigfive_conscientiousness_cues (unk) | 96 | .76 | — | 98 | .82 | — | 95 | 94 |
| author_age / gender / marital / occupation (unk) | 98 / 97 / 96 / 91 | — | — | 99 / 99 / 97 / 98 | — | — | 100 / 99 / 95 / 67 | 99 / 99 / 95 / 85 |
| style_formality / specificity (top) | neutral 88 / mixed 76 | — | — | neutral 69 / mixed 69 | — | — | 87 / concrete 53 | 91 / 81 |

Over the 11 degree questions, the argmax is `low` 19%, `moderate` 15–18%, `high` 9–10%, and `none` 0% for both models. The median review has 5 of 11 dimensions with a degree answer.

Flash's occupation output is not conservative enough. On the partial Electronics run it answers `technical_or_it` in 22% of reviews, and for a reviewer with an IT degree it gives p = 0.94. A degree is not a current occupation under the schema. This matches the case-study finding.

### 1.3 The domain decides which dimensions exist (Flash, sample2, % argmax unknown or N/A)

| Feature | Books | Electronics | Home | Beauty |
|---|---|---|---|---|
| monetary_economy | 90 | 50 | 68 | 62 |
| time_saving | 94 | 80 | 64 | 76 |
| ease_of_use | 92 | 28 | 34 | 44 |
| effectiveness_reliability | 100 | 8 | 16 | 2 |
| durability | 100 | 34 | 34 | 62 |
| aesthetics | 60 | 18 | 0 | 14 |
| sensory_pleasure | 94 | 46 | 58 | 32 |
| entertainment | 12 | 66 | 86 | 88 |
| knowledge_growth | 62 | 90 | 94 | 94 |
| environmental_responsibility | 96 | 56 | 74 | 66 |
| prestige_image | 68 | 22 | 28 | 34 |

27B shows the same pattern. For Books → other-domain transfer, only aesthetics and prestige have usable coverage on both sides. The product side shows the same split: Knowledge and Novelty are N/A for 98% of Electronics products.

### 1.4 User-level profiles are flat (Flash, partial runs)

eta² is the share of the per-review expected-degree variance that the user explains.

| Feature | Books (8 users) | Electronics (3 users ≥ 73 reviews) |
|---|---|---|
| monetary_economy | .034 | .005 |
| durability | .027 | .017 |
| environmental_responsibility | .024 | .011 |
| novelty_discovery | .013 | .014 |
| effectiveness_reliability | .090 | .013 |
| knowledge_growth | .142 | .003 |
| entertainment | .098 | .168 |
| sensory_pleasure | .099 | .160 |
| aesthetics | .085 | .106 |

User means are precise, because each user has 47–482 reviews in these runs. But they differ little, and the largest differences (entertainment, sensory) probably reflect which products a user reviews, not what the user values. Example: an Electronics user who reviews headphones gets high sensory scores. Per-review sparsity is therefore not the main bottleneck. Users have a median of 773 reviews, and at least 50 in every domain. The bottleneck is **between-user signal that is not caused by the product mix**.

### 1.5 Wording that forces "no evidence"

| Pattern | Where | Effect |
|---|---|---|
| `not_applicable` offered for a *person* ("no meaningful interpretation in the stated situation") | all case20 values | The model uses it as the "not mentioned" answer: 48–56% argmax, 86–100% for Books on physical dimensions. |
| Only `none` = "provides evidence this does not matter" as the lowest level | case20 values | Never chosen (0%). The scale has no "seen but unimportant" level, so weak evidence goes to N/A. |
| Score level 0 = "No meaningful evidence that X matters" | mixed18 values | Absence and low preference are merged into the same number, so profiles look sparse and averages are diluted. |
| "Repeated tendency", "explicit", "self-described" required from **one review** | Big Five cues, demographics, novelty ("Do not equate buying one novel product…") | 76–100% unknown by design. A per-review question cannot see repetition. These are user-level constructs. |
| "Insufficient **or conflicting** evidence → unknown" | all | Mixed cues produce unknown instead of a spread-out distribution. |
| Constructs that are missing from the schema | case20 | No expertise, loyalty, criticality, usage context or intensity fields. Reviews contain these cues often (§1.6), so the model has nowhere to put them. |
| Style questions with a broad default class | style_formality, style_specificity | Near-constant (`neutral`, `mixed`). Low information. |

### 1.6 Examples where a human infers a trait that the model leaves unknown or N/A

All examples are real MemoryCD reviews from sample2. Answers are Flash, with 27B in brackets.

1. **Brand loyalty, professional use, risk caution** (`s2-electronics-23`, Electronics). *"This is my second Godox V860II flash. All of my flashes are Godox and I'm very pleased. I was on a shoot and after about 700 shots I noticed my flash was heating up and misfiring… I needed another flash as back up."*
   A reader infers: strongly loyal to the brand, professional or heavy use, high risk caution (buys a backup). Model: novelty_discovery **unknown** 0.45 (27B: familiarity 0.49); monetary **N/A**. No case20 field exists for loyalty, usage or caution.
2. **Lifelong fan, collector, enjoyment** (`s2-books-00`, Books). *"I have been an Astros fan since 1980… I have every Craig Biggio, Jeff Bagwell and Lance Berkman (Killer B's) card every made… I loved this book."*
   A reader infers: familiarity and loyalty, enthusiast, high enjoyment. Model: novelty **unknown** 0.49; entertainment **N/A** 0.33 (27B: high 0.33).
3. **Tried a brand repeatedly, then rejected it; demanding rater** (`s2-personal_care-13`, Beauty). *"This is the fourth product I've tried by this brand & … I've found the entire line a huge disappointment… wont be bothering to try any of their other products."*
   A reader infers: a brand-level evaluator who is willing to explore but demanding, with sensory qualities as a deal-breaker. Model: novelty **unknown** 0.53. No field exists for criticality.
4. **Expertise** (`s2-electronics-30`). *"As someone who is pretty familiar with computers, and has a college degree in information technology, I can figure out any software/hardware quite easily."*
   A reader infers: an expert with high tolerance for setup effort. Model: knowledge_growth **N/A**. The only place for the cue is occupation, which gets `technical_or_it` p = 0.94, and the schema forbids this.
5. **Heavy use** (`s2-home-36`). *"This is my third blender in 4 months… The other two couldn't handle my smoothies."* A reader infers heavy use and high demand on performance. No field exists for intensity.

The model does detect explicit cues. Examples: environmental "high" for *"I use reusable bamboo cotton pads all the time… So much better than a disposable"*, and monetary "high" for "cut the cable" savings. So the extractor is capable. The questions are the limit.

### 1.7 How often cue types appear (regex, 314,116 reviews; lower bounds)

| Cue | Share of reviews |
|---|---|
| scent / texture / feel | 22.9% |
| look / colour / design | 21.1% |
| price / cheap / expensive / value | 17.7% |
| author / novel / series / characters | 13.5% |
| setup / install / instructions | 7.4% |
| my wife / husband / kids… | 6.1% |
| gift / for my … | 5.2% |
| brand / loyal / always buy | 3.6% |
| work / office / professional | 3.5% |
| return / refund | 1.3% |
| Vine / free in exchange | 0.9% (explicit) |

Only **12.5%** of reviews are verified purchases. These users are mostly Vine or early reviewers who receive products free. Price sensitivity from reviews therefore reflects *stated value judgements*, not spending. A related fact: Electronics users' purchases sit at the 40th–58th price percentile (p10–p90), which is narrow.

### 1.8 Structured signals already vary between users (Electronics, all 323 users)

| Signal (from ratings and metadata, no LLM) | p10 | p50 | p90 |
|---|---|---|---|
| Rating leniency (own rating − item average) | −0.15 | +0.23 | +0.55 |
| Brand repeat rate (share of reviews on a brand reviewed ≥ 2×) | 0.16 | 0.32 | 0.55 |
| Verified-purchase share | 0.01 | 0.11 | 0.51 |
| Mean price percentile within category | 0.40 | 0.48 | 0.58 |
| Median review length (words) | 53 | 110 | 214 |

These signals cost nothing, and they cover leniency, loyalty and price tier better than an LLM question would. Use them as features and as baselines.

---

## 2. Proposed v2 feature set

### 2.1 Design rules

1. **Estimate, do not detect.** Base the answer on what the author comments on, how much it moves the verdict, workarounds, comparisons and usage. With weak evidence, give the best estimate with spread-out probabilities. `unknown` means only that the text has no relevant content (or the text is about someone else).
2. **No `not_applicable` for a person.** On the product side, a property that is uncommon for the product type is `none` or `low` (a real degree). `not_applicable` stays in the product file only because `products.py` requires the six alternatives, and it is restricted to unassessable records.
3. **Levels have behavioural anchors:** indifferent / minor / moderate / major / decisive, plus unknown. "Indifferent" requires evidence: the author dismisses the property where it is relevant.
4. **Dimensions apply in all domains.** Each has cues for Books. Electronics-dead dimensions are merged or redefined, for example novelty → exploration, which includes author and series loyalty.
5. **Directions are preserved.** Exploration uses a bipolar scale. Preferring the familiar is not the same as not caring.
6. **Per-user constructs** (traits, loyalty) get a user-level pass (§3) or come from structured data. They do not depend on repetition inside one review.
7. **Deconfound from the product during aggregation**, not in the prompt. Centre per-review scores within leaf category (using all reviews in the category) before averaging per user. Keep evidence counts (number of reviews with degree mass > 0.5).

### 2.2 Dimensions

Expected coverage = the share of reviews where the question should give a non-unknown answer, estimated from §1.2–1.7. Every user has ≥ 50 reviews per domain, so the user-level coverage of every dimension should be close to 100%, except health_sustainability in Books.

| # | id | User question (short) | Product question (short) | Options (user) | Why informative | Exp. coverage per review (B / E / H / Beauty) |
|---|---|---|---|---|---|---|
| 1 | price_value | How much do price and value weigh in the verdict? | Low cost or value for money vs alternatives (prefer metadata price percentile) | indifferent…decisive, unk | Price cues in 18% of reviews; standard segmentation variable | 15 / 50 / 45 / 45 |
| 2 | quality_reliability | How much does working well and lasting matter? (merges effectiveness + durability) | Performance and longevity support | same | Dominant concern in E/H/Beauty; for Books: delivers on its premise | 60 / 95 / 90 / 90 |
| 3 | convenience | How much do ease and saved effort matter? (merges ease + time saving) | Ease of setup, use and maintenance; time saved | same | Within-category correlation of ease and time saving is 0.57; Books: readability | 30 / 70 / 70 / 60 |
| 4 | aesthetics_image | How much do look, style and image matter? (merges aesthetics + prestige) | Visual design, premium image, gift-worthiness | same | Product-side correlation of aesthetics and prestige is 0.87; one of few dimensions covered across domains | 40 / 70 / 90 / 80 |
| 5 | sensory_comfort | How much do scent, feel, sound and comfort matter? | Non-visual sensory benefits and comfort | same | 23% of reviews; key in Beauty and Home | 10 / 50 / 50 / 75 |
| 6 | enjoyment | How much do fun and emotional engagement matter? | Enjoyment and immersion offered | same | Key in Books; links media in Electronics and hobbies in Home | 85 / 35 / 20 / 20 |
| 7 | learning_depth | How much do information and skill matter? | Educational or skill content, room to master | same | Books non-fiction; how-to cues elsewhere | 50 / 15 / 15 / 15 |
| 8 | health_sustainability | How much do health, safety, natural ingredients and environmental impact matter? | Supported health, safety and eco attributes | same | Beauty and Home ingredients, BPA, waste; extends the near-empty v1 environmental dimension | 3 / 15 / 30 / 40 |
| 9 | exploration | Familiar or trusted vs new and unfamiliar (loyalty to brand, author or series) | Novelty or distinctiveness vs conventional choice | strongly_familiar…strongly_novel, unk | Directional; transfers across domains (exploration is a trait); pairs with novelty | 50 / 30 / 30 / 35 |
| 10 | expertise | Domain sophistication of the author | Target sophistication: beginner vs enthusiast or pro | novice…expert, unk | The writing itself is evidence, so coverage is high; strong user×item pairing (experts vs pro products) | 80 / 85 / 75 / 75 |
| 11 | criticality | How demanding or harsh the evaluator is | — (user only) | very_lenient…very_demanding, unk | Calibrates ratings; acts as user bias in CATN and MF; complements leniency from ratings | 90 / 90 / 90 / 90 |
| 12 | risk_caution | Caution about purchase risk (research, compatibility, warranty, returns, backups) | Purchase assurance (specs, warranty, certification, track record) | carefree…very_high, unk | Return and compatibility cues; strongest in Electronics | 10 / 40 / 25 / 25 |
| 13 | usage_intensity | Light vs regular vs heavy vs professional use | Built for heavy or professional use | light…professional, unk | Pairs with quality and expertise; Books: reading volume | 30 / 50 / 50 / 40 |
| 14 | usage_context | Personal, hobby, work, household, for others | — (user only, categorical) | 5 classes + unk | Interpretable segment; **for_others gives a weight to down-weight gift reviews** in aggregation | 40 / 60 / 70 / 60 |

The coverage figures are prior estimates for the pilot to check, not measurements.

**Removed or moved:**

- **Demographics (4):** 91–99% unknown; a privacy risk; not needed for ranking.
- **Big Five cues (2):** unknown on a single review. Replaced by exploration and criticality, which are user-level in aggregate.
- **Style (2):** near-constant. Review length comes from data instead.
- **monetary_economy:** becomes price_value. The product side should use the metadata price percentile.
- **prestige_image:** merged into aesthetics_image.
- **knowledge_growth:** becomes learning_depth, with domain cues.
- **novelty_discovery:** becomes exploration.
- **environmental_responsibility:** becomes health_sustainability.

**Not LLM features (compute from data):** rating leniency, rating variance, brand repeat rate, price-tier percentile, verified share, review length, category breadth (entropy of leaf categories), helpful votes.

### 2.3 Matching and CATN fit

- For ranking, use `score(u,i) = Σ_k w_k · p̃[u,k] · q̃[i,k]`, where p̃ is the user's category-centred expected level (`unknown` excluded and the evidence count kept) and q̃ is the product degree centred within leaf category. For exploration, use the signed user direction × centred product novelty.
- CATN learns K latent aspects per domain from review text. The v2 IDs can serve as **fixed, named aspects**: (a) add them as auxiliary inputs to the aspect-gate, or (b) replace CATN's learned aspect importance with p and its item aspect representation with q. That gives an interpretable transfer across domains, because each dimension has the same meaning in every domain. This is the reason for requirement (b): a dimension must exist in both the source and the target domain.

---

## 3. Extraction methods

Costs assume Clef-Flash on one RTX 3090. Measured: the 12-question values group takes a median of 0.69 s per review (~1.5k tokens). The product takes ~0.43 s. 27B is about 3× slower. Corpus: 314k reviews; 117k with a cap of 100 per user-domain.

| Method | GPU cost (323 users, 4 domains) | Signal | Interpretability | Fit with CATN / matching | Main risks |
|---|---|---|---|---|---|
| **A. Per-review JEVA + aggregation** (current; v2 questions) | 117k × ~0.8 s ≈ **26 GPU-h** (capped); 70 GPU-h for all | Dense after aggregation; product-confounded per review | High: traceable to reviews | Direct: per-review aspect vectors; temporal split is trivial | Salience ≠ importance; needs centring |
| **B. User-level pass over sampled history** (30–40 permitted reviews ≈ 6k tokens per request) | 1,292 user-domains × 1–2 windows × ~3 s ≈ **1–3 GPU-h** | Sees repetition, so it can estimate traits (exploration, expertise, criticality) | Medium: evidence spread over many reviews | User side only; re-run per split cutoff (cheap) | Sampling variance, position and length bias, 8k context, profiles may drift to generic answers |
| C. LLM-written profile → scored or embedded | Generation needs a generative model; CLEF is a decision model | Rich, open | High for humans, but the text is not a measurement | Embedding, not named aspects | Hallucination; not reproducible; hard to validate |
| D. Aspect–sentiment (fixed vocabulary = v2 IDs; per dim: not_mentioned / negative / mixed / positive) | Same as A (4 options, slightly cheaper) | Mention frequency = revealed attention (EFM-style); polarity = item quality | High | Natural: user attention matrix × item quality matrix (Zhang et al. 2014, EFM) | Item-side polarity needs many reviews per item; MemoryCD items have few |
| E. Open-vocabulary aspects + clustering | Generation + embedding | Finds unexpected aspects | Medium after labelling | Weak: clusters change between runs | Unstable; mapping to the product side is hard |
| F. Pairwise comparisons (which user or product has more X) | O(n log n) per dimension; fine for 323 users, too costly for 168k products | Best relative ordering; robust to scale drift | High | Users only | Cost on the product side; better used as a validation gold set |

**Recommendation.**

- **Primary: A with v2 questions.** Aggregate with category centring and evidence counts, down-weight `for_others` reviews, and add the structured features (§1.8). It keeps evidence traceable and permitted-history splits trivial. It also gives the same per-dimension semantics on the user and product sides.
- **Cheap fallback and complement: B.** Use it for exploration, expertise and criticality, and as a fallback if A's user-level variance stays low. It costs about 1–3 GPU-hours for all users.
- Use the mention or polarity variant of D as an analysis view of A, not as a separate run. Mention rate per dimension, centred within category, is the EFM "attention" baseline.
- Use F only to build a small validation set, for example 300 user pairs per dimension judged by 27B or by the researcher.

---

## 4. Pilot plan

**Goal.** Decide whether v2 is (a) less sparse without over-inferring and (b) more informative about users than v1 on the same reviews.

**Sample (real reviews only).**

- 80 users, stratified by total review volume (tertiles) and rating leniency (tertiles), from the 323 users.
- All 4 domains. Every user has ≥ 50 reviews per domain.
- History: the 16 earliest reviews per user-domain → **5,120 reviews**.
- Held-out: the 3 latest items per user-domain (960 positives). Candidate pool per domain: the 240 held-out items of all pilot users plus 500 random catalogue products → about 3,000 products in total.
- Sentinels: 80 reviews (20 per domain), annotated by the researcher **before** any v2 output exists:
  - 30 explicit-cue reviews;
  - 30 indirect-cue reviews like §1.6;
  - 15 information-poor reviews ("Works great, as described"), where all dimensions should be unknown;
  - 5 guest-written or gift reviews.
  
  Pick them from users outside the pilot, so the pilot and the sentinels do not overlap.

**Arms.** v1 (case20 values group) and v2 on the same 5,120 reviews, with Flash. 27B runs v2 only on 600 reviews, as a model-sensitivity check. Product side: product-benefits12-v1 (Electronics already exists) and product-values-v2 on the ~3,000 products. Optional extra arm: user-level pass B (320 requests).

**Budget (one RTX 3090, Clef-Flash, measured rates):**

| Job | Count × time | GPU time |
|---|---|---|
| v2 reviews | 5,120 × ~0.8 s | ~70 min |
| v1 reviews (skip where they already exist in the partial runs) | 5,120 × 0.69 s | ≤ 60 min |
| 27B v2 subset | 600 × ~2.4 s | ~25 min |
| Products v1 + v2 | ~3,000 × 2 × 0.45 s | ~45 min |
| User-level pass B (optional) | 320 × ~3 s | ~16 min |
| Sentinels, server starts (86–230 s each) | — | ~15 min |
| **Total** | | **≈ 4–4.5 GPU-hours** |

**Metrics and predeclared decision rules (per dimension):**

| Question | Metric | Keep a v2 dimension if |
|---|---|---|
| Less sparse? | argmax-unknown share and mean unknown mass per domain; user-level coverage (users with ≥ 5 informative reviews) | user-level coverage ≥ 80% in ≥ 3 domains |
| Over-inference? | false-detect rate on the 15 information-poor sentinels; level agreement on the 60 cue sentinels | false-detect ≤ 15%, and indirect-cue hit rate higher than v1 |
| Stable user signal? | split-half reliability (8 vs 8 reviews, Spearman across users, Spearman–Brown corrected); eta² of user after category centring | corrected ρ ≥ 0.5 and eta² higher than for the matched v1 dimension |
| Redundant? | within-category correlation between dimensions | \|ρ\| < 0.7 with every other dimension |
| Cross-domain? | correlation of each user's profile from domain A with the profile from domain B | reported; no threshold (the hypothesis being tested) |
| Predictive? | AUC / NDCG@10 of held-out positives vs the pool, for `p̃·q̃` | better than shuffled-user and equal-weight controls; report against **category-frequency, popularity and structured-only** baselines |

With 80 users the predictive test has low power. Treat it as a directional go/no-go and use paired bootstrap over users. The main decisions rest on sparsity, sentinels and reliability.

**Before running.** This needs a GPU approval. Before the run, freeze the sentinel annotations, the user sample (seeded) and the decision thresholds.

---

## 5. Limitations and open questions

- The sparsity numbers come from 200 sampled reviews and from partial runs covering 3–8 users. The pattern agrees across sources and both models, but the per-user figures are not population estimates.
- Expected v2 coverage in §2.2 is an informed guess, not a measurement. Estimative wording will reduce unknowns, and it can also produce confident noise. The information-poor sentinels and the split-half reliability check are there to detect this.
- Merging dimensions (quality+durability, aesthetics+prestige, ease+time, eco+health) trades nuance for coverage. The pilot's redundancy check on v1 can show whether a split is worth keeping.
- The existing complete mixed18 MemoryCD extraction (ISS-003, 321k windows) was not analysed here. It is a free extra v1 comparator for expertise and the values.
- Is a "relative to a typical buyer" scale (below / typical / above) better than absolute anchors? An optional A/B variant in the pilot could test this. A risk: "typical" could become the new default answer.
- With 87.5% unverified (largely free) products, price_value measures stated value judgements, not spending behaviour.
