# Findings and proposed features

## TL;DR

Test whether JEVA-derived user profiles help predict preferences, including across domains. Use corresponding user and product dimensions, first without learning, then with learned weights or interactions. MemoryCD supplies data; using profiles as LLM memory is outside the present scope. The 12 dimensions below are frozen for exploratory product metadata collection, not a validated measurement scale. No recommendation-quality improvement has been measured in this experiment yet.

Extractor case study (2026-12-08): CLEF-27B, CLEF-Flash-9B and Open-Jev-9B received identical requests (9 products, 12 reviews). The three models mostly disagree on *whether* evidence exists (unknown vs not_applicable vs a degree), not on the degree. No model detects contaminated product metadata or reliably ignores a guest-written review. CLEF-27B is about 10× faster per request than Open-Jev on our stack and does not invent demographics. Flash does. The sentinel score differences come from single clusters, so they do not rank the models. Recommended next step: fix the not_applicable and attribution rules in the schema, then retest on new controls. See [CLEF matched case study](#clef-matched-case-study).

## Proposed dimensions

The dimensions correspond in meaning, but user and product questions must differ. A user profile describes what matters to the person; a product profile describes what the product offers. Scores from product descriptions concern advertised or supported properties, not independently verified performance.

| Dimension | User side | Product side |
| --- | --- | --- |
| Monetary economy | Importance of low purchase or ownership cost | Affordability relative to comparable products |
| Time saving | Importance of saving time or repeated effort | Reduction in task time or repeated work |
| Ease of use | Importance of straightforward setup, learning, and operation | Accessibility and simplicity for the intended audience |
| Effectiveness and reliability | Importance of dependable performance of the main function | Evidence about functional performance and reliability |
| Durability | Importance of continued service and resistance to wear | Construction and properties supporting repeated, long-term use |
| Aesthetics | Importance of visual or artistic qualities | Visual design and artistic value |
| Sensory pleasure | Importance of pleasant sensory experiences or comfort | Relevant tactile, auditory, olfactory, or other sensory benefits |
| Play and entertainment | Importance of enjoyment from the experience itself | Recreational or engaging content and use |
| Novelty and discovery | Preference for new versus familiar experiences | Originality and opportunities for discovery |
| Knowledge and growth | Importance of learning and developing skills | Educational content or opportunities to develop skills |
| Environmental responsibility | Importance of environmental consequences | Supported environmental attributes, repairability, or reuse |
| Prestige and image | Importance of status and self-presentation | Potential for expressing status or a social image |

This is an adaptation inspired by Holbrook, not a validated Holbrook scale. The original typology has eight values: efficiency, excellence, status, esteem, play, aesthetics, ethics, and spirituality. We split some into more concrete dimensions and propose novelty and learning as extensions. Prestige, environmental attributes, and reliability may remain difficult to infer reliably from metadata; assess their coverage and quality before keeping them. [Holbrook typology](https://link.springer.com/article/10.1007/s00766-013-0187-2).

## Question design and sparse profiles

Sparse outputs may reflect conservative questions, aggregation, actual missing information, or genuinely rare preferences. More nonzero answers alone are not evidence of improvement.

Prefer an estimate grounded in the text over an explicit-mention detector. For example: “Based on this review, estimate how important durability is to the author when evaluating this kind of product. Consider complaints, praise, comparisons, and trade-offs; an explicit declaration is not required.” A complaint about early failure can support importance of durability without implying the product is durable.

Separate three concepts:

- **Preference or property degree:** an anchored scale, such as low, moderate, and high.
- **Missing or conflicting evidence:** preserve unknown; do not encode it as zero or as the middle scale level. Not applicable may require a separate category.
- **Model uncertainty:** preserve the distribution over alternatives. It is not automatically a calibrated probability of the person's real preference.

NOUL returns a probability of a yes/no proposition, not the strength of the property. For degree, test anchored Score or ordered Choice alternatives. A categorical distribution can represent uncertainty about color or style; do not force unrelated preference dimensions to sum to 100%. For novelty, retain the direction of preference: preferring familiarity is different from not caring about novelty. The deployed Open-Jev loader's actual output semantics must be checked rather than assumed to match another JEVA backend. [NOUL](https://docs.typesafe.ai/primitives/noul), [Score](https://docs.typesafe.ai/primitives/score).

When aggregating reviews, retain evidence counts and coverage. Averaging absent evidence as zeros can dilute a preference supported by a small number of reviews. Conversely, a high conditional average from one mention is not a well-established global preference. Do not silently replace the existing aggregation before comparison.

## Metadata and evidence quality

Read price, color, dimensions, weight, and material directly when available. Keep these attributes distinct from inferred benefits: price alone is not value for money, color alone is not aesthetic quality, and marketing language is not a reliability test. A user's preferred attribute values require preference evidence; simply purchasing a color does not prove it is their favorite.

The diagnostic sample contains 12 real MemoryCD product records across four domains, with short and long descriptions. One concrete issue: mascara-wand product `B08G1QHY8K` is titled as a disposable 300-piece pack, but its description switches to reusable false eyelashes and environmental claims. This is inconsistent source metadata; confident extraction from the wrong product passage is a failure mode. Keep unknown/conflict handling visible.

## Planned comparisons

1. Rank a fixed candidate set using user-weighted product features: `score(u, i) = sum_k p[u,k] * q[i,k]`. Agree scale normalization and missing-value handling first.
2. Compare with equal feature weights and shuffled user profiles. These controls distinguish generic product attractiveness from useful personalization.
3. Learn feature weights or a regularized interaction matrix: `p[u]^T B q[i]`. Fit and select on training/validation data only; evaluate the fixed choice on held-out data.
4. Later compare or combine explicit profiles with learned aspects, for example in CATN. Replacing its aspects and adding JEVA-defined neighborhood regularization are separate experiments. No improvement is established for either.

CATN has user and item aspect vectors and already incorporates auxiliary reviews from similar users. A natural neighborhood extension would regularize the final user aspect representation toward a JEVA-weighted mean of neighbors within the same encoder/domain flow. User values cannot simply be substituted for product aspects without defining the item-side meaning. [CATN](https://arxiv.org/html/2005.10549).

For cross-domain tests, construct user profiles from permitted source history. Exclude held-out target ratings and reviews, including indirect exposure through item documents or neighbors. MemoryCD's original purpose does not determine our evaluation protocol: splits, candidates, metrics, and temporal availability still need agreement. Metadata may lack historical versions; document this limitation.

## Scale and pilot evidence

The current [MemoryCD dataset card](https://huggingface.co/datasets/WZDavid/MemoryCD) reports 167,870 unique product IDs for 323 users: 33,475 Personal Care, 48,054 Books, 25,441 Electronics, and 60,900 Home. These are source-reported counts, not an independent full-data count. Older local notes describe 481,333 product records from a different release; verify the actual input version before a full run.

At 12, 18, or 30 features, the full reported catalog would require 2,014,440; 3,021,660; or 5,036,100 feature results respectively, before windowing. Results are not necessarily model requests or forward passes: Open-Jev-9B scores candidate alternatives, so question type, options, input length, batch size, and caching affect cost. For a first ranking test, extracting only evaluated products and their candidate negatives may be substantially cheaper; their unique count is not yet established.

The Open-Jev-9B diagnostic completed on one RTX3090 (job20432): nine products, twelve actual dimensions each, 108 valid distributions across four domains. Startup took446seconds; requests took22–81seconds (mean34.36, median26.21). This tiny sample projects roughly66.8GPU-days for all167870products on one card; it does not support a full-catalog completion claim by 2026-12-08 20:00CET. Earlier attempts failed during imports and are retained in the agent state.

Independent review permits exploratory raw extraction, but does not validate feature quality. The inconsistent mascara record fails the intended conflict check: environmental low/moderate mass0.908 versus unknown0.043. Ease-of-use also receives questionable not-applicable predictions for ordinary usable products. Affordability appropriately selects unknown for all nine samples without comparison prices. Preserve these limitations, complete distributions, and unknown/N/A mass; downstream ranking/training is not approved by this diagnostic.

The full Open-Jev catalog jobs were held overnight and did not run then. They were released in the morning and then stopped early, to free the GPU for the CLEF comparison. The primary job stored 35 products with twelve dimensions each; the optional four-dimension job stored no results. No catalog extraction is complete. See [agent state](agent.md) for job IDs and provenance.

## CLEF matched case study

**Question.** Which extractor should we use for product and user profiles: Open-Jev-9B (BF16, torch, candidate scoring), CLEF-27B Q4_K_M, or CLEF-Flash-9B Q4_K_M (both llama.cpp, native decision head)?

**Setup.** All three models received the same 21 requests; only the model selector differs (verified by hash). The product track has 9 products × 12 dimensions = 108 cells. The review track has 12 real MemoryCD reviews × 20 fields = 240 cells: 12 author values, 2 Big Five cue fields, 2 style fields, and 4 quasi-identifiers. A fresh reviewer declared 86 sentinel cells before the CLEF outputs existed. Both CLEF models ran in one RTX 3090 job (Slurm `20480`, exit 0, 21/21 requests each, no errors, no truncation). The job used about 7.4 of the 45 approved GPU-minutes. Analysis: [`analysis/compare_cases.py`](analysis/compare_cases.py) → [`analysis/results/case-comparison.json`](analysis/results/case-comparison.json).

### Results

Sentinel argmax hits. A "detect" sentinel expects a value; an "abstain" sentinel expects `unknown`.

| Sentinels | Open-Jev-9B | CLEF-27B | CLEF-Flash-9B |
| --- | --- | --- | --- |
| Product, all (15) | 8 | **11** | 7 |
| Product without ease_of_use (11) | **8** | 7 | 7 |
| Review values + Big Five cues, all (23) | **18** | 12 | 11 |
| … without review-03, the guest-wife review (9) | 8 | 8 | 8 |
| Review detect (5) | 4 | 5 | 5 |
| Quasi-identifiers, abstain (34) | 34 | 34 | **30** |
| Quasi-identifiers, explicit (14) | 14 | 14 | 14 |

| Run facts | Open-Jev-9B | CLEF-27B | CLEF-Flash-9B |
| --- | --- | --- | --- |
| Seconds per product request | 34.4 | 3.5 | 1.3 |
| Seconds per review request | 50.9 (shared, contended server) | 3.6 | 1.2 |
| Server startup | 446 s | 230 s | 86 s |
| Sampled peak VRAM (24 GiB card) | — | 22.3 GiB | 11.6 GiB |
| Product cells, argmax unknown / N/A (of 108) | 18 / 51 | 20 / 45 | 6 / 69 |
| Review-value cells, argmax unknown / N/A (of 144) | 103 / 12 | 19 / 54 | 15 / 63 |

### Findings, ranked by importance

1. **The models disagree mainly on missingness, not on degree.** Each pair agrees exactly on about 70 of 108 product cells. When two models both give a degree, they are almost always within one level. Open-Jev uses `unknown` for missing review evidence; the CLEF models mostly use `not_applicable`. For ranking, the open question is how to treat missing cells, not which model is used.
2. **Profiles are sparse.** 60–69% of product cells have an argmax of unknown or N/A, for every model. Some of this is a correct lack of evidence. Ranking must handle missing values explicitly (see *Question design*).
3. **No model detects contaminated product metadata.** For the mascara record whose description belongs to another product, all three give a degree for environmental responsibility instead of unknown. For example, Open-Jev puts 0.91 mass on low or moderate. Expect some product profiles to describe the wrong product. This is one case.
4. **No model reliably ignores a guest-written review.** In review-03 the wife wrote the text. Open-Jev abstains on 10 of 14 value cells, CLEF-27B on 4, and Flash on 3. All three give the account holder a "moderate" monetary value taken from the wife's "affordable" remark. User profiles can inherit other people's preferences. This is one case.
5. **Flash invents quasi-identifiers; 27B and Open-Jev do not.** For a retired former network engineer, Flash predicts age 60+ (p = 0.69) and a current technical/IT occupation, which the schema forbids. It does the same on two more reviews. Do not use Flash for demographic fields.
6. **27B's product advantage comes only from ease_of_use.** Open-Jev and Flash label ease of use as not applicable for ordinary usable products, such as a rug, knives, and a sleep cap. 27B gives "moderate" (4/4). This looks like an ambiguous N/A definition in the schema rather than general model quality. The product sentinels were written after this Open-Jev failure was known, so they are biased against Open-Jev.
7. **Speed.** CLEF-27B is about 10× faster per request than our Open-Jev setup, and Flash about 28×. Backend, precision, and batching differ, so this is a property of our stack, not of model size. At 3.5 s per product, one GPU processes about 1,000 products per hour with 27B. The full 167,870-product catalog would take about 6.8 GPU-days with 27B, or 2.4 with Flash.

### Not established

These results do not establish accuracy, calibration, or recommendation gains. The sentinels are few, non-random, and clustered. Probabilities from candidate scoring and from a native decision head are not on the same scale, so differences in confidence or entropy mean nothing. 27B and Flash differ in more than size, and the Open-Jev comparison also changes backend and precision. Agreement between the two CLEF models (192/240 review cells) can reflect the shared model family, not correctness. Big Five cues and demographics are not validated.

### Decision proposal

- **Schema first.** Define `not_applicable` narrowly: the dimension cannot apply to this product type, and a usable product is never N/A for ease of use. Otherwise use `unknown`. Add an attribution rule: text written by or about another person gives `unknown`. Treat unknown and N/A as one "missing" value in ranking. Retest on *new* controls, not only on review-03 and the mascara record, to avoid fitting to known cases (about 5 GPU-minutes per CLEF model).
- **Model.** Use CLEF-27B for both tracks by default. Use Flash for products only if the required item set is too large for 27B. Do not use Flash for demographics. Consider dropping the quasi-identifiers: ranking does not need them, and they add privacy risk.
- **Catalog.** Do not extract a random slice of the catalog. First agree the split and candidate sets, then extract only the evaluated items and their candidate negatives. Any new extraction run needs a new GPU approval.
