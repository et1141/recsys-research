# Feature set proposal for exp015 (v2, for decision)

TL;DR: Extract about 30 matched user ↔ product dimensions and a few user-only signals. Use 8 core dimensions in the first ranking test; add the others after per-feature checks. There is no fixed count limit: extract fine-grained dimensions and merge correlated ones downstream. Before extraction, fix three things: the answer scale, the attribution rule, and the N/A definition. Any ranking gain must beat an "echo" control (user profile = mean product vector of the user's history) and a category-popularity baseline. Nothing is frozen until the researcher decides on the open questions at the end.

Inputs: researcher proposal (`extracted_features`, 14 features from `mixed18`), `product-benefits12-v1`, `product-additional4-v1`, `noul30`, three independent reviews (recommender fit, measurement validity, literature), and sample-2 data (200 random products, 200 random reviews).

## Shared rules

- **Formal basis.** `score(u, i) = Σ_k p[u,k] · q[i,k]` is the multi-attitude model (Fishbein; Wilkie & Pessemier 1973). Older marketing work found importance weights add little over equal weights, so the equal-weight control tests a known question.
- **Levels.** Label each dimension as an attribute, a benefit, or a value (means-end chain, Gutman 1982). Value-level dimensions are the best candidates for cross-domain transfer; attribute-level ones are tied to a domain.
- **User scale.** none / low / moderate / high + unknown. No not_applicable on the user side, because a value cannot be inapplicable to a person, and unknown vs N/A was the main source of model disagreement. Do not use the 0–4 score without unknown: its anchor 0 = "no meaningful evidence" mixes missing evidence with low importance.
- **Product scale.** none / low / moderate / high + unknown + not_applicable. N/A means the property is logically impossible for this product type; a usable product is never N/A for ease of use.
- **Directional dimensions** (novelty vs familiarity, scent strength, book tone) are centred to −1…1 before the dot product. Otherwise one pole can never add score.
- **Attribution rule** (all user questions). Evidence about a recipient, household member, guest writer, or fictional character is unknown for the author.
- **Evidence rule.** A complaint can show importance, but product performance alone is not a preference. "Good value" or "works great" alone gives at most low.
- **Aggregation.** Per user and dimension, keep an evidence count n (reviews with P(unknown) < 0.5). Use the conditional mean shrunk toward the domain prior: (Σ + k·prior) / (n + k). Missing values are a mask, not 0.
- **Use deterministic metadata where possible**: price percentile within the leaf category, product type tags, book "Reading age", series membership.

## A. Matched dimensions (user values ↔ product offers)

Verdict: **core** = first ranking test; **extract** = extract now, enter ranking after checks; **fix** = definition change needed first.

| # | Dimension | Level | User: how much the author values … | Product: how much it offers … | Verdict | Notes / merged from |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Play / entertainment | value | enjoyment of the activity itself | engaging, recreational use | core, fix | `values_play`, `entertainment`. "Enjoyed the novel" is satisfaction, not a value |
| 2 | Aesthetics (visual) | value | appearance, style, design | visual design | core | `values_aesthetics`, `aesthetics`. Colour alone is not design (Almquist split visual vs sensory) |
| 3 | Sensory (non-visual) | benefit | taste, smell, texture, touch, sound | sensory benefits, comfort | core | `values_sensory_experience`, `sensory_pleasure`, `physical_comfort`. Mask in Books (flat) |
| 4 | Dependability | attribute | long life, no failure | durability and reliability evidence | core, fix | `values_durability`, `durability`, `reliability`. Garvin separates these; reviews rarely do |
| 5 | Performance / effectiveness | benefit | high standards for the main function | functional performance | extract, fix | Separate from 4. Expect a ceiling effect; enter only if users differ |
| 6 | Price sensitivity | benefit | low cost drives choices | **price percentile within leaf category** (not LLM) | core, fix | Free or supplied product gives unknown; price covers 57% of products |
| 7 | Ease of use | benefit | simple setup and handling | simplicity for the intended user | core, fix | Never N/A for a usable product; merge with 8 if r > 0.7 |
| 8 | Time saving | benefit | saving time or repeated effort | reduction of task time | core | r = 0.73 with 7 on Flash products; extract both, merge downstream |
| 9 | Knowledge / growth | value | learning, skill development | educational content | core | Strong in Books; partly fiction vs non-fiction proxy |
| 10 | Novelty ↔ familiarity | value | prefers new vs familiar | new vs established (series, sequel, known brand) | extract, fix | Directional, centred. 73% domain-explained on Flash; innovativeness is domain-specific |
| 11 | Brand / author / series loyalty | value | sticks to known brands or authors | established brand, series | extract | Was one pole of `familiar_trusted`; ~10% of reviews |
| 12 | Ethics / sustainability | value | environmental and ethical impact | eco, fair-trade, animal-free claims | extract | `values_environmental_concern`, `environmental_responsibility`, `ethical_production`. Very sparse (<3%) |
| 13 | Prestige / image | value | status, self-presentation | premium tier (price or brand) | extract | Sparse; correlates with aesthetics |
| 14 | Self-appearance | value | looking attractive or young | improves appearance | extract (new) | Almquist; Personal Care |
| 15 | Wellness / health | value | health, well-being | health benefits | extract (new) | Almquist; Personal Care, Home |
| 16 | Safety / risk reduction | benefit | safety, reduced worry | protective, low-risk claims | extract | `safety_protection` + Almquist "reduces anxiety". "Dishwasher safe" is not safety |
| 17 | Social / belonging | value | sharing, connecting, family use | social or shared use | extract (new) | Sheth social value |
| 18 | Emotional effect / escapism | value | mood, comfort, escape | emotional or immersive effect | extract (new) | noul30 `emotional_effect`; Almquist therapeutic |
| 19 | Nostalgia | value | nostalgia, past experiences | nostalgic or retro appeal | extract (new) | Almquist; Books, Home |
| 20 | Portability / on-the-move use | attribute | using things while travelling or away | portable, light, compact | extract | `portability`, includes user-side travel use (replaces `lifestyle_travel_frequency`) |
| 21 | Space efficiency / organisation | attribute | saving space, order | compact, organising | extract | `space_saving`, `organization`; mostly Home |
| 22 | Versatility | benefit | multi-purpose items | several uses | extract | Weak user variance expected |
| 23 | Customisability | attribute | adjusting, personalising | adjustable, configurable | extract | User side weak |
| 24 | Serviceability / support | attribute | support, warranty, repairs | support, warranty claims | extract (new) | Garvin; noul30 `support_recourse` |
| 25 | Conformance / fit | attribute | "as described", correct size and fit | accurate sizing and description | extract (new) | Garvin; common in Amazon reviews |
| 26 | Technical expertise ↔ target skill | user trait ↔ attribute | demonstrated domain expertise | beginner vs advanced product | extract (re-added) | `expertise_technical_knowledge` from mixed18 |
| 27 | Scent preference (directional) | attribute | none / light / strong | scent strength from metadata | extract (new) | ~30% of Personal Care reviews |
| 28 | Book tone (directional) | attribute | prefers dark vs uplifting | tone of the book | extract (new) | Books only; product side strong |
| 29 | Skin / hair type | user trait ↔ attribute | self-reported type | "Skin Type" field | extract (new) | Personal Care; explicit self-report only |

Dropped as a matched value: `compatibility`. It is a constraint from devices the user owns; use item–item or device tags instead.

## B. User context with a product counterpart (explicit evidence only)

| Feature | User side | Product side | Verdict |
| --- | --- | --- | --- |
| Physical activity | stated activity level; owning equipment is not evidence | intended for sport, outdoor, active use | extract |
| Parenthood | stated own children; grandchildren and recipients do not count | intended for children or family | extract |
| Age at writing | explicit self-report only (not "now": the input has no date) | target age (e.g. "Reading age") | defer: privacy, ~1% evidence |

Rejected: counting "sympathy for a travelling character" as travel evidence. It measures reading taste, not lifestyle, and it breaks the author-vs-character rule. Model it as book tone or theme.

## C. User-only signals (not in p·q)

| Feature | Use | Verdict |
| --- | --- | --- |
| Recipient / other-user flag | Filter or down-weight evidence (~15% of reviews) | extract (new) |
| Free / supplied / Vine flag | Price and choice evidence → unknown | extract (new) |
| Usage duration (first impression vs long term) | Weight dependability evidence | extract (new) |
| `review_detail_level` | Evidence weight; add a length covariate | extract |
| `review_analyticity` | Evidence weight; test collinearity with detail | extract |
| `review_comparativeness` | User signal | extract |
| `review_emotional_intensity` | Rating-scale correction only; tracks rating extremity, so never use it on target-period reviews | extract |
| Relationship status | No item counterpart, privacy risk | drop |

Already removed by the researcher: occupation sector, household size, life stage, self-described gender, Big Five cues.

## Evaluation requirements from the feature design

1. **Echo control.** Set p_u = mean of q_i over the user's training items. If extracted values do not beat it, the gain is content similarity, not values.
2. **Category-popularity baseline.** Rank by the user's leaf-category frequency × item popularity. Report gains over it.
3. **Missingness sensitivity.** Mask vs zero vs category-mean fill; report all three.
4. **User-side stability.** About 20 users × 10+ reviews in 2+ domains: ICC per dimension, and correlation of the same user across domains. A dimension with low ICC is not a trait.
5. Within-domain variance and pairwise correlation on both models' sample-2 outputs, to confirm merges (7–8, 2–13, 4–5).

## Open decisions for the researcher

1. Accept the scale and attribution rules above (they change the existing schemas, so a new version is needed).
2. Core set of 8 for the first ranking test (1, 2, 3, 4, 6, 7, 8, 9)?
3. Age at writing: defer or extract explicit-only?
4. The new candidates (#14–19, 24–29 and the C flags): all, or a subset?

Key references: Holbrook 1999; Sheth, Newman & Gross 1991 (https://doi.org/10.1016/0148-2963(91)90050-8); Almquist et al. 2016 (https://www.bain.com/insights/the-elements-of-value-hbr/); Zhang et al. SIGIR 2014 (EFM, https://doi.org/10.1145/2600428.2609579); Sachdeva & McAuley SIGIR 2020 (https://arxiv.org/abs/2005.12210); Fernández-Tobías et al. 2016 (https://doi.org/10.1007/s11257-016-9172-z); Staab et al. ICLR 2024 on LLM attribute inference (https://arxiv.org/abs/2310.07298). Some older sources were checked only through abstracts.
