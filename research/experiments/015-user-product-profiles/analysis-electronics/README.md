# Electronics product features — what the extraction gives us

**TL;DR.** Clef-Flash extracted the 12 product-benefit dimensions for 25,424 of 25,441 MemoryCD Electronics products (99.93%). The scores are sensible at category level, but they are not yet a usable 12-dimensional product profile:

1. **Only 3–4 of 12 dimensions describe most products.** For 7 dimensions, "not applicable" is the most probable answer for most products. Novelty and Knowledge are N/A for 98%.
2. **Category explains much of the signal.** Subcategory means predict 61–67% of the variance of Sensory pleasure and Entertainment on held-out products.
3. **Scores follow what the listing contains.** Within the same category, Effectiveness and Ease of use grow with description length (ρ = +0.44, +0.38). Prestige grows with price (+0.34). No dimension predicts the customer rating (|ρ| ≤ 0.16). Monetary economy is a price-rank judgement (ρ = −0.72); the question asks for that.
4. **The dimensions overlap.** Aesthetics and Prestige are near-duplicates (ρ = 0.87 overall, 0.67 within category). The other hedonic dimensions correlate at 0.52–0.75 overall, but only at 0.30–0.51 within a category.
5. **Answers are uncertain.** The mean top probability is 0.42 (uniform: 0.17). Use the full distributions, not argmax labels.

For the ranking experiment: compare against category, price and text-length baselines. Without these baselines, a gain from the profiles is not evidence of personalization.

---

## Data

| Item | Value |
|---|---|
| Model | Clef-Flash 9B, Q4_K_M, llama.cpp b12676, native decision head |
| Schema | `configs/features/product-benefits12-v1.json` (12 questions × 6 options: none / low / moderate / high / unknown / not_applicable) |
| Input | MemoryCD Electronics metadata, revision `0c444b9a`. Customer ratings, rating counts and sales rank were removed from the input. |
| Output | 25,424 products with a full probability distribution per question. 17 failures (input > 8,192 tokens). |
| Runtime | 2 shards × ≈ 3 h on one RTX 3090 each (≈ 0.43 s per product), opus0, 2026-12-08 |
| Raw results | `/Ziob/333490/recsys-runs/015-user-product-profiles/catalog-flash-v1/runs/electronics-flash-benefits12-v1/` |

**Score used in the figures.** Expected degree = (P(low) + 2·P(moderate) + 3·P(high)) / 3, in [0, 1]. "None", "unknown" and "N/A" contribute 0. A naive weighted-sum ranker would consume this score. The degree conditional on the four degree options gives the same conclusions (`stats.json`).

**Within-category correlations** (Fig. 3; upper triangle of Fig. 4) use percentile ranks, centered in each of the 768 leaf categories. They show what varies *between products of the same type*, which is where a ranker must discriminate.

## Findings

### 1. Most dimensions are "not applicable" to most electronics

![Answer distribution](fig1_answer_distribution.png)

*Fig. 1. Most probable answer per dimension, as a share of 25,424 Electronics products.*

- A degree answer is the most probable answer for most products only on Effectiveness (90%), Durability (76%) and Ease of use (60%). The median product has a degree answer on **4 of 12** dimensions.
- Novelty and Knowledge are N/A for 98% of products. Entertainment is N/A for 80%, Time saving for 77%, Sensory pleasure for 75%.
- Some N/A answers are clearly wrong. Examples: the SteelSeries Siberia v2 gaming headset is N/A for Entertainment, and USB-C fast-charge cables are N/A for Time saving. N/A often wins by a small margin: the median probability of a winning N/A answer is 0.45 (10th percentile: 0.29).
- Monetary economy is "unknown" for 98% of unpriced products, as instructed. For priced products it is N/A in 42% of cases, which is not a sensible answer for price. Environmental responsibility is mostly "unknown" (73%), which is the intended conservative behaviour.

**Consequence.** For a user who values Novelty or Knowledge, the product side gives almost no signal in Electronics. The cross-domain hypothesis depends on these dimensions (for example, Books → Electronics), so check them on Books before you decide.

### 2. The scores follow product categories in a sensible way, and category explains much of the signal

![Category profiles](fig2_category_profiles.png)

*Fig. 2. Mean expected degree for 11 frequent, contrasting subcategories (product counts in brackets). Top row: share of variance on held-out products that subcategory means predict (137 subcategories, 2-fold split).*

- Face validity is good. Headphones are the highest on Sensory pleasure (.58), TVs on Entertainment (.64), Cases on Durability (.62), Power strips on Effectiveness (.64) and Cameras on Ease of use (.64). The top-scoring single products are also plausible (`stats.json → top_products`). Examples: "Anker Powerline+ … Premium Durable Cable" for Durability, "Linux Basics for Hackers" for Knowledge.
- Subcategory means alone predict **67% of Entertainment** and **61% of Sensory pleasure** on held-out products. With the full category path (768 leaves), 77% of both. For these dimensions the extraction adds little over the category ID, which any recommender already has.
- Category explains less (R² 0.05–0.24) for Monetary, Environmental, Effectiveness, Durability, Time saving and Ease of use. For these, more of the variation is between products of the same type.

### 3. Within a category, scores follow listing length and price, not customer satisfaction

![What scores track](fig3_what_scores_track.png)

*Fig. 3. Spearman correlation between a dimension score and three product properties, within leaf categories. Price is present for 48% of products. Monetary economy uses priced products only in all three columns, because it is "unknown" by design without a price.*

- **Description length.** Effectiveness (+0.44), Ease of use (+0.38) and most other dimensions (+0.2) grow with description length. This can be real evidence (more specifications) or verbosity bias; this data cannot separate the two. Either way, a ranker that uses these scores favours well-described products. Include text length as a covariate or a baseline.
- **Price.** Prestige (+0.34), Effectiveness (+0.23) and Novelty (+0.21) grow with price. This is partly expected, because premium products make premium claims, but part of these dimensions is a price signal. Monetary economy is a within-category price rank (−0.72). For headphones, $3.98 Monoprice earbuds score 0.80 and $1,699 Audeze headphones score 0.13. This is what the question asks for. The metadata price percentile gives the same information exactly and at no cost, but only for the 48% of products that have a price.
- **Customer rating** (not in the model input). Correlations are small for all dimensions; the largest are Durability +0.16 and Effectiveness +0.12. This is consistent with the schema, which scores advertised properties, not verified quality. Do not interpret Effectiveness or Durability as quality.

### 4. Aesthetics and Prestige are near-duplicates; the hedonic block is partly a category effect

![Feature redundancy](fig4_feature_redundancy.png)

*Fig. 4. Spearman correlation between dimension scores. Below diagonal: all products. Above diagonal: within leaf category.*

- **Aesthetics–Prestige: 0.87 overall, 0.67 within category.** The model does not separate these two. Merge them or rewrite one question.
- The other pairs among Aesthetics, Prestige, Sensory, Entertainment and Novelty correlate at 0.52–0.75 overall, but only at 0.30–0.51 within a category. Much of the "hedonic block" therefore means "this is a media or lifestyle category". Within a category these dimensions still carry partly separate information.
- Other within-category pairs: Time saving–Ease of use (0.57) and Effectiveness–Durability (0.41).
- Over all products, the first principal component explains 37% of the variance, and the participation ratio of the Spearman correlation spectrum is 5.1. This is a rough measure of effective dimensionality, not a count of independent factors.

### 5. Answers are uncertain; argmax labels hide this

- The mean top probability is 0.42. The normalized entropy per dimension is 0.63–0.90.
- The top two options differ by less than 0.05 in 40% of products for Prestige and 34% for Environmental responsibility.
- Use the expected degree plus the "unknown" and "N/A" masses as features, not hard labels.

## Implications for the ranking experiment

1. **Add baselines to the planned controls (equal weights, shuffled users):** category only, then category + price + text length. A profile gain counts only if it is larger than the gain from these.
2. **Dimensions with usable coverage in Electronics:** Effectiveness, Durability and Ease of use. Time saving, Sensory pleasure and Entertainment are sparse (N/A for 75–80%); they are informative only within a few categories.
3. **Aesthetics and Prestige:** merge them, or rewrite the questions before the user-side extraction.
4. **Novelty and Knowledge:** keep the decision until Books results are available. In Electronics they are effectively empty.
5. **Monetary economy:** use the metadata price percentile with a missing-price indicator, or keep the extracted score. Both carry the same information, and both are missing for unpriced products.

## Limitations

- Scores are model outputs on advertised metadata. No ground truth for product properties exists here. "Plausible" means face validity only.
- One model (Clef-Flash, 4-bit), one prompt and one domain. The earlier 9-product case study showed differences between models; this analysis does not test them.
- The correlations with price and description length are associations, not causal effects. Leaf-category centering removes category differences, but not other confounders.
- The 17 failed products are long listings (> 8,192 tokens), so they are not a random sample. They are 0.07% of the data and do not change the conclusions.

## Reproduce

```bash
E=research/experiments/015-user-product-profiles/artifacts
uv run --with matplotlib --with scipy python \
  research/experiments/015-user-product-profiles/analysis-electronics/analyze.py \
  --results $E/electronics-flash-benefits12-v1-results/results-slim.jsonl \
  --errors  $E/electronics-flash-benefits12-v1-results/errors-slim.jsonl \
  --source  $E/memorycd-products-20261207/sources/Electronics.jsonl.gz
```

`results-slim.jsonl` keeps the product ID, input token count and 12×6 probabilities from the raw `shard-*/…results.jsonl` files. The values were streamed from the cluster without changes. `stats.json` holds every computed number cited above. The example titles were found by manual search.
