---
status: running
---
# 015 — Match user and product profiles

Test whether interpretable profiles extracted with JEVA help predict user preferences, including across domains, using MemoryCD data.

Extract corresponding dimensions for users and products: what the user values and what the product offers. Start with Holbrook-inspired consumer values, extended by opther features extracted before that seemed promissing; the final features and questions remain to be agreed. Use metadata directly where possible. Keep missing evidence separate from low preference or low product scores.

Planned comparisons:

1. Rank products by the weighted sum of product features, using the user profile as weights, without learning.
2. Compare with equal feature weights and shuffled user profiles to test whether personalization helps.
3. Learn feature weights or a user–product interaction matrix, using training data only.
4. As a follow-up, compare or combine explicit profiles with learned aspects, for example in CATN.

Build user profiles only from permitted history; exclude held-out user ratings and reviews from extraction. Agree the split, candidate sets, ranking metrics, and compute budget before full runs. Finish with a concise comparison and conclusions about the usefulness of the profiles.

References: [MemoryCD dataset](https://huggingface.co/datasets/WZDavid/MemoryCD), [[zhao2020catn]].

See [findings and proposed features](report.md) for the rationale, feature candidates, evidence limitations, and pilot findings; [agent state](agent.md) records execution and continuation details.


## Results so far

Extractor case study (CLEF-27B, CLEF-Flash-9B and Open-Jev-9B; 9 products and 12 reviews; identical requests). Details: [report](report.md#clef-matched-case-study).

- The models disagree mainly on *whether* evidence exists (unknown vs N/A vs a degree), not on the degree. 60–69% of product cells are missing for every model.
- No model detects contaminated product metadata or reliably ignores a guest-written review.
- CLEF-27B takes about 3.5 s per request, about 10× faster than our Open-Jev setup, and does not invent demographics. Flash does.
- Sentinel score differences come from single clusters; they do not rank the models. No accuracy or recommendation gain is established.

Next: tighten the N/A and attribution rules, retest on new controls, agree the split and candidate sets, then extract only the evaluated items with CLEF-27B.
