# TripAdvisor Big Five labels — audit and decision

Experiment: [001](001-pemf-cd-reproduction.md). Artifacts: [artifacts/tripadvisor-eda/](artifacts/tripadvisor-eda/). Date: 2026-11-08. Seed: 20261108.

Context: a PEMF-CD-style pipeline trains a text model (BERT) on these labels, predicts Big Five for Amazon users, and builds the user similarity matrix for MF from the predictions.

## TL;DR

**Decision: do not train a personality model on these labels.**

- The labels are predictions of an old text tool (2007), not questionnaire answers. A BERT would only imitate that tool.
- Users are almost identical: trait SD ≈ 0.005–0.013 on a 0–1 scale.
- Raw cosine similarity ≈ 0.9997, so at γ = 0.8 almost every user is a neighbour of every other user. After z-scoring each trait, about 15% of pairs have cosine ≥ 0.8.
- The five traits act as one axis (PC1 ≈ 88% of variance). Clustering gives one dense group plus about 5 outliers.
- Traits correlate most with review length (e.g. cons ρ ≈ −0.39), not with rating style.
- Personality neighbours show no evidence of a shared rating style (p ≈ 0.11). Neighbours from plain text vectors do (p ≈ 0.002).
- The in-domain control on TripAdvisor is not possible: about 1.2 reviews per item is too sparse for top-N.

Sources of numbers: **[EDA]** = `run_eda.py` / `summary.json`; **[extra]** = Researcher checks, see Limits.

## Evidence

**1. Labels are text-derived.** The TWIN papers (Roshchina et al., 2015) apply Mairesse's Personality Recognizer (LIWC features) to each review. The user score is the mean over the user's reviews. No questionnaire was given. The release has no per-review scores: only `username` and five traits. [extra]

**2. Labels are a surface text function.** A TF-IDF ridge model predicts the users' rank order on each trait: 5-fold R² 0.18–0.41. Traits also correlate with review length (e.g. cons ρ = −0.39). [extra; length: EDA]

**3. Users are almost identical.** Trait SD is 0.005–0.013 on a 0–1 scale. Raw cosine between users is 0.9997 on average, so at γ = 0.8 everybody is everybody's neighbour. After z-scoring (mean 0, SD 1 per trait), 15% of pairs have cosine ≥ 0.8. [EDA]

![Cosine raw vs z-score](artifacts/tripadvisor-eda/04_cosine_similarity.png)

**4. Five traits act as one axis.** PC1 explains 88% of the z-scored variance (89% with robust scaling) [EDA; robust: extra]. All traits load equally on it (±0.41–0.47; neuroticism negative). The PC1 sign agrees with the cosine sign in 83% of pairs. So the similarity matrix mostly says "same half or not". [extra]

![PCA explained variance](artifacts/tripadvisor-eda/03_pca_variance.png)

**5. No personality clusters.** K-means on z-scored traits gives silhouette 0.94 at k = 2, but the split is 1,093 vs 5 outliers. Without the top 1% outliers, the best silhouette is 0.34. [EDA]

![K-means on z-score: all users vs bulk](artifacts/tripadvisor-eda/11_kmeans_zscore_bulk.png)

**6. Averaging explains little of the small spread.** If averaging caused it, the spread would fall as 1/n with the number of reviews. The observed link is weak: Spearman −0.12, log-log slope −0.22 (expected −1). [extra]

**7. No evidence of a link to rating behaviour.** For each user, we take the 10 nearest neighbours and measure the mean-rating gap. We compare with 499 random permutations.

| User vectors | Gap | Random | p |
|---|---|---|---|
| Big Five, z-scored | 0.483 | 0.488 | 0.11 |
| TF-IDF, 100-dim SVD | 0.388 | 0.488 | 0.002 |

[Big Five: EDA and extra; TF-IDF: extra]

**8. The in-domain control is too sparse.** TripAdvisor has 32,580 reviews over 26,300 items: about 1.2 reviews per item. A 5-core filter leaves almost nothing. [EDA counts]

## What we do instead

- [002](../002-pemf-cd-text-similarity/002-pemf-cd-text-similarity.md): user similarity from pretrained review embeddings of Amazon training reviews. Evidence 7 motivates this: text neighbours share rating style, personality neighbours show no evidence of it.
## If we want to keep personality

Use an off-the-shelf personality model on Amazon training reviews. Do not train on the TripAdvisor labels. Candidates on Hugging Face (not yet tested by us):

- [`vladinc/bigfive-regression-model`](https://huggingface.co/vladinc/bigfive-regression-model): DistilBERT, five scores in 0–1. Trained on ~8,700 essays with questionnaire labels (Essays dataset). Its card reports weaker results for extraversion and neuroticism and limited transfer to short texts.
- [`KM0926/bigfivepredictions_pandora`](https://huggingface.co/KM0926/bigfivepredictions_pandora): BERT/RoBERTa models trained on Reddit posts from PANDORA, with self-reported Big Five. Reddit text is closer to reviews than essays.

Procedure:

1. Predict traits per review; take the mean per user over training reviews only.
2. Check the spread first. If the traits again collapse to one axis, stop.
3. Z-score the traits, build S, and add it as one more similarity source in 002, with the same shuffled control.

These labels come from questionnaires, which fixes the main TripAdvisor problem. The domain shift (essays or Reddit to magazine reviews) stays and cannot be validated on Amazon.

## Limits

- [extra] checks ran from scratch scripts outside the repo; they are not reproducible from the repo yet. To redo them: TF-IDF (1–2-grams, min_df 3, sublinear) over each user's concatenated title + text; RidgeCV, 5-fold, seed 20261108; targets are rank-transformed traits. The TF-IDF vocabulary was fitted on all users without labels (mild optimism).
- The kNN test measures rating style, not top-N ranking. Part of the TF-IDF signal is probably sentiment.
- Provenance comes from the dataset description and the TWIN papers. The Recognizer may have used more reviews than this release contains.
- These results show no evidence of value. They do not prove that personality is useless for recommendation.

## Reproduce

```text
# archives already in data/raw/; extracted under data/raw/tripadvisor-1098/
.\.venv\Scripts\python.exe research\experiments\001-pemf-cd-reproduction\artifacts\tripadvisor-eda\run_eda.py
```

Requires pandas, openpyxl, matplotlib, scipy and scikit-learn.
