# 016 — Report (phase 1)

TL;DR: Profiles from LLM-extracted review features improve MF through the neighbour
penalty, and the gain is content-specific. On TEST NDCG@10 the 30 NOUL features give
+9.0% over plain MF (+7.8% over their shuffle control) and the 18 score/choice features
+6.9% (+5.1% over their shuffle control). This is about half of the gain of the MiniLM
text profile (+16.5%). No single feature group is distinguishable from the shuffle
control: the signal needs the whole feature set. Greedy single-feature selection
(phase 2) is unlikely to give reliable answers with this setup.

## Results (stage 2, TEST, mean ± std over seeds 7, 123, 2024)

Std is the sample std (ddof = 1). Per-seed values: [`results-stage2.csv`](results-stage2.csv).
Local run records, 30/30 done, commit 15020ba, clean tree, 0 truncated.

| Variant | NDCG@10 | Recall@10 | MRR@10 | NDCG@20 | Δ vs MF | λ |
|---|---|---|---|---|---|---|
| mf | 0.0272 ± 0.0004 | 0.0514 ± 0.0013 | 0.0199 ± 0.0002 | 0.0342 ± 0.0005 | — | 0 |
| mf+minilm (reference) | **0.0317 ± 0.0007** | **0.0606 ± 0.0005** | **0.0230 ± 0.0009** | **0.0398 ± 0.0006** | +16.5% | 0.1 |
| mf+n30 | 0.0296 ± 0.0002 | 0.0569 ± 0.0003 | 0.0214 ± 0.0003 | 0.0372 ± 0.0002 | +9.0% | 0.1 |
| mf+n30+shuffle | 0.0275 ± 0.0004 | 0.0520 ± 0.0010 | 0.0201 ± 0.0003 | 0.0346 ± 0.0007 | +1.1% | 0.01 |
| mf+f18 | 0.0290 ± 0.0008 | 0.0554 ± 0.0009 | 0.0211 ± 0.0008 | 0.0365 ± 0.0011 | +6.9% | 0.1 |
| mf+f18+shuffle | 0.0276 ± 0.0007 | 0.0521 ± 0.0017 | 0.0202 ± 0.0005 | 0.0349 ± 0.0008 | +1.7% | 0.01 |
| mf+f18-style (4) | 0.0280 ± 0.0004 | 0.0537 ± 0.0006 | 0.0202 ± 0.0004 | 0.0355 ± 0.0003 | +3.0% | 0.1 |
| mf+f18-expertise (1) | 0.0280 ± 0.0007 | 0.0526 ± 0.0011 | 0.0205 ± 0.0006 | 0.0352 ± 0.0008 | +3.0% | 0.01 |
| mf+f18-demo (8) | 0.0278 ± 0.0004 | 0.0525 ± 0.0012 | 0.0203 ± 0.0002 | 0.0348 ± 0.0004 | +2.2% | 0.01 |
| mf+f18-values (5) | 0.0274 ± 0.0004 | 0.0530 ± 0.0013 | 0.0197 ± 0.0005 | 0.0347 ± 0.0006 | +0.8% | 0.1 |

All selected cells use learning rate 1e-3; l2 is 1e-4 for the feature profiles and 0 for
MF, MiniLM and the shuffle controls. Selected cells and stage-1 run keys:
[`selection.json`](selection.json); all stage-1 runs: [`results-stage1.csv`](results-stage1.csv).

## Figures

Made by [`figures/plot.py`](figures/plot.py) from the CSVs above.

![Stage 2: TEST NDCG@10 per variant](figures/test.png)

![Stage 1: VALID NDCG@10 against λ](figures/lambda.png)

Content profiles peak at λ = 0.1. Shuffled profiles are best at λ = 0.01, barely above
MF, and fall to the popularity floor (≈ 0.0175, as in 013) at λ = 1.

## Findings

1. **Full feature sets help MF, beyond the shuffle control** (medium confidence).
   `n30`: +7.8% over its shuffle control, a gap of about 5 seed-std. `f18`: +5.1%,
   about 2 seed-std. VALID gives the same order.
2. **Feature profiles reach about half of the MiniLM gain.** MiniLM stays clearly best.
3. **No single group of `mixed18` carries a reliable signal.** All four groups lie
   between 0.0274 and 0.0280, within about one seed-std of the shuffle controls
   (0.0275–0.0276). `values` was second-best on VALID (+5.7%) and is last on TEST
   (+0.8%): with 3 seeds, group differences of this size are selection noise.
   Demographics and expertise also selected the weak λ = 0.01, like the controls.
4. **Reproducibility check.** `mf` and `mf+minilm` match 013 to four decimals on TEST
   (0.0272, 0.0317): same split, grid, seeds and code path.

## Limitations

- One dataset, one split, 3 seeds per stage. The λ grid is coarse (0.01, 0.1, 1).
- `n30` and `f18` differ in more than the feature type: other questions, another
  extraction (30 vs 18 questions per request, different model ID). n30 vs f18 is not
  a clean comparison of NOUL vs score/choice.
- Profile settings were not tuned (k = 20, similarity weighting, `unknown_gate`).
- A profile reads one feature table, so `f18` + `n30` together were not tested.
- Leakage caveat from 013: 41–45% of the feature-graph edges (50% for MiniLM) use
  neighbour reviews written after the anchor's target date; shuffle graphs have the
  same share. The gain over shuffle is not explained by this share, but a strictly
  past-only graph is still untested.

## Implications for phase 2

Greedy selection of single features adds one feature at a time; finding 3 shows that
even groups of 4–8 features are not separable from the control with 3 seeds. Options:
drop phase 2; or first raise power (more seeds, finer λ) and test combined tables
(`f18` + `n30`, a code change). Decision: researcher.

## Reproduction

```bash
# on cymes, checkout at 15020ba, after `source /Ziob/333490/recsys-env.sh`
.venv/bin/python -m recsysup exp run research/experiments/016-feature-ablation/spec.toml --executor queue
.venv/bin/python -m recsysup exp select research/experiments/016-feature-ablation/spec.toml
.venv/bin/python -m recsysup exp run research/experiments/016-feature-ablation/spec.toml --stage 2 --executor queue
uv run --no-project --with matplotlib python research/experiments/016-feature-ablation/figures/plot.py
```

Feature tables: `recsysup export-features instruments-2018-l2o-v1 --store <central store>
--recipe <id> --features group:mixed18|group:noul30 --name mixed18|noul30` (recipe IDs
and hashes in `agent.md` and `datasets.py`).
