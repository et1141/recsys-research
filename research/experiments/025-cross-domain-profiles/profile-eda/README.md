# EXP-025: analysis of the review features on the full data

**Open [`report.html`](report.html)** (one file, works offline). It has example reviews, films at the ends of each scale, six figures, two example readers, and a section on failures.

It replaces the earlier analysis in `eda/`, which used 667,672 of the 1,141,021 reviews.

## Main results

| Question | Answer |
| --- | --- |
| Do reviewers of one work agree on its properties? | Yes, ICC 0.31–0.78 (shuffled groups: about 0) |
| Does a "what I like" answer describe the reader? | Weakly. ICC within a reader 0.05–0.15, within a work 0.20–0.74 |
| Why is that so weak? | Inside one review, taste follows the property of the work: r 0.87–0.97 in 5★ reviews, −0.84 to 0.24 in 1★ reviews |
| How many book reviews make a stable profile? | Split-half r 0.35–0.57 with 5 reviews, 0.69–0.84 with 20 |
| Does taste from book reviews predict film ratings? | Yes, but the effect is small: 0.01–0.07 star per 1 SD × 1 SD; on 7 of 8 axes the 95% interval excludes 0 |
| Are the preference answers supported by the text? | 47 of 64 clear answers (73%, 95% interval 62–83%), 0 opposite; 32 of 32 "unknown" confirmed |

The last row is one blind rating by an AI assistant (Claude), not by a person. The rater knew the 2:1 mix of clear and unknown answers. It is a first check, not a validation study.

## Method notes

- "Clear answer": P(unknown) < 0.5. The score is then the expected answer without the unknown part.
- 1,511 copied reviews are removed in `eda.py`.
- The reader ICC uses scores minus the mean of the other reviews of the same work. Without this step it is 0.13–0.45, because readers choose similar works.
- The example reviews and the two readers are chosen by hand. The film lists are automatic, except for a title filter that removes wrestling, fitness, stand-up, seasons and collections.
- Titles come from the public Amazon metadata (2014 and 2018). Missing ones are listed in `TITLES` in `case_studies.py`.
- No user ids are shown.

## Reproduce

Data: `data/local/exp025-coldstart/reviews.parquet` (from `../coldstart/features.py`) and `titles.parquet` (from `titles.py`).

```bash
.venv/bin/python eda.py            # artifacts/eda.json
.venv/bin/python blind_check.py    # artifacts/blind-check.json
.venv/bin/python case_studies.py   # artifacts/case-studies.json
python plot_eda.py                 # figures/ (needs matplotlib)
.venv/bin/python build_report.py   # report.html; captions are in report-text.json
.venv/bin/python -m pytest test_eda.py
```
