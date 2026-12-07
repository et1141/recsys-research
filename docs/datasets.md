# Datasets

Raw files go in `data/raw/` and are not tracked by Git. Record each raw file here: source, download steps, and SHA-256. Processed versions get their own manifest (plan.md, section 5.2).

## TripAdvisor (Roshchina et al., 2015)

Both files are on ResearchGate. Open the page, then use **File** / **Download**. Manual download only (login may be necessary).

| File in `data/raw/` | Content | Source | SHA-256 |
|---|---|---|---|
| `TripAdvisor_dataset_2015.rar` | 1,098 users with Big Five scores (`pers_scores_1098.xlsx`), 32,618 reviews of these users with location, user profiles, articles | [TripAdvisor dataset with personality scores](https://www.researchgate.net/publication/301543515_TripAdvisor_dataset_with_personality_scores) | `e33ffe791f1f7a963f1fdf69bf8c79b83a03dbdba18a63757c0ecd6ca615e111` |
| `TripAdvisor_7034_users_2015.rar` | 7,034 user profiles, 69,861 reviews, articles. No personality scores and no reviewed-object ID. | [TripAdvisor dataset, 2015](https://www.researchgate.net/publication/290294341_TripAdvisor_dataset_2015) | `23f93ecc0f5d0ce0293abbaab1b46dc3b057db59dc3eee3b444c7afd0372e952` |

Each archive contains `dataset_description.txt` with the field definitions. Citation: A. Roshchina, J. Cardiff and P. Rosso (2014), "TWIN: Personality-based Intelligent Recommender System", Journal of Intelligent & Fuzzy Systems, doi:10.3233/IFS-141484.

**Personality labels are predicted, not surveyed.** TWIN applied Mairesse’s Personality Recognizer (LIWC/MRC features → models trained on questionnaire-labelled essays) to review text; the released per-user scores are means over that user’s reviews, scaled to \[0, 1\] in this archive. See the [001 EDA](../research/experiments/001-pemf-cd-reproduction/tripadvisor-eda.md).

## Amazon Musical Instruments (2018): selected for 001 and 002

Source: [official Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).
Downloaded 2026-11-08 from `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Musical_Instruments_5.json.gz`
to `data/raw/amazon-2018/Musical_Instruments_5.json.gz` (39,353,085 bytes).
SHA-256: `e3ae8a3f0d70bf63242a49539a8847d30216a3aa2938c049c7f43d0473fef1bc`.

Verified by reading the complete gzip: 231,392 reviews, 27,530 users, 10,620 items.
Includes review text, user/item IDs, ratings and timestamps. Use the review JSON,
since the ratings-only CSV cannot support 002.

This is a practical middle size: Digital Music has 169,781 published 5-core rows,
Musical Instruments 231,392, Video Games 497,577. Magazine has only 2,375,
and our stricter preparation leaves 199 users / 1,415 interactions.
Musical Instruments supports a substantially larger evaluation cohort without
starting with millions of reviews. Size alone does not guarantee a similarity gain.

Use the publisher's ready-made 5-core to avoid downloading the 1,512,530-row full
category. Publisher review counts do not guarantee five unique pairs or five distinct
texts, so the preparation cleans the core again.

Registered split `instruments-2018-l2o-v1` (`src/recsysup/datasets.py`):
`recsysup prepare-split instruments-2018-l2o-v1`. Rules (also in its manifest):
latest row per (user, item); drop a user's later rows that repeat an earlier normalized
text; iterative 5-core; per-user order by (time, seeded hash); last row = test,
second-to-last = valid. Result: 165,181 rows, 20,146 users, 8,919 items;
train / valid / test = 124,889 / 20,146 / 20,146. Text de-duplication removes
23,486 rows (likely the same review copied across product variants). Valid and test
fall on the same day for 38% of users. Manifest SHA-256:
`57c910c6d8447d9ca9ff382b92f1e20d79ce273f240a6fe3494b4433fb4f0c00`.

Experiments 001-012 used earlier splits (`amazon-instruments-v1-draft`, split A,
`amazon-instruments-sequential-recbole-v2`); their results are not comparable with
runs on this split.

Citation: J. Ni, J. Li and J. McAuley (2019), "Justifying recommendations using distantly-labeled reviews and fine-grained aspects", EMNLP.

## Amazon Books (2018): 10-core user-sampled subset for 014

Source: [official Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/),
`https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Books_5.json.gz`
(7,091,160,204 bytes, 27,164,983 rows).
SHA-256: `ddbbfbe888800e3f769cf3a359a5dbd4329d2a348760d62d25c1e83e9583c96a`.

The full 5-core Books file (27.16M rows) exceeds lab-PC memory for training and
MiniLM caching, so a deterministic 10% user sample is drawn first with
`recsysup sample-users Books_5.json.gz Books_5_sample_014.json.gz --fraction 0.10 --salt books-014`
(every raw row of users whose `int(sha256(f"books-014|{user}")[:15], 16) < 0.10 * 16**15`):
`raw/amazon-2018/Books_5_sample_014.json.gz` (2,717,827 rows, 185,473 users).
Sample SHA-256: `f56de8bfed3950c2d01ef2fdb487457d988cca7423474db07cd1e1f56c0879c9`.

Registered split `books-2018-l2o-v1` (`src/recsysup/datasets.py`):
`recsysup prepare-split books-2018-l2o-v1` (leave-last-two with iterative 10-core).
Rules (in its manifest): latest row per (user, item); drop a user's later rows that
repeat an earlier normalized text (removes 156,490 rows); iterative 10-core on users
and items; per-user order by (time, seeded hash); last row = test, second-to-last = valid.
Result: 569,550 rows, 22,859 users, 24,443 items (density 0.00102, 24.9 rows/user);
train / valid / test = 523,832 / 22,859 / 22,859. Valid and test share a day for
2,158 users (9.4%); train and valid share a day for 2,657 users (11.6%).
Manifest SHA-256: `85c7f770399bf967952491e47f0797670142570f9c74fb771df1c53032c8cf87`.

Citation: J. Ni, J. Li and J. McAuley (2019), "Justifying recommendations using distantly-labeled reviews and fine-grained aspects", EMNLP.

## Amazon Magazine Subscriptions (Ni et al., 2019; historical draft)

Direct HTTP download, no login: `Invoke-WebRequest -Uri "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Magazine_Subscriptions.json.gz" -OutFile "data/raw/amazon-2018/Magazine_Subscriptions.json.gz"`.

| File in `data/raw/` | Content | Source | SHA-256 |
|---|---|---|---|
| `amazon-2018/Magazine_Subscriptions.json.gz` | 89,689 reviews; fields include `reviewerID`, `asin`, `overall`, `unixReviewTime`, `reviewText`; `unixReviewTime` from 2001-10-26 to 2018-09-19 (UTC) | [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) | `541cdb3cd1753d2a1afa87750b236c420344530be89ec0590b0c11cf8b2c9fe0` |

Citation: J. Ni, J. Li and J. McAuley (2019), "Justifying recommendations using distantly-labeled reviews and fine-grained aspects", EMNLP.

**Note:** older URLs (`datarepo.eng.ucsd.edu`, `jmcauley.ucsd.edu`) no longer work.
