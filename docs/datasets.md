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

## Amazon Magazine Subscriptions (Ni et al., 2019)

Direct HTTP download, no login: `Invoke-WebRequest -Uri "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Magazine_Subscriptions.json.gz" -OutFile "data/raw/amazon-2018/Magazine_Subscriptions.json.gz"`.

| File in `data/raw/` | Content | Source | SHA-256 |
|---|---|---|---|
| `amazon-2018/Magazine_Subscriptions.json.gz` | 89,689 reviews; fields include `reviewerID`, `asin`, `overall`, `unixReviewTime`, `reviewText`; `unixReviewTime` from 2001-10-26 to 2018-09-19 (UTC) | [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) | `541cdb3cd1753d2a1afa87750b236c420344530be89ec0590b0c11cf8b2c9fe0` |

Citation: J. Ni, J. Li and J. McAuley (2019), "Justifying recommendations using distantly-labeled reviews and fine-grained aspects", EMNLP.

**Note:** older URLs (`datarepo.eng.ucsd.edu`, `jmcauley.ucsd.edu`) no longer work.
