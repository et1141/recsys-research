# 001 — Agent working state

Ticket: [001-pemf-cd-reproduction.md](001-pemf-cd-reproduction.md)

## Progress

- Phase: requested baseline stage complete; independently accepted development result.
- Current plan: baseline, real-text and one shuffled-profile run are complete;
  further experiments are deferred until discussion of the short report. The
  personality model on TripAdvisor labels remains rejected.
- Done: official Musical Instruments 5-core downloaded, cleaned and split as `data/processed/amazon-instruments-v1-draft/`; independent preparation review found no blockers. Magazine draft retained as historical evidence.
- Next action: discuss follow-up experiments after the completed three-model report.
- Blocker: none for this stage. GitHub push separately needs authentication and target repository.

## Single-run scope update (2026-11-08)

The user requested exactly one training run for 001 and one for 002; additional
seeds and shuffled controls are deferred. Use the shared prepared Musical
Instruments split. No tuning sweep in this first comparison. Proposed seed-0
defaults and explicit objective are in [single-run v2 draft](../../eval_protocol_single_run.md).
Initial runs remain development evidence while provenance/protocol are draft.
The user confirmed M1200 is the current hardware and is considering remote
RTX 4080 setup because elapsed time matters more than pricing. A proposed
15-minute diagnostic allowance and two-hour RTX 4080 budget is awaiting an
answer; it does not authorize M1200 training. Current PyTorch CUDA arithmetic
works on the M1200. Ranking implementation and independent review are underway.

Implementation and independent scientific/execution review are now complete for
development pretraining scope. No remaining implementation blocker; location,
budget and encoder dependencies remain unresolved. Eighteen focused analytic and
supervisor tests passed; no training was launched. Exact reviewed revisions and
remaining verification limits are in [002 agent state](../002-pemf-cd-text-similarity/agent.md).

User subsequently authorized execution from the Modal credit balance, clarified
that this stage should use only a few dollars, and delegated routine steps.
Combined 001+002 stage cap is $5 (target $2–4), with one 300-second MF pilot and
one 2700-second full run per variant. Actual L40S preflight passed; exact price
calculation, commands, setup attempts and stopping/retry rules are recorded in
the linked 002 state. No extra seeds, shuffles or tuning are authorized here.

## Historical Magazine 5-core counts (superseded, 2026-11-08)

Raw: 89,689 rows, 72,098 users, 2,428 items. Latest row per pair: 88,318. Iterative 5-core converges after 7 rounds: **199 users, 110 items, 1,415 interactions (1,302 units), density 0.065**. Split: train 986, validation 215, test 214 interactions; about 1 test unit per user; no validation/test item lacks a training interaction.

Alternatives (not in the protocol): 5-core without text grouping 294 users / 132 items / 2,027 interactions; users ≥ 5 units and items ≥ 3: 280 / 210 / 2,080; 3-core on units 1,841 / 507 / 7,862 (users with 3 units get a 1/1/1 split).

## Current decisions

- The paper gives only the idea: MF + user similarity penalty. Goal: a good top-N recommender. Paper code, protocol, hyperparameters and numbers are not followed or used as targets.
- Stack: RecBole (runs locally; added by a separate task). ADR 0002 (port of the reference code, no RecBole) is out of date.
- Ranking only. No rating prediction (no MSE loss, RMSE or MAE). Primary metric NDCG@10, also used for tuning on validation.
- Data: Amazon Musical Instruments (2018 official 5-core), followed by local pair deduplication and unit-based core checks. Split 90:10, validation taken from training. Final comparison: 2 seeds × 3 permutations of the similarity matrix; report tables show summaries.
- Training budget: patience 10, cap 300 epochs, 20 tuning trials per model.
- Final report is short and explains each baseline in one sentence.

## Dataset replacement (2026-11-08)

User authorized investigating, selecting and downloading a larger dataset and changing the protocol. Selected Musical Instruments from the same 2018 release: 231,392 source rows, 27,530 users, 10,620 items; source checksum and alternatives in [datasets](../../../docs/datasets.md). Download and preparation complete. Retained 20,328 users, 9,145 items, 177,348 interactions (166,808 split units). Train / validation / test: 131,588 / 22,685 / 23,075 interactions. Validation has 25 interactions on 8 items absent from training; test has 39 on 11 such items, retained under the shared candidate rule. Manifest: `data/processed/amazon-instruments-v1-draft/manifest.json`, SHA-256 `1d731847ea0f5ae6ef0693afe6972cec6c5ee7bb7bd0161010d24fadb64abb63`. Use the official review-text 5-core as input, retain deduplication, text grouping and local core checks. Publisher core and our units differ. New protocol ID `amazon-instruments-v1` replaces the unrun Magazine draft for both 001 and 002. Historical Magazine files stay separate. Dataset selection is a practical compute/size choice, not evidence of model quality.

Reproduction command: `.venv/Scripts/python.exe -m recsysup.cli prepare-amazon-instruments data/raw/amazon-2018/Musical_Instruments_5.json.gz data/processed/amazon-instruments-v1-draft`.

Verification: Ruff check passed on changed Python files; 14 preparation/CLI unit tests passed after rerunning with approved access to pytest temporary files. Independent dataset/preparation review: no blockers for draft preparation. Reviewer independently verified source row count and hash, all output hashes, identical split user populations, zero pair overlap, minimum item degree 5 and minimum train rows/user 3. Review scope: current dirty working tree dataset/protocol/CLI changes and manifest SHA above; no training approval. Nonblocking: 161 users have individual-review timestamp inversions because copied-text units use their latest timestamp; chronology is defined at unit level. Before official runs retain exact committed preparation-code provenance and freeze the protocol.

## Decision log

- 2026-11-08 (user): reproduce and test whether the model learns; evaluate rating and ranking metrics. *Superseded by the scope reset.*
- 2026-11-08 (user): primary metrics warm-test RMSE and NDCG@10 (relevant = test rating ≥ 4). *RMSE superseded by ranking-only; relevance rule to be confirmed.*
- 2026-11-08 (user): rule "make methods work; do not copy errors" added to `.agents/AGENTS.md`.
- 2026-11-08 (user): TripAdvisor data with Big Five scores is `data/raw/TripAdvisor_dataset_2015.rar` (1,098 users, 32,618 reviews). Sources in `docs/datasets.md`.
- 2026-11-08 (user): scope reset, RecBole, ranking only, baselines then 002, seeds and budget as listed above.
- 2026-11-08 (user): split type (random vs time-based) and keeping interactions without review text are delegated to the Researcher.
- 2026-11-08 (user): personality branch (BERT on TripAdvisor labels) rejected after the [EDA](tripadvisor-eda.md) and an independent Researcher check: labels come from the 2007 Personality Recognizer on the same reviews; one dominant axis (PC1 88%); no per-review scores; personality kNN does not share rating style (p ≈ 0.11) while TF-IDF text kNN does (p ≈ 0.002). Cheap later option: an off-the-shelf personality predictor on Amazon training reviews as one similarity variant in 002. Open (user): drop 003–005 and the optional in-domain TripAdvisor control.
- 2026-11-08 (user): relevant = every held-out interaction (binary). Replaces "rating ≥ 4".
- 2026-11-08 (Researcher): per-user temporal split (latest 10% test, next 10% validation), the same split for all seeds; seeds vary training and permutations. Keep interactions without review text; 002 text profiles use only rows with text.

## Original execution planning (superseded by Modal budget above)

- RecBole models (BPR-MF, EASE, MF + similarity) run on the local machine (RTX 4080, 16 GB).
- 002 encodes reviews with a pretrained text encoder (no fine-tuning).
- Unresolved: wall-time budget and scaling pilot for training, EASE and user similarities. No training authorized by this dataset preparation task.

## Reviews

- 2026-11-08, paper audit: changes required; B1–B3 fixed and verified on re-check.
- 2026-11-08, `eval_protocol.md` first draft: changes required (versioning, claim rule); both fixed in the ranking-only rewrite.
- 2026-11-08, ranking-only `eval_protocol.md`: changes required. Blockers: split fails for users with fewer than 3 split units after duplicate-text grouping; relevance rule conflicts with a recorded user decision. RecBole behaviour unverified (not installed in the reviewer's environment).

## Runs

- Pilot `3e73714d`, source `8b139992389370c365f9ce37966ebe27a609b08d`,
  Modal app `ap-2j2AqXS7GvAJ0YsXUfvdQI`: completed exit 0, one epoch,
  W&B disabled, no test artifacts. Epoch plus validation 3.919 s; total training
  and restored validation 8.072 s; worker 15.371 s. Finite loss 0.6930757553,
  validation NDCG@10 0.0018531358. Checkpoint loaded, all parameters finite,
  Adam 129 steps, 20,328 validation-user outputs. This verifies execution and
  updates, not a learning trajectory. Downloaded under
  `artifacts/3e73714d/3e73714d/` (Modal includes the remote basename).
- Full MF `48dbcdd8`, name `001-mf-s0-a2` (pilot occupied a1), same source,
  [Modal](https://modal.com/apps/et1141/main/ap-NfmAA9qFWP0xfTCczYQcch),
  [W&B](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/48dbcdd8).
  Finished exit 0, 37 epochs, best epoch 27 selected by validation; patience 10
  matches 37 minus 27. Training/validation/restored-checkpoint evaluation took
  92.779 s; worker 100.586 s. Best validation NDCG@10 0.0291276545; selected
  checkpoint test NDCG@10 0.0232736433, Recall@10 0.0441125484, HitRate@10
  0.0469795356, MRR@10 0.0174395470. Exports and checkpoint downloaded to
  `artifacts/48dbcdd8/`. Independent final review accepted this development run;
  all per-user metrics and checkpoint rankings matched with zero mismatches.
  The configured-resource estimate for worker time is about $0.069, excluding
  startup, preflight and other platform overhead; this is not an invoice.
- Remote `git.dirty=true` is preserved: wrapper-created data/artifact symlinks
  are not excluded by directory-only ignore patterns. The local tree/bundle were
  clean and exact committed source plus snapshot is retained. This layout
  caveat does not qualify these development runs as official.

The reviewed option to run disjoint variants concurrently was not needed:
001 completed before 002 launched. No duplicate MF full run was started.

## Final review and closure

- Final independent review accepted both runs as development evidence. All
  maintained source and lock snapshots match the source commits. Every user's
  validation/test relevance, history mask, metrics and checkpoint score ranking
  was independently verified (20,328 users per split, zero mismatches).
- W&B `review_status=accepted` was published and remote final metrics were
  checked against local artifacts. Development classification is unchanged.
- [Baseline report](report.md); [paired comparison](../002-pemf-cd-text-similarity/report.md).
- MF-text completed with test NDCG@10 0.027017371788616143, versus MF
  0.023273643295347195 (+16.0857%). One paired seed, no shuffled control.
- Both full apps are stopped; all checkpoints and predictions remain on Modal
  Volume `recsysup-ranking` and are downloaded locally. No further training began.
- Combined worker-cost estimate including the pilot is about $0.40; configured
  rate applied to all completed L40S app durations gives about $0.45, plus
  image-build CPU costs. Billing was not exported. Stage allowance was $5.
- The subsequently authorized shuffled control `71364fc5` completed and passed
  independent review: test NDCG@10 0.0239207230, below real profiles 0.0270173718
  by 12.95%. Updated short report is in 002. Total configured app-time estimate
  including the shuffle is about $0.55 before image-build CPU costs. All GPUs
  are stopped; tuning was not started.
