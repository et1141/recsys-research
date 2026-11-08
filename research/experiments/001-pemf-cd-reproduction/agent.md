# 001 — Agent working state

Ticket: [001-pemf-cd-reproduction.md](001-pemf-cd-reproduction.md)

## Progress

- Phase: protocol clarification.
- Next action: user decides the blocking open questions Q1–Q7 and Q11 in the [paper audit](../../papers/pemf-cd.md#open-questions).
- Blocker: no TripAdvisor or Amazon data in the repository.

## Log

- 2026-11-08: paper audit done (Researcher). Both known reference-code issues are confirmed. The reference code does not run end to end and evaluates untrained factors. The paper RMSE is not standard RMSE (RMSE = 5 × MAE in Table 7). Independent review of the audit is not done.

## Execution budget

- MF and PEMF are numpy/numba models and run on CPU.
- BERT training is the only step that is expected to need a GPU. The planned local GPU is an RTX 4080 (16 GB). The reference notebook sets `use_cuda=False`.
- Unresolved: dataset sizes, wall-time budget, pilot allowance, retry limit.

## Reference-code issues

Confirmed by the [paper audit](../../papers/pemf-cd.md).

- `PEMF.ipynb` reads Amazon personality predictions with `nrows=100`, which limits the input to 100 rows.
- After merging personality scores with Amazon ratings, `PEMF.ipynb` overwrites `userId`, `itemId` and `rating` from the unmerged Amazon table by row index. This can assign personality scores to the wrong users.

## Decisions

None recorded.

## Reviews

None recorded.

## Runs

None recorded.
