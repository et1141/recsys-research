# Agent notes — 038

## Budget

- Limit from the researcher (2026-12-30): 10 USD in total on Modal, T4 GPUs.
- Spent: 6.17 USD (grid 5.76, graphs 0.33, pilots 0.05, intervals 0.03).
- One run: 7 to 8 minutes on a T4 (4 to 5 s per epoch), about 0.09 USD with CPU and memory.
- `--time 00:13:00` limited the worst case for 66 runs to about 9.3 USD.
- EXP-037 uses the same Modal account and volume. We use at most 8 of the 10 GPUs.

## Decisions (2026-12-30)

- 100 epochs and `stopping_step = 100`: equal training length. In EXP-035 at learning rate
  0.001, the longest runs still improved at epochs 75 and 88. We planned 150 epochs first and
  used 100 to stay well below the cost limit.
- Learning rate 0.001 only, without L2: in EXP-035, L2 1e-4 changed the results very little.
- Weights 0.001 and 0.003 are new. Weight 0.01 connects the grid to EXP-035.
- One run per GPU. Three runs on one T4 needed 8.7 s per epoch and not 3.7 s. This saves
  about 20% of GPU time, but a stopped call can restart its neighbours.

## Graphs

One CPU job per profile filled the graph cache on the Modal volume (`/runs/cache`) with
`cached_graph`. The runs only loaded these graphs. All 11 graph hashes are equal to the hashes
in the EXP-035 records.

## Runs

- Pilots: W&B groups `pilot-038-t4-x1` and `pilot-038-t4-x3` (8 epochs, no result).
- Grid: W&B group `038-movies-mf-equal-length`. MF and MiniLM ran on commit `7c6feac`, the
  other variants on `ef6c449`. `src/` is the same in both.
- Modal preempted two runs (`movies_all36`, weight 0.003 seed 42 and weight 0.01 seed 0) and
  restarted them. W&B shows each of them also as a crashed run.
- `intervals.py` ran on `0ed8560` in a Modal CPU container with the same image and the volume as
  `$RECSYSUP_RUNS`.

## Checks

- All 66 runs: 100 epochs, device `cuda`, clean tree, one evaluation identity.
- EXP-035 contains 24 of the 66 cells (MF and weight 0.01, learning rate 0.001, no L2). Their
  curves are identical in all common epochs.
- `intervals.py` reproduces VALID NDCG@10 of every run from its checkpoint.

## Review

An independent agent reviewed the Modal launch code before the grid started. We fixed its two
main findings: runs now stop before the Modal limit, and the graph cache was checked for the
keys of the GPU runs.
