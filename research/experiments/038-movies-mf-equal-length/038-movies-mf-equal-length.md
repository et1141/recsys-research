# 038 · Movies: MF with an equal training length

**Status:** running, 2026-12-30.

**TL;DR:** We train the MF variants of EXP-035 again at learning rate 0.001. Every run now has
the same number of epochs, and we also test smaller profile weights.

## Question

Does a profile penalty improve MF on Movies 2014 when all runs train equally long? Do JEV
profiles help when their weight is below 0.01?

## Why

- In EXP-035, early stopping ended the runs at learning rate 0.001 after 15 to 99 epochs. This
  changed the differences between the profiles.
- In EXP-035, the best profile weight (0.01) was the smallest one that we tested.

Source: the run records of EXP-035 (W&B group `035-movies-pre2013-mf`).

## Compared variants

- **MF:** no profile.
- **MiniLM:** profiles from review text embeddings.
- **JEV:** four feature sets (core 12, core 12 with the add-on, keep 4, all 36).
- **Controls:** MiniLM and all 36 with profiles shuffled between users.

Weights: 0.001, 0.003 and 0.01. Seeds: 0, 1 and 42. Every run trains for 100 epochs at learning
rate 0.001 without L2. We report the best validation epoch. This gives 66 runs.

## Limits

- The split has no test rows (training before 2012, validation in 2012). The results are
  validation results only.
- Three seeds can show only clear differences.
- Compare variants at the same weight. The best of three weights gives a profile an advantage
  over MF, which has only one setting.
- Core 12, core 12 with the add-on and keep 4 have no shuffled control.

## Done when

- [ ] All 66 runs are finished.
- [ ] A table shows each variant and weight against MF with the same seed.
- [ ] MiniLM and all 36 are also compared with their shuffled controls.

## References

- [EXP-035 grid](../035-movies-pre2013-mf/spec.toml)
- [Training and experiments](../../../docs/training.md)
