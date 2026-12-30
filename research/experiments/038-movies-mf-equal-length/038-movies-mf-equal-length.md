# 038 · Movies: MF with an equal training length

**Status:** done, 2026-12-30.

**TL;DR:** MiniLM profiles improve MF by 5.0% and 6.7% in VALID NDCG@10 (weights 0.001 and 0.003)
when all runs train for 100 epochs. The gain comes from the review content: shuffled profiles
make MF 9 to 17% worse. No JEV feature set improves MF at any weight.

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

## Results

Change in VALID NDCG@10 against MF (0.00942) in %, mean of 3 seeds, with 95% intervals. Bold: the
interval does not contain zero.

| Profile | Weight 0.001 | Weight 0.003 | Weight 0.01 |
|---|---|---|---|
| MiniLM | **+5.0 [+0.7, +9.7]** | **+6.7 [+1.3, +12.4]** | +3.9 [−2.6, +10.9] |
| MiniLM shuffled | **−8.9 [−12.9, −4.8]** | **−12.6 [−17.1, −8.0]** | **−17.0 [−22.0, −11.6]** |
| JEV all 36 | −2.7 [−7.2, +2.1] | −5.1 [−10.2, +0.3] | **−9.8 [−15.2, −4.0]** |
| JEV all 36 shuffled | **−10.9 [−14.6, −7.2]** | **−14.7 [−18.8, −10.4]** | **−19.6 [−24.4, −14.8]** |
| JEV core 12 | −1.6 [−6.1, +3.2] | −3.7 [−9.1, +2.1] | **−8.5 [−14.1, −2.6]** |
| JEV core 12 + add-on | −1.5 [−6.3, +3.4] | −3.7 [−9.0, +1.8] | **−7.2 [−13.0, −1.1]** |
| JEV keep 4 | **−6.3 [−10.0, −2.7]** | **−10.5 [−14.9, −6.1]** | **−17.2 [−22.1, −12.0]** |

![VALID NDCG@10 of MF with each profile and weight](figures/valid.png)

- **Both profile types carry user information.** MiniLM is 15 to 25% above its shuffled control
  and JEV all 36 is 9 to 12% above its control. For JEV this only makes up for a part of the
  loss that the penalty causes.
- **JEV is below MiniLM.** Every JEV set is 6 to 20% below MiniLM at the same weight, and no
  interval contains zero. At weight 0.001, core 12, core 12 with the add-on and all 36 are too
  close to MF to see a difference.
- **Small weights are better.** The best weight is 0.003 for MiniLM and 0.001 for JEV. EXP-035
  tested only 0.01 and more.
- **The full ranking looks different.** Every real profile raises GAUC, from 0.794 to between
  0.800 and 0.821. The shuffled controls stay between 0.791 and 0.796. JEV improves the ranking
  of the full catalogue but not the top 10.
- **The choice of the best epoch adds a little.** At fixed epochs from 40 to 100, MiniLM with
  weights 0.001 and 0.003 is 2 to 5% above MF.

## Limits

- The split has no test rows (training before 2012, validation in 2012). The results are
  validation results only.
- The intervals resample users (paired, 10,000 draws, after the mean over seeds). They do not
  include the choice of the best of three weights. MF has only one setting.
- Only 6.5% of the users have a hit in the MF top 10 in at least one seed. The intervals are
  therefore wide.
- Core 12, core 12 with the add-on and keep 4 have no shuffled control.

## Files

- [`results.csv`](results.csv): one row per run.
- [`intervals.csv`](intervals.csv): all comparisons with intervals.

## References

- [EXP-035 grid](../035-movies-pre2013-mf/spec.toml)
- [Training and experiments](../../../docs/training.md)
