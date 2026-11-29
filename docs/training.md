# Training

## Data

Prepare your own data and fixed splits. RecBole loads the prepared files and maps IDs.
Use `.inter` files for interactions and `.user` or `.item` files for side features.
Add a loader or sampler adapter when the research method requires one.
Build profiles from training data only. Align profile rows with the model's user IDs.

## Commands

Use `just train-config <config>` with a TOML run configuration.
Set the RecBole model name in `[model]`. Put its settings in `[model.params]`.

For a RecBole YAML file, use:

```bash
python -m recsysup.training.recbole_run \
  --model BPR --config configs/recbole/bpr.yaml \
  --experiment 002-pemf-cd-text-similarity --variant mf \
  --protocol amazon-instruments-recbole-v1 --protocol-version 1 \
  --dataset-version v1
```

The generic runner supports Torch recommenders. It does not support decision-tree checkpoints.
Each run records its configuration, data hashes, environment, checkpoint and metrics.

## Model extensions

Override `calculate_loss()` to add a loss component. RecBole Trainer performs optimization.
Register the class in `training.recbole_run.resolve_model`.
Change prediction methods only when the architecture requires it.

- `ProfileBPR` adds sampled squared L2 and an optional profile penalty.
- `PairwiseProfileBPR` adds the same L2 term and a penalty between user pairs.
  It sends gradients to both ends of each pair. It does not change `ProfileBPR`.
- `ProfileLightGCN` adds a profile penalty to propagated user vectors.
  Set `require_pow=true`. Set `reg_weight=2*l2` for the project's sampled squared L2 scale.

Set `profile_neighbours` to an NPZ file with `indices`, `weights` and `user_tokens`.
Tokens must match the RecBole user map. Graph buffers are saved in the model checkpoint.
Current profile models use static profiles. Put a trainable profile encoder in the model.
Use a trainer extension for scheduled profile updates.

## Execution

The fixed research runners use native full ranking with history masks.
Native top-k handles ties. Fixed protocols report metrics to 12 decimal places.
RecBole accepts equal validation scores and stops when the counter exceeds `stopping_step`.
The dedicated SASRec workflow is deferred to a separate review.

Run one trainer per process. TensorBoard writes relative to the run directory.
Load only trusted checkpoints. Fixed runners verify model settings, ID maps and training data.
Checkpoint loading restores evaluation weights. It does not provide exact training continuation.
Use archived source for historical checkpoints and protocols.

The [mixed-feature experiment](../research/experiments/011-mixed-profiles/README.md)
shows how to build TRAIN-only profiles and a graph from ordinal and categorical
probability distributions. Its runner maps graph tokens to RecBole user IDs.
