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
Fixed-split LightGCN reports `train/bpr` and `train/l2_weighted` in `epochs.jsonl`
and the epoch callback. With an active profile penalty it also reports
`train/profile_raw` and `train/profile_weighted`.
Each value sums the batch means for that epoch, as RecBole does for `train/loss`.
The BPR, weighted L2 and weighted profile values add up to `train/loss`
up to floating-point rounding.

The dedicated SASRec workflow is deferred to a separate review.

Run one trainer per process. TensorBoard writes relative to the run directory.
Load only trusted checkpoints. Fixed runners verify model settings, ID maps and training data.
Checkpoint loading restores evaluation weights. It does not provide exact training continuation.
Use archived source for historical checkpoints and protocols.

## Shared profile graphs

Build a graph from an existing training-only, aligned `profiles.npz` with
`profiles` and `user_tokens` arrays. This command does not encode text or train a
model. Write each graph to a new file; the command refuses to overwrite files.

```powershell
python -m recsysup.data.profile_neighbours profiles.npz top20.npz
python -m recsysup.data.profile_neighbours profiles.npz threshold.npz --selection threshold --threshold 0.7
python -m recsysup.data.profile_neighbours profiles.npz capped.npz --selection topk_threshold --k 20 --threshold 0.7 --weighting uniform
```

Selection options are `topk` (default K=20), `threshold` (all eligible users,
without a cap), and `topk_threshold`. Weights are `cosine` (default) or `uniform`,
assigned after selection. Every strategy excludes self, padding ID 0, zero
profiles and nonpositive cosine. Threshold comparisons are inclusive on raw
cosine. Ties use ascending internal user ID. The Python `build_neighbours` API
requires `k=None` for threshold-only selection and `threshold=None` for top-K.

The versioned compact NPZ contains `indptr`, one-dimensional `indices` and
`weights`, exact `user_tokens`, and JSON `metadata`. Metadata records the source
file SHA256, options, FP64 cosine / FP32 weight precision, degree quantiles,
coverage, isolated users, edge count and CSR storage bytes. FP64 normalized
cosines can differ near rounding boundaries from the historical FP32 top-K
recipe. The historical builder, pinned artifacts and ranking-run guard retain
their original behavior. New graphs do not replace those artifacts.

Set the same `profile_neighbours` path in the generic RecBole configuration for
`ProfileBPR` and `ProfileLightGCN`, with nonzero `similarity_weight`. The loader
accepts compact graphs and historical rectangular NPZ arrays. It checks token
alignment, validates graph structure and row normalization, and records the
artifact SHA256 and compact metadata in `profile-identity.json`. Both models
checkpoint their graph buffers; strict loading accepts historical dense buffers.

Compact graphs use sparse matrix multiplication to form weighted neighbour
means, with full neighbour gradients. The unchanged penalty averages squared
Euclidean distances over unique batch anchors with nonempty rows. An installed
empty graph gives zero penalty; an absent graph with active weight is an error.
Storage is O(edges + users), aggregation uses O(edges + users * embedding size),
and graph construction uses a `--block-size` by users FP64 similarity block.
Construction still performs all-pairs comparisons and threshold graphs can
have quadratic edge counts. The CLI reports graph storage, not a peak-memory
benchmark. Agree data, grid and resource budget before real-data construction or
training. Checkpoint restore provides evaluation restoration, not exact training
continuation.
