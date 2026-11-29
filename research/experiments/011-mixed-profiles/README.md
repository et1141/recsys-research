# Run the mixed-feature experiment

Use Python 3.12 and the project dependencies.
The completed runs used the versions in [environment.txt](environment.txt).
They used PyTorch 2.6 with CUDA 11.8 on an RTX 3080.

The inputs are not in Git. You need the extraction SQLite file, the original
`Musical_Instruments_5.json.gz`, and the fixed split files with their manifest.
[Provenance](provenance.json) contains their identities.

## Method

Use one fixed extraction recipe with 18 features.
Keep the full probability distribution for each feature.
Average windows within a review. Then average reviews within each repeated-text
unit. Finally, average the units for each user. Use TRAIN evidence only.
Exclude text with no words from the profiles. Keep its MF interactions.

For each ordinal feature, use similarity `1 - W1 / 4`.
`W1` is the Wasserstein distance on the five levels, from 0 to 4.
For example, fixed scores 2 and 3 have similarity 0.75.
The method uses the full distributions, not only their expected scores.

For each categorical feature, use `sum(sqrt(p[c] * q[c]))` over known categories.
Do not include `unknown` or rescale the known probability mass.
Set the contribution to zero if `unknown` has the highest probability for either
user. Apply this rule to ties too.
Treat all eight `choice` features as nominal categories. This includes age,
household size, physical activity and travel frequency. The rule does not use
the natural order of these categories.

Average the 18 contributions with fixed weights of `1/18`.
Select the 20 other users with the highest positive similarity.
Break exact ties by user token. Normalize each row of weights to sum to one.
Users with no usable evidence have no incoming or outgoing edges.

`PairwiseProfileBPR` adds this loss for the unique users in each interaction batch:

```text
lambda * mean_u(sum_v(weight[u,v] * sum_d((U[u,d] - U[v,d])**2)))
```

Include users with no edges in the batch mean with a zero contribution.
Send gradients to both ends of each pair.
Keep the existing `ProfileBPR` model and its barycentre loss unchanged.

## Commands

Run these commands from the repository root after you install the package.
Set the three input variables to your local files.
All generated outputs stay in the ignored `artifacts` directory.

```bash
EXP=research/experiments/011-mixed-profiles
OUT="$EXP/artifacts/reproduction"
mkdir -p "$OUT"

python "$EXP/prepare.py" \
  --raw "$RAW_REVIEWS" --database "$FEATURE_DB" --split-dir "$SPLIT_DIR" \
  --protocol-source src/recsysup/data/amazon_magazine.py --output "$OUT/profiles"

python "$EXP/build_graph.py" \
  --profiles "$OUT/profiles/profiles.npz" \
  --metadata "$OUT/profiles/feature_metadata.json" --output "$OUT/graph.npz"

python "$EXP/run.py" train \
  --source src --data "$SPLIT_DIR" --dataset amazon-instruments-v1-draft \
  --graph "$OUT/graph.npz" --output "$OUT/profile-s0" \
  --l2 0.00001 --lambda 0.01 --seed 0 --device cuda:0
```

Use `--device cpu` for CPU execution.
Under Slurm, the runner preserves the assigned GPU visibility token.
It fails if CUDA was requested but is unavailable.
The runner trains and evaluates validation only.

To create the control graph, add `--shuffle-seed 11` to the graph command.
To train MF, omit `--graph` and use `--lambda 0`.
Use a new output directory for each run. Existing output directories are rejected.

For test evaluation, use the runner's `evaluate` command.
Supply `--checkpoint` and `--selection` in addition to the model arguments.
The selection JSON must contain the selected checkpoint's SHA256.
Freeze the selection before you evaluate test.
The `ProfileBPR` class alias in this runner preserves archived checkpoint names.
It uses the package's pairwise loss.

## Completed search

The runs used 64 factors, Adam at 0.001, batch size 1024, at most 300 epochs,
and stopping patience 10.
Seed 0 selected MF L2 from `{0.00001, 0.0001, 0.001}`.
At that fixed L2, it selected lambda from `{0, 0.0001, 0.001, 0.01, 0.1}`.
The selected settings then used seeds 1 and 2.
The control used training seed 0 and permutation seed 11.
The additional lambda 0.03 trial used validation and seed 0 only.
