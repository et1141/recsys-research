# 011 — Working state

## Progress

- 2026-11-29: Drafted from the researcher's request to compare top-K and threshold neighbourhoods, weighting rules, and a shared implementation for MF/LightGCN and future methods.
- Phase: clarifying the run plan; implementation is complete and independently approved. User authorized implementation on PR #3 (`fix/lightgcn-loss-diagnostics`) on 2026-11-29. The live pull-request head matched local worktree HEAD `10aa0180ee54ebf6151d39c8ca747279b0fcd9ea` before edits.
- Worktree: `C:/Users/adria/recsys-research-lightgcn`. Preserve unrelated changes in the main workspace. Keep this note in the researcher's current `research/011-neighbour-selection` location.
- Next action: finish the cluster run contract and queue its finite variant list after CUDA pilot review. The researcher has authorized university-cluster training, requested no financial estimate, and requested local results without W&B uploads. Use W&B offline to retain later sync support. Grid agreed 2026-11-29 (122 runs, seed 0): λ∈{0.01,0.03} × K∈{10,20,50}, τ∈{0.6,0.7,0.8}, all selection/weighting combinations for MF and LightGCN (120) plus one no-profile baseline per model (2). Queue order: baselines, threshold-only, top-K only, top-K+threshold; each λ=0.03 run follows its λ=0.01 pair. This batch is a single-seed screen, not evidence: confirm 3-4 validation-selected variants plus baselines on seeds 1-4 and a shuffled control before any claim. Profile source: 002 `a209efd3` MiniLM `profiles.npz` (SHA-256 `6e71f06b6968132edde57b16cd3e7899c0006f61e112da7f4718ea27c6b17562`); dataset `amazon-instruments-v1-draft`.

## Runs

- 2026-11-29: Queued on `opus` from clean checkout `c761e9e` at `/Ziob/333490/recsys-research-011` (data in its ignored `data/processed`). Outputs, graphs, configs, logs: `/Ziob/333490/recsys-research/research/experiments/011-neighbour-selection/`. Graph job `19924` (student-cpu), training array `19925_[0-121%2]` (student-nvidia, 1 GPU, 3 h cap per task, afterok on graphs). W&B offline; no automatic retries; no active supervision after the session ended.
- No separate CUDA pilot ran; array tasks 0-1 (baselines) are the first GPU check. Setup ran `uv sync --frozen` and `plan.py` on the login node because of a submission quoting error; no training ran there.
- Hyperparameters: bpr.yaml base (lr 0.001, batch 1024, max 300 epochs, patience 10, valid NDCG@10), embedding 64, MF `l2=1e-4`, LightGCN 3 layers with `require_pow=true`, `reg_weight=2e-4`.
- Graph statistics: τ=0.6 cosine has 43.0M edges, median degree 1251, max 11319, 457 isolated users, 517 MB CSR. τ=0.8 has 0.30M edges and 13200 of 20328 users isolated.

## Protocol review

- 2026-11-29: Independent read-only review approved the implementation-only phase against target source `10aa018` and the original local 011 draft. No tests or training were run during that review.
- Required acceptance checks: all-user threshold selection; compact storage and bounded aggregation; full neighbour gradients; strict legacy checkpoint loading; installed empty-graph support; exact ordered user IDs; graph/profile provenance; explicit precision; unchanged historical cache guards.
- Reviewed source draft SHA-256: `7765f573cb0a6b33647d5107bf6aa8f39a77d2f8ed8b7def452f2cdf86bcd43f`.
- Training remains outside this review. Dataset, tuning and execution budget are unresolved.

## Implementation verification

- Final checks: 177 selected tests passed; four existing training-based tests were deselected. The checks cover graph selection, model loading, loss/gradients, checkpoints, and historical graph/cache paths. Root reran this suite after the final typing fixes: 177 passed in 16.69 seconds. Ruff, targeted Pyright (0 errors/warnings) and whitespace checks passed.
- Command (root workspace Python environment, `PYTHONPATH` set to this worktree's `src`): `python -m pytest tests/unit/test_profile_neighbours.py tests/unit/test_recbole_run.py tests/unit/test_text_profiles.py tests/unit/test_profile_cache.py tests/unit/test_ranking_run.py tests/unit/test_ranking.py tests/unit/test_lightgcn.py -q -k 'not native_training_checkpoint and not native_train_rejects_expired_budget and not lightgcn_native_checkpoint'`.
- Independent implementation review approved the final source. It verified 79 graph tests plus 28 selected existing tests, complete MF/LightGCN loss and parameter-gradient equivalence, and a high-degree CPU backward with no edge-by-dimension activation. Two findings were repaired and independently rechecked: incomplete/contradictory graph metadata and noncanonical checkpoint index dtypes. No findings remain for implementation; training results and CUDA behaviour are unverified.
- Reviewed raw SHA-256: builder `9d2afb6f8dcba222e43a276b66a70867d93285a2cbbf8730abb8ccdd7525d1d5`; model `52011c437c13c6664b3a92b8a45f3d8150f6e45b5ad54ed545a7ac1570cdeb7f`; ranking validation `73cd24a9f5794d850a749861d30d6dc7cb04d42fbcad9866c49696ec70b8cff9`; native loader `629f04c78d791e865c2734d3d470d3a018eaf809c643937559682114d65068ae`; graph tests `71c822a78f6d7a6739b7340995a6d20ac4c05361b63e206be11272c87cef0e20`. Git normalizes CRLF to LF; compare normalized content when checking committed blobs.
- The method overview also passed an independent document-fidelity review. Read-only W&B API verification found five historical 006 LightGCN runs, the project workspace URL, and zero reports. The overview links the workspace without claiming a dedicated comparison report.
- No experimental training, real-data all-pairs graph construction, GPU validation, or recommendation-quality evaluation has been performed for 011.

## Baseline implementation evidence (`10aa018`)

- `src/recsysup/data/text_profiles.py::cosine_neighbours` constructs exact positive-cosine top-K neighbours (default 20), excludes self, breaks ties by ascending user ID, and normalizes cosine weights per row.
- `src/recsysup/data/neighbour_threshold.py::threshold_neighbours` filters existing candidates with raw FP64-normalized cosine >= threshold, then renormalizes their existing weights. It introduces no replacement candidates and cannot recover users outside the original top-K.
- `src/recsysup/training/ranking_run.py` restricts its threshold option to LightGCN profile variants. The pinned historical real-profile graph is checked as a 20-column artifact; do not silently reinterpret historical contracts or caches as general graph configurations.
- `src/recsysup/models/profile.py` shares `ProfileLoss` between MF (`ProfileBPR`) and LightGCN (`ProfileLightGCN`). Its `similarity_penalty` averages squared distance to the weighted neighbour mean over unique nonempty batch anchors, with full neighbour gradients. MF uses its learned user table; LightGCN uses final propagated user vectors.
- `src/recsysup/training/recbole_run.py::_load_neighbours` already loads model-independent NPZ arrays with exact `user_tokens` alignment. It records the graph hash and installs graph buffers through `set_neighbours`.
- Baseline graph consumers use rectangular `[n_users, n_neighbours]` arrays. An unrestricted threshold graph has variable degree; naive padding to its largest degree can waste substantial memory, and batch neighbour-vector gathering can also be large.

## Implementation choices

- New module: `src/recsysup/data/profile_neighbours.py`. Build CSR arrays (`indptr`, `indices`, `weights`) from existing profiles. Keep `text_profiles.py` and historical graph recipes unchanged.
- New recipe: FP64 normalized cosine for selection and weighting, then FP32 stored weights. This is a new versioned recipe, not a claim of bitwise equality to historical FP32 top-K near ties.
- Shared model aggregation uses sparse matrix multiplication. It produces a user-by-embedding mean matrix without an edge-by-embedding gather.
- Generic RecBole loading accepts both graph formats. New artifacts use format `profile-csr-v1`; legacy dense buffers remain readable.

## Shared interface

Use a small data-layer function, with selection and weighting as independent options:

```python
build_neighbours(
    profiles,
    *,
    selection="topk",  # topk | threshold | topk_threshold
    k=20,
    threshold=None,
    weighting="cosine",  # cosine | uniform
)
```

Resolve option semantics before implementation: topk requires positive K and no threshold; threshold requires a threshold and no K; topk_threshold requires both. The example shows compatibility defaults; threshold-only calls must explicitly use `k=None`. Reject contradictory options instead of ignoring them.

The module owns profile normalization, raw-cosine selection, deterministic ordering, exclusions, and row-normalized weights. Training runners prepare/save a graph once; models consume the graph and do not implement selection strategies. No class hierarchy, registry, trainable encoder, or dynamic graph is needed for this proposal.

Report graph sizes before training. Do not silently cap threshold-only degree to fit a memory limit. Check both graph storage and aggregation memory; preserve gradients, ID alignment, checkpoint reconstruction, and empty-row behavior.

Persist the profile source/hash, exact user tokens, builder version, selection options, weighting rule, threshold comparison/precision, graph hash, and coverage statistics. Reuse identical graph artifacts across MF/LightGCN when their ID mappings match. Shuffled controls must permute profiles and rebuild selection/weights using the same recipe, not shuffle only the final weights. Preserve historical cached graphs and their recipe/hash guards.

## Unresolved experiment contract

- Dataset/version/split and profile representation: reuse an agreed fixed source across variants; do not mix MiniLM and JEV feature changes in this comparison. No source chosen yet.
- Candidate K/threshold grid, matched training seeds, permutation seeds, lambda search, tuning/control allocation, checkpoint settings, and reporting protocol: proposed in the ticket, not yet accepted. Do not use historical test scores to choose a threshold.
- Cluster preflight: SSH alias `opus` reaches login host `cymes`; use SLURM, not login-node compute. User QoS permits two concurrent jobs/nodes. GPU and CPU partitions have a 48-hour ceiling; explicit per-job caps and CUDA pilot checks remain to be recorded. No automatic retries are planned. 006's historical paid authorization does not transfer to this experiment.
- Protocol and implementation reviews cover implementation only, not a future training grid or result claim.

## Required verification after implementation

- Check each selection/weighting combination against a small independently calculated example, including threshold equality, no eligible users, fewer than K neighbours, self/padding/missing profiles, and deterministic ties.
- Verify the compatibility top-20 cosine output and loss/gradients against the existing recipe; preserve historical artifacts rather than overwrite them.
- Verify that threshold-only can retain more than K neighbours and that topk_threshold cannot; uniform weights must be assigned after filtering.
- Exercise actual MF and LightGCN graph loading, ID-map rejection, shared mean-loss gradients, and checkpoint restoration. If graph representation changes, verify numerical/gradient equivalence on the same graph.
