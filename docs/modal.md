# Modal execution for 001 and 002

This wrapper runs the existing `recsysup.training.ranking_run` entrypoint.
It uses one L40S GPU by default, with CPU request and limit both 8 physical
cores and memory request and hard limit both 16 GiB. It permits one container,
uses zero configured function retries, and scales idle containers down after
two seconds. Training subprocesses set `OMP_NUM_THREADS`, `MKL_NUM_THREADS`
and `OPENBLAS_NUM_THREADS` to 8. `--gpu L4` remains available.
Each invocation runs one variant. Current ranking runs retain development status
under `amazon-instruments-v4-recbole-draft`; validation-only runs or a nondefault
similarity weight use `amazon-instruments-v4-recbole-tuning-draft`.
See the [current RecBole protocol](../research/eval_protocol_single_run.md#current-recbole-v4-protocol).
Historical v2 runs and compatible cached profile sources retain their v2 identity.

No cloud execution is implied by installing dependencies or importing the script.
Authentication, an image build, GPU preflight, and training are separate actions.
An authenticated L40S preflight passed on source commit `1d0c1f8`, including
CUDA arithmetic, imports and all frozen input hashes (PyTorch 2.6.0+cu124,
CUDA 12.4). L40S was selected after the L4 invocation remained queued without
an available GPU. That preflight preceded the explicit CPU/memory limits.

## Account and secret

Authenticate with the intended Modal workspace and complete the GPU billing
setup. Then install the locked SDK locally:

```powershell
& .tools/uv/bin/uv.exe sync --locked --group remote
& .venv/Scripts/modal.exe setup
```

In the Modal dashboard, create the secret `recsysup-wandb` containing
`WANDB_API_KEY`. Add `WANDB_ENTITY` if the intended W&B destination requires it.
Keep credentials in the secret form. The wrapper never reads local `.env` files
or prints keys. The secret is required even for the disabled-tracking preflight.
Online runs use the `recsysup` W&B project and the repository's run conventions.

Alternatively, if credentials are already in the ignored local `.env`, run:

```powershell
& .venv/Scripts/python.exe scripts/modal_wandb.py
```

This helper sends only `WANDB_API_KEY` and optional `WANDB_ENTITY` and
`WANDB_BASE_URL`. Other dotenv keys are excluded, interpolation is disabled,
and values are never printed. It creates a named secret without overwriting an
existing one. The main Modal training wrapper does not load `.env`.

## Prepare the exact committed source

Use a clean, reviewed commit containing the wrapper, dependency lock, maintained
source and protocols. The wrapper rejects a dirty source tree. This gate keeps
the remote checkout aligned with the dependency image; it does not promote these
draft-protocol runs to official results. Do not commit merely to bypass a gate.

From the repository root, create a bundle of HEAD and its reachable committed
ancestry. Recreate it after changing commits:

```powershell
New-Item -ItemType Directory -Force .tools/modal-source | Out-Null
git bundle create .tools/modal-source/source.bundle HEAD
git bundle verify .tools/modal-source/source.bundle
```

Only `source.bundle` from that directory is mounted. A Git bundle contains
committed objects and refs, including tracked historical content; the local
`.git/config`, credential helpers, hooks, reflogs, untracked files and local
environment are not copied. Modal also includes the Python wrapper module.
Never add credentials to tracked source or history.

The container clones this bundle into an ephemeral checkout and verifies HEAD.
It imports maintained source from that checkout through `PYTHONPATH`. The image
uses Python 3.12 and `Image.uv_sync(frozen=True, extra_options="--no-dev", uv_version="0.13.7")` against
the local root. `uv_sync` does not install project metadata: `recsysup` package
metadata can therefore be absent in environment records, while the actual source
commit, source snapshot and lock hash remain recorded by the ranking entrypoint.
No local `.venv` is uploaded. Git checkout files stay outside persistent storage.

## Preflight and data upload (no training)

The first invocation uploads only the exact prepared manifest, its three split
files, and `data/raw/amazon-2018/Musical_Instruments_5.json.gz`:

```powershell
& .venv/Scripts/modal.exe run scripts/modal_train.py --mode preflight --upload-data
```

It verifies manifest SHA-256
`1d731847ea0f5ae6ef0693afe6972cec6c5ee7bb7bd0161010d24fadb64abb63`,
every split digest, and the raw-source digest locally and remotely. It does not
regenerate data. Remote preflight checks CUDA arithmetic and dependency imports,
then invokes the ranking command with `--help`. It does not encode reviews,
train a model, create a W&B run or evaluate ranking metrics. It still incurs a
Modal GPU invocation and possibly the initial image build. Its function timeout
is 600 seconds. Omit `--upload-data` on later invocations; existing uploads are
not overwritten automatically.

The named Volume `recsysup-ranking` holds:

- `/data/raw/amazon-2018/` and `/data/processed/amazon-instruments-v1-draft/`;
- `/data/processed/encoder-cache/` and `/huggingface/` for frozen encoder files;
- `/artifacts/<experiment-slug>/<run-id>/` for manifests, logs and outputs.

The checkout links these paths into the locations expected by `ranking_run`.
Artifacts are committed to the Volume in a `finally` block. A hard container
termination can prevent that final commit; inspect retained files after failures.
Modal may reschedule crashed containers despite zero configured function retries.
The one-container setting applies to one ephemeral app. The historical v2 plan
allowed one `mf`/001 app and one `mf-text`/002 app concurrently because their output
directories are disjoint, only 002 writes encoder caches, and fixed inputs stay
immutable. Do not upload, clean up, or run overlapping attempts of the same
variant during execution. Supervise aggregate spending across both apps.
Modal supports concurrent modifications to distinct files; same-file writes
use last-writer-wins semantics. Shared I/O can affect elapsed time.

## Historical v2 pilot and training examples

New runs require authorization and a budget in the current experiment ticket.
The v2 plan used one one-epoch MF pilot on the full fixed data and omitted a
separate text pilot to avoid duplicate review encoding. The pilot skips test
evaluation.

```powershell
& .venv/Scripts/modal.exe run scripts/modal_train.py --mode pilot --variant mf --max-seconds 300
```

The v2 plan called for reviewing the pilot before running each variant with
an explicit budget and online tracking:

```powershell
& .venv/Scripts/modal.exe run scripts/modal_train.py --mode train --variant mf --max-seconds 2700 --wandb online
& .venv/Scripts/modal.exe run scripts/modal_train.py --mode train --variant mf-text --max-seconds 2700 --wandb online
```

The second command runs experiment 002 in a separate invocation. Assess each
completed stage before starting the next; the wrapper does not launch it
automatically. Training uses the existing fixed settings,
validation selection and one restored-checkpoint test evaluation. Every restart
creates a new attempt; continuation/resume is not implemented.

The v2 plan authorized one shuffled control with cached profiles from accepted
run `a209efd3` on the same Volume. This command pins the profile bytes and
permutation seed and skips review encoding:

```powershell
& .venv/Scripts/modal.exe run scripts/modal_train.py --mode train --variant mf-text-shuffled --max-seconds 2700 --wandb online --profile-source-run a209efd3 --profile-source-sha256 6e71f06b6968132edde57b16cd3e7899c0006f61e112da7f4718ea27c6b17562 --shuffle-seed 0
```

The cache loader verifies source acceptance, data/config/encoder/recipe identity
and exact user-token alignment. Profile vectors and donor counts are permuted
only among profiled users; the mapping is saved and the same graph is rebuilt.
See the [control contract](../research/eval_protocol_single_run.md).

`--max-seconds` must be 1 through 7080. The existing supervisor enforces that
training/encoding budget. The Modal function allows a further 120 seconds for
checkout, data verification and artifact commit, with a maximum function timeout
of two hours. Scheduling, image build and local upload time are outside this
execution timeout. The historical v2 stage had a USD 5 budget, a USD 2–4
target, and a USD 30 account reserve for future experiments.
The 300-second MF pilot and two runs capped at 2700 seconds are runtime ceilings,
not a billing enforcement mechanism. Check actual usage between stages and stop
before exhausting the stage budget. Checkout, startup, storage, idle time and any
platform retries can add charges.

Download outputs without deleting cloud artifacts:

```powershell
& .venv/Scripts/modal.exe volume get recsysup-ranking /artifacts/001-pemf-cd-reproduction research/experiments/001-pemf-cd-reproduction/artifacts
& .venv/Scripts/modal.exe volume get recsysup-ranking /artifacts/002-pemf-cd-text-similarity research/experiments/002-pemf-cd-text-similarity/artifacts
```

Check download directory nesting before treating local files as the canonical
run records. Read `run.json` and `process.log`; a successful Modal return alone
does not establish scientific validity.

## API references

The wrapper follows Modal's current [image and uv_sync API](https://modal.com/docs/reference/modal.Image),
[GPU configuration](https://modal.com/docs/guide/gpu),
[CPU and memory resources](https://modal.com/docs/guide/resources),
[Volume persistence](https://modal.com/docs/reference/modal.Volume),
[timeouts](https://modal.com/docs/guide/timeouts), and
[retry semantics](https://modal.com/docs/guide/retries).
