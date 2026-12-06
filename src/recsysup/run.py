"""Train and evaluate one cell; record it locally and in W&B.

Record ``<runs_root>/<experiment>/<run_key>/record.json`` (written atomically):
``{"run_key", "job_type": train|explore, "status": running|finished|failed,
"config": <flat W&B config>,
"summary": <flat W&B summary>, "wandb": {mode, id, url} | null, "started_at",
"ended_at", "error"}``. A W&B run carries the same config and summary, so a
``RunIndex`` returns one record shape from either source. A run is done when it
finished, ``summary.done`` is true, its job type is ``train`` and it is not a
smoke run (``recsysup train`` writes ``explore`` runs; they are never done).
"""

import json
import math
import os
import re
import sys
import tempfile
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

from recsysup.methods import METHODS, model_class
from recsysup.spec import Cell
from recsysup.tracking import provenance
from recsysup.training import engine

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED_TAGS = {"invalid", "legacy", "smoke", "explore"}


def runs_root() -> Path:
    return Path(os.environ.get("RECSYSUP_RUNS") or ROOT / "runs")


# Boundaries to the data and profile modules (lazy; replaced by fakes in tests).
def load_split(name):
    from recsysup.datasets import load_split

    return load_split(name)


def dataset_entry(name):
    from recsysup.datasets import DATASETS

    return DATASETS[name]


def build_view(stage, kind, directory, model, params):
    from recsysup.views import build_view

    return build_view(stage, kind, directory, model, params)


def train_contexts(native, max_len):
    from recsysup.views import train_contexts

    return train_contexts(native, max_len)


def build_graph(profile, stage, entry, *, cache_dir, device):
    from recsysup.profiles import build_graph

    return build_graph(profile, stage, entry, cache_dir=cache_dir, device=device)


def write_json(path: Path, value: Any) -> None:
    """Atomic write: concurrent readers never see a partial record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8"
    ) as stream:
        json.dump(value, stream, indent=2, default=str)
        stream.write("\n")
    os.replace(stream.name, path)


def flatten(value: dict, prefix: str) -> dict[str, Any]:
    out = {}
    for key, item in value.items():
        if isinstance(item, dict):
            out.update(flatten(item, f"{prefix}.{key}"))
        else:
            out[f"{prefix}.{key}"] = item
    return out


def wandb_config(cell: Cell, identities: dict) -> dict[str, Any]:
    """Flat keys for W&B filters and grouping."""
    config = {
        "experiment": cell.experiment,
        "dataset": cell.dataset,
        "stage": cell.stage,
        "method": cell.method,
        "variant": cell.variant,
        "profile": cell.profile_name,
        "cell_id": cell.cell_id,
        "run_key": cell.run_key,
        "seed": cell.seed,
        "smoke": cell.smoke,
    }
    if cell.stage == 2:
        config.update(selection_sha=cell.selection, epochs=cell.epochs)
    config.update(flatten(cell.params, "params"))
    config.update(flatten(cell.profile_spec or {}, "profile_spec"))
    return {**config, **identities}


TRAINING_KEYS = ("epochs", "train_batch_size", "learning_rate", "weight_decay")


def hparams(config, base: str, params: dict) -> dict[str, Any]:
    """Resolved values of the native model's keys, training keys and spec params."""
    import recbole
    import yaml

    path = Path(recbole.__file__).parent / "properties" / "model" / f"{base}.yaml"
    keys = {*(yaml.safe_load(path.read_text()) or {}), *TRAINING_KEYS, *params}
    return {f"hparams.{key}": config[key] for key in sorted(keys) if key in config}


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"versions.python": sys.version.split()[0]}
    for name in ("recbole", "torch", "numpy", "wandb"):
        try:
            out[f"versions.{name}"] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[f"versions.{name}"] = None
    return out


def slurm_gpu() -> str | None:
    """Under Slurm, the single allocated GPU (007 check); otherwise None."""
    if not os.environ.get("SLURM_JOB_ID"):
        return None
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    uuid = r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    if not re.fullmatch(rf"(?:[0-9]+|{uuid})", visible):
        raise RuntimeError("Slurm CUDA_VISIBLE_DEVICES must identify exactly one GPU")
    return visible


@contextmanager
def hidden_argv():
    """RecBole 1.2 Config reads ``--key=value`` from sys.argv with top priority."""
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        yield
    finally:
        sys.argv = argv


def check_parameters(model, initial: dict) -> None:
    for name, parameter in model.named_parameters():
        if not parameter.detach().isfinite().all():
            raise FloatingPointError(f"parameter {name} is not finite")
    if same := [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and bool((p.detach() == initial[name]).all())
    ]:
        raise RuntimeError(f"parameters never updated: {same}")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def run_cell(
    cell: Cell,
    *,
    runs_root: Path,
    wandb_mode: str = "disabled",
    executor: str = "local",
    max_seconds: float | None = None,
    export: bool = False,
) -> dict:
    """The only training entry point. Re-runs the cell even if a record exists."""
    import torch
    import wandb

    if cell.explore and cell.stage != 1:
        raise ValueError("exploration runs evaluate VALID only (stage 1)")
    method = METHODS[cell.method]
    run_dir = Path(runs_root) / cell.experiment / cell.run_key
    path = run_dir / "record.json"
    if path.exists():  # keep earlier attempts as evidence
        old = json.loads(path.read_text(encoding="utf-8"))
        os.replace(path, run_dir / f"record-{old['started_at'].replace(':', '')}.json")
    record: dict[str, Any] = {
        "run_key": cell.run_key,
        "job_type": "explore" if cell.explore else "train",
        "status": "running",
        "config": wandb_config(cell, {"executor": executor}),
        "summary": {},
        "wandb": None,
        "started_at": _now(),
        "ended_at": None,
        "error": None,
    }
    write_json(path, record)
    tracker = None
    try:
        visible = slurm_gpu()
        split = load_split(cell.dataset)
        stage = split.stage(cell.stage)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        graph = None
        if cell.profile_spec is not None:
            graph = build_graph(
                cell.profile_spec,
                stage,
                dataset_entry(cell.dataset),
                cache_dir=Path(runs_root) / "cache",
                device=device,
            )
        runtime: dict[str, Any] = {"seed": cell.seed}
        if cell.stage == 2:
            runtime["epochs"] = cell.epochs
        if cell.smoke:
            runtime["epochs"] = 1
        if visible is not None:
            runtime["gpu_id"] = visible  # RecBole rewrites CUDA_VISIBLE_DEVICES
        with tempfile.TemporaryDirectory(dir=run_dir) as view_dir:
            engine.seed(cell.seed)
            with hidden_argv():
                native = build_view(
                    stage,
                    method.view,
                    Path(view_dir),
                    method.base,
                    {**cell.params, **runtime},
                )
            if visible is not None and os.environ["CUDA_VISIBLE_DEVICES"] != visible:
                raise RuntimeError("RecBole changed the Slurm GPU allocation")
            engine.seed(cell.seed)
            model = model_class(method)(native.config, native.dataset)
            model = model.to(native.config["device"])
            if graph is not None:
                model.set_neighbours(*graph.aligned(native.user_tokens))
                if method.sequential:
                    length = native.config["MAX_ITEM_LIST_LENGTH"]
                    model.set_train_contexts(*train_contexts(native, length))
            engine.seed(cell.seed)
            initial = {n: p.detach().clone() for n, p in model.named_parameters()}
            git = provenance.git_state(ROOT)
            identities = {
                "manifest_sha256": split.manifest_sha256,
                "eval_identity": native.eval_identity,
                "graph_sha256": graph and graph.info["graph_hash"],
                "git_commit": git["commit"],
                "git_dirty": git["dirty"],
                "executor": executor,
                "device": str(native.config["device"]),
                **versions(),
                **hparams(native.config, method.base, cell.params),
            }
            record["config"] = wandb_config(cell, identities)
            write_json(path, record)
            tracker = wandb.init(
                project=os.environ.get("WANDB_PROJECT", "recsysup"),
                group=cell.experiment,
                job_type=record["job_type"],
                name=cell.name,
                config=record["config"],
                tags=[t for t in ("smoke", "explore") if getattr(cell, t)],
                dir=run_dir,
                mode=wandb_mode,
            )
            tracker.define_metric("epoch")
            tracker.define_metric("*", step_metric="epoch")
            record["wandb"] = {
                "mode": wandb_mode,
                "id": tracker.id,
                "url": getattr(tracker, "url", None),
            }

            with (run_dir / "epochs.jsonl").open("w", encoding="utf-8") as log:

                def on_epoch(row):
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    tracker.log(row)

                result = engine.fit(
                    native,
                    model,
                    run_dir,
                    stage=cell.stage,
                    on_epoch=on_epoch,
                    max_seconds=max_seconds,
                    export=export,
                )
        check_parameters(model, initial)
        summary = {
            **result["metrics"],
            "best_epoch": result["best_epoch"],
            "epochs_completed": result["epochs_completed"],
            "truncated": result["truncated"],
            "elapsed_seconds": result["elapsed_seconds"],
        }
        if graph is not None:
            # build_graph computes leakage with the exact profile review times.
            leakage = graph.info["future_leakage"]
            summary.update({f"future_leakage/{k}": v for k, v in leakage.items()})
            summary.update({f"graph/{k}": v for k, v in graph.info["stats"].items()})
        if not all(math.isfinite(v) for v in result["metrics"].values()):
            raise FloatingPointError("non-finite evaluation metric")
        # Summary is set from the restored checkpoint, never from history; done last.
        for key, value in summary.items():
            tracker.summary[key] = value
        tracker.summary["done"] = True
        record.update(status="finished", summary={**summary, "done": True})
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        (run_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        if tracker is not None:
            tracker.finish(exit_code=0 if record["status"] == "finished" else 1)
        record["ended_at"] = _now()
        write_json(path, record)
    return record


class RunIndex(Protocol):
    def records(self, experiment: str) -> dict[str, dict]:
        """run_key -> record with keys config, summary, status (done|running|failed)."""
        ...

    def done_keys(self, experiment: str) -> set[str]: ...


def _done_keys(index: RunIndex, experiment: str) -> set[str]:
    return {k for k, r in index.records(experiment).items() if r["status"] == "done"}


class LocalIndex:
    def __init__(self, root: Path):
        self.root = Path(root)

    def records(self, experiment: str) -> dict[str, dict]:
        out = {}
        for path in sorted((self.root / experiment).glob("*/record.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("job_type") != "train" or record["config"].get("smoke"):
                continue
            done = record["status"] == "finished" and record["summary"].get("done")
            status = "done" if done else record["status"]
            out[record["run_key"]] = {**record, "status": status}
        return out

    def done_keys(self, experiment: str) -> set[str]:
        return _done_keys(self, experiment)


class WandbIndex:
    """Finished W&B runs of the experiment group (needs ``--wandb online``)."""

    def __init__(self, api=None, project: str | None = None):
        self.api = api
        self.project = project or os.environ.get("WANDB_PROJECT", "recsysup")

    def records(self, experiment: str) -> dict[str, dict]:
        if self.api is None:
            import wandb

            self.api = wandb.Api(timeout=60)
        api = self.api
        entity = os.environ.get("WANDB_ENTITY")
        path = f"{entity}/{self.project}" if entity else self.project
        out: dict[str, dict] = {}
        for run in api.runs(path, filters={"group": experiment}):
            key = run.config.get("run_key")
            if (
                not key
                or run.job_type != "train"
                or set(run.tags or ()) & EXCLUDED_TAGS
            ):
                continue
            summary = dict(run.summary_metrics)
            if run.state == "finished" and summary.get("done") is True:
                status = "done"
            else:
                status = "running" if run.state == "running" else "failed"
            if key in out and out[key]["status"] == "done":
                continue  # runs are newest first; keep the newest done run
            out[key] = {
                "run_key": key,
                "status": status,
                "config": dict(run.config),
                "summary": summary,
                "wandb": {"id": run.id, "url": run.url},
            }
        return out

    def done_keys(self, experiment: str) -> set[str]:
        return _done_keys(self, experiment)


def index_for(wandb_mode: str, root: Path | None = None) -> RunIndex:
    return WandbIndex() if wandb_mode == "online" else LocalIndex(root or runs_root())
