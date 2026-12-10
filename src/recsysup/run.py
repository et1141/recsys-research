"""Train and evaluate one cell; record it locally and in W&B.

Record ``<runs_root>/<experiment>/<run_key>/record.json`` (written atomically):
``{"run_key", "job_type": train|smoke|explore, "status": running|finished|failed,
"config": <flat W&B config>, "summary": <flat W&B summary>,
"wandb": {mode, id, url} | null, "started_at", "ended_at", "error"}``. A W&B
run carries the same job type, config and summary, so ``local_records`` and
``wandb_records`` return one record shape. A run is done when it finished,
``summary.done`` is true and its job type is ``train``.
"""

import json
import math
import os
import re
import sys
import tempfile
import time
import traceback
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from recsysup.datasets import DATASETS, load_split
from recsysup.methods import METHODS, model_class, recbole_keys
from recsysup.profiles import build_graph
from recsysup.profiles.text import TEXT_ENCODERS
from recsysup.spec import Cell
from recsysup.tracking import provenance
from recsysup.training import engine
from recsysup.views import build_view, train_contexts

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED_TAGS = {"invalid", "legacy"}  # set by hand in the W&B UI


def runs_root() -> Path:
    return Path(os.environ.get("RECSYSUP_RUNS") or ROOT / "runs")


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
        "manifest_sha256": cell.manifest_sha256,
        "stage": cell.stage,
        "method": cell.method,
        "variant": cell.variant,
        "profile": cell.profile_name,
        "cell_id": cell.cell_id,
        "run_key": cell.run_key,
        "seed": cell.seed,
    }
    if cell.stage == 2:
        config.update(
            selection_sha=cell.selection,
            epochs=cell.epochs,
            n_cells_tuned=cell.n_cells_tuned,
        )
    config.update(flatten(cell.profile_spec or {}, "profile_spec"))
    config.update(flatten(cell.profile_inputs or {}, "profile_inputs"))
    return {**config, **identities}


TRAINING_KEYS = ("epochs", "train_batch_size", "learning_rate", "weight_decay")


def hparams(config, base: str, params: dict) -> dict[str, Any]:
    """Resolved values of the native model's keys, training keys and cell params
    (which include the method extras)."""
    keys = {*recbole_keys(f"model/{base}"), *TRAINING_KEYS, *params}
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


def encoder_device(torch) -> str:
    """Device for the frozen text encoder; Apple GPUs speed up laptop runs."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def run_cell(
    cell: Cell,
    *,
    runs_root: Path,
    wandb_mode: str = "disabled",
    executor: str = "local",
    max_seconds: float | None = None,
    save_topk: bool = False,
) -> dict:
    """The only training entry point. Re-runs the cell even if a record exists."""
    import torch
    import wandb

    started = time.monotonic()
    if pinned := os.environ.get("RECSYSUP_COMMIT"):
        git = provenance.git_state(ROOT)
        if git["commit"] != pinned or git["dirty"]:
            raise RuntimeError(
                f"the job pins commit {pinned}; checkout {ROOT} is at "
                f"{git['commit']}{' (dirty)' if git['dirty'] else ''}"
            )

    if cell.job_type != "train" and cell.stage != 1:
        raise ValueError(f"{cell.job_type} runs evaluate VALID only (stage 1)")
    method = METHODS[cell.method]
    run_dir = Path(runs_root) / cell.experiment / cell.run_key
    path = run_dir / "record.json"
    if path.exists():  # keep earlier attempts as evidence
        old = json.loads(path.read_text(encoding="utf-8"))
        os.replace(path, run_dir / f"record-{old['started_at'].replace(':', '')}.json")
    record: dict[str, Any] = {
        "run_key": cell.run_key,
        "job_type": cell.job_type,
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
        if split.manifest_sha256 != cell.manifest_sha256:
            raise ValueError("the prepared split differs from the cell's manifest")
        stage = split.stage(cell.stage)
        graph = None
        text_device = encoder_device(torch)
        if cell.profile_spec is not None:
            graph = build_graph(
                cell.profile_spec,
                stage,
                DATASETS[cell.dataset],
                seed=cell.seed,
                cache_dir=Path(runs_root) / "cache",
                device=text_device,
            )
            if graph.info["source"] != cell.profile_inputs:
                raise ValueError("profile inputs differ from the cell's identity")
        runtime: dict[str, Any] = {"seed": cell.seed}
        if cell.stage == 2:
            runtime["epochs"] = cell.epochs
        if cell.job_type == "smoke":
            runtime["epochs"] = 1
        if visible is not None:
            runtime["gpu_id"] = visible  # RecBole rewrites CUDA_VISIBLE_DEVICES
        with tempfile.TemporaryDirectory(dir=run_dir) as view_dir:
            engine.seed(cell.seed)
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
                if method.view == "sequences":
                    length = native.config["MAX_ITEM_LIST_LENGTH"]
                    model.set_train_contexts(*train_contexts(native, length))
            engine.seed(cell.seed)
            initial = {n: p.detach().clone() for n, p in model.named_parameters()}
            git = provenance.git_state(ROOT)
            identities = {
                "eval_identity": native.eval_identity,
                "graph_sha256": graph and graph.info["graph_hash"],
                "git_commit": git["commit"],
                "git_dirty": git["dirty"],
                "executor": executor,
                "device": str(native.config["device"]),
                "encoder_device": text_device
                if (cell.profile_spec or {}).get("source") in TEXT_ENCODERS
                else None,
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
                    max_seconds=max_seconds
                    and max_seconds - (time.monotonic() - started),
                    # TEST rankings are always kept for per-user analysis.
                    save_topk=save_topk or cell.stage == 2,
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
        finished = record["status"] == "finished"
        try:
            if tracker is not None:
                tracker.finish(exit_code=0 if finished else 1)
        except Exception as error:
            # W&B did not record the run as finished, so it is not done. An
            # earlier error stays the one that propagates.
            failure = f"W&B finish failed: {type(error).__name__}: {error}"
            record.update(status="failed", error=record["error"] or failure)
            if finished:
                raise
        finally:
            record["ended_at"] = _now()
            write_json(path, record)
    return record


def local_records(experiment: str, root: Path | None = None) -> dict[str, dict]:
    """Train records under ``<root>/<experiment>``: run_key -> record whose
    status is done, running or failed."""
    out = {}
    for path in sorted((Path(root or runs_root()) / experiment).glob("*/record.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("job_type") != "train":
            continue
        done = record["status"] == "finished" and record["summary"].get("done")
        out[record["run_key"]] = {
            **record,
            "status": "done" if done else record["status"],
        }
    return out


def wandb_records(experiment: str, api=None) -> dict[str, dict]:
    """The same records from the W&B runs of the experiment group.

    Per run key: done beats running beats failed, then the newest run wins.
    The API order is not used.
    """
    if api is None:
        import wandb

        api = wandb.Api(timeout=60)
    project = os.environ.get("WANDB_PROJECT", "recsysup")
    entity = os.environ.get("WANDB_ENTITY")
    out: dict[str, dict] = {}
    rank: dict[str, tuple[int, str]] = {}
    for run in api.runs(
        f"{entity}/{project}" if entity else project, filters={"group": experiment}
    ):
        key = run.config.get("run_key")
        if not key or run.job_type != "train" or set(run.tags or ()) & EXCLUDED_TAGS:
            continue
        summary = dict(run.summary_metrics)
        if run.state == "finished" and summary.get("done") is True:
            status = "done"
        else:
            status = "running" if run.state == "running" else "failed"
        this = (("failed", "running", "done").index(status), str(run.created_at))
        if key in rank and rank[key] >= this:
            continue
        rank[key] = this
        out[key] = {
            "run_key": key,
            "status": status,
            "config": dict(run.config),
            "summary": summary,
            "wandb": {"id": run.id, "url": run.url},
        }
    return out


def records(experiment: str, wandb_mode: str) -> dict[str, dict]:
    """The done index: W&B when online, else the local records."""
    if wandb_mode == "online":
        return wandb_records(experiment)
    return local_records(experiment)


def done_keys(records: dict[str, dict]) -> set[str]:
    return {key for key, record in records.items() if record["status"] == "done"}
