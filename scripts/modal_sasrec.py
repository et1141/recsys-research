"""One bounded development SASRec invocation; importing does not launch cloud work.

Example: modal run scripts/modal_sasrec.py --mode pilot --variant sasrec
    --max-seconds 300
Each call snapshots the explicit maintained-source allowlist. It never creates a
commit or promotes a dirty development snapshot to official evidence.
"""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from time import monotonic

import modal

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "007-sasrec-profile"
VOLUME_NAME = "recsysup-ranking"
RAW_PATH = "/persist/data/raw/amazon-2018/Musical_Instruments_5.json.gz"
VARIANTS = {"sasrec", "sasrec-user", "sasrec-profile", "sasrec-profile-shuffled"}
MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024

app = modal.App("recsysup-sasrec-development")
volume = modal.Volume.from_name(VOLUME_NAME)
image = modal.Image.debian_slim(python_version="3.12").uv_sync(
    uv_project_dir=str(ROOT),
    frozen=True,
    extra_options="--no-dev",
    uv_version="0.13.7",
)


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def source_paths(root):
    """No data, artifacts, local environment, credentials, Git history or caches."""
    paths = [root / name for name in ("pyproject.toml", "uv.lock")]
    paths += sorted((root / "src/recsysup").rglob("*.py"))
    paths += [root / "scripts/modal_sasrec.py"]
    paths += sorted((root / "research/experiments" / EXPERIMENT).glob("*.md"))
    paths += [root / "docs/wandb-conventions.md"]
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("snapshot inputs must be regular files")
    return paths


def build_snapshot(root):
    """Create deterministic ZIP bytes and a manifest of the exact uploaded files."""
    commit = git(root, "rev-parse", "HEAD")
    dirty = bool(git(root, "status", "--porcelain", "--untracked-files=normal"))
    files = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in source_paths(root)
    }
    required = "src/recsysup/training/sasrec_run.py"
    if required not in files:
        raise ValueError(f"missing entrypoint: {required}")
    manifest = {
        "run_class": "development",
        "commit": commit,
        "dirty": dirty,
        "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in files.items()
        },
    }
    files["source-manifest.json"] = json.dumps(
        manifest, sort_keys=True, indent=2
    ).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(
                zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED
            )
    payload = buffer.getvalue()
    if len(payload) > MAX_SNAPSHOT_BYTES:
        raise ValueError("source snapshot exceeds 8 MiB transport limit")
    return payload, hashlib.sha256(payload).hexdigest(), commit


def extract_snapshot(payload, expected_sha256, root):
    """Check the transport digest, safe paths and each manifest member digest."""
    if (
        len(payload) > MAX_SNAPSHOT_BYTES
        or hashlib.sha256(payload).hexdigest() != expected_sha256
    ):
        raise ValueError("source snapshot checksum or size mismatch")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate snapshot members")
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                raise ValueError("unsafe snapshot member")
        if sum(info.file_size for info in archive.infolist()) > 32 * 1024 * 1024:
            raise ValueError("expanded source snapshot exceeds 32 MiB")
        manifest = json.loads(archive.read("source-manifest.json"))
        if set(names) != set(manifest["files"]) | {"source-manifest.json"}:
            raise ValueError("snapshot manifest member mismatch")
        if manifest["run_class"] != "development":
            raise ValueError("snapshot execution must remain development")
        for name, expected in manifest["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"snapshot member checksum mismatch: {name}")
        archive.extractall(root)
    return manifest


def validate_options(mode, variant, max_seconds, wandb, seed, epochs):
    if mode not in {"preflight", "pilot", "train"} or variant not in VARIANTS:
        raise ValueError("choose preflight/pilot/train and a supported SASRec variant")
    if not 1 <= max_seconds <= 1800:
        raise ValueError("max-seconds must be 1..1800")
    if wandb not in {"disabled", "online"} or seed < 0 or epochs < 1:
        raise ValueError("invalid W&B mode, seed or epochs")
    if mode != "train" and wandb != "disabled":
        raise ValueError("preflight and pilot require disabled W&B")


def training_command(variant, seconds, wandb, seed, epochs, mode, snapshot_sha):
    command = [
        sys.executable,
        "-m",
        "recsysup.training.sasrec_run",
        "--variant",
        variant,
        "--max-seconds",
        str(seconds),
        "--device",
        "cuda",
        "--wandb",
        wandb,
        "--seed",
        str(seed),
        "--raw-path",
        RAW_PATH,
        "--source-sha256",
        snapshot_sha,
        "--epochs",
        str(1 if mode == "pilot" else epochs),
    ]
    if mode == "pilot":
        command += ["--pilot"]
    return command


@app.function(
    image=image,
    gpu="L40S",
    cpu=(8, 8),
    memory=(16384, 16384),
    timeout=1920,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/persist": volume},
    secrets=[modal.Secret.from_name("recsysup-wandb", required_keys=["WANDB_API_KEY"])],
)
def execute(
    payload: bytes,
    snapshot_sha: str,
    commit: str,
    mode: str,
    variant: str,
    max_seconds: int,
    wandb: str,
    seed: int,
    epochs: int,
):
    validate_options(mode, variant, max_seconds, wandb, seed, epochs)
    started = monotonic()
    volume.reload()
    try:
        with tempfile.TemporaryDirectory(prefix="recsysup-sasrec-") as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            manifest = extract_snapshot(payload, snapshot_sha, root)
            if manifest["commit"] != commit:
                raise ValueError("source commit differs from manifest")
            archive = Path(temporary) / "source.zip"
            archive.write_bytes(payload)
            (root / "data").symlink_to("/persist/data", target_is_directory=True)
            target = Path("/persist/artifacts") / EXPERIMENT
            target.mkdir(parents=True, exist_ok=True)
            experiment = root / "research/experiments" / EXPERIMENT
            experiment.mkdir(parents=True, exist_ok=True)
            (experiment / "artifacts").symlink_to(target, target_is_directory=True)
            env = {
                **os.environ,
                "PYTHONPATH": str(root / "src"),
                "HF_HOME": "/persist/huggingface",
                "WANDB_MODE": wandb,
                "OMP_NUM_THREADS": "8",
                "MKL_NUM_THREADS": "8",
                "OPENBLAS_NUM_THREADS": "8",
                "RECSYSUP_SOURCE_SNAPSHOT_SHA256": snapshot_sha,
                "RECSYSUP_SOURCE_COMMIT": commit,
                "RECSYSUP_SOURCE_ARCHIVE": str(archive),
            }
            if mode == "preflight":
                check = (
                    "import torch, transformers, wandb; "
                    "import recsysup.training.sasrec_run; "
                    "assert torch.cuda.is_available(); "
                    "x=torch.ones((2,2),device='cuda'); assert (x@x).sum().item()==8; "
                    "print({'torch':torch.__version__,'cuda':torch.version.cuda,"
                    "'gpu':torch.cuda.get_device_name(0)})"
                )
                subprocess.run(
                    [sys.executable, "-c", check],
                    env=env,
                    cwd=root,
                    check=True,
                    timeout=120,
                )
                subprocess.run(
                    [sys.executable, "-m", "recsysup.training.sasrec_run", "--help"],
                    env=env,
                    cwd=root,
                    check=True,
                    timeout=60,
                )
                if not Path(RAW_PATH).is_file():
                    raise ValueError("existing persistent raw dataset is missing")
            else:
                remaining = max(1, int(max_seconds - (monotonic() - started)))
                command = training_command(
                    variant, remaining, wandb, seed, epochs, mode, snapshot_sha
                )
                subprocess.run(
                    command, cwd=root, env=env, check=True, timeout=remaining + 60
                )
            return {
                "mode": mode,
                "variant": variant,
                "source_sha256": snapshot_sha,
                "commit": commit,
                "run_class": "development",
                "artifacts_volume": VOLUME_NAME,
            }
    finally:
        volume.commit()


@app.local_entrypoint()
def main(
    mode: str = "preflight",
    variant: str = "sasrec",
    max_seconds: int = 600,
    wandb: str = "disabled",
    seed: int = 0,
    epochs: int = 200,
):
    validate_options(mode, variant, max_seconds, wandb, seed, epochs)
    payload, sha, commit = build_snapshot(ROOT)
    destination = ROOT / ".tools/modal-source" / f"sasrec-{sha}.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    print(f"Development source snapshot: {sha} ({destination})", flush=True)
    print(
        execute.with_options(
            timeout=600 if mode == "preflight" else max_seconds + 120
        ).remote(
            payload,
            sha,
            commit,
            mode,
            variant,
            max_seconds,
            wandb,
            seed,
            epochs,
        )
    )
