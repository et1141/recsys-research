"""Bounded Modal execution of the existing single-run ranking entrypoint.

See docs/modal.md. Importing this module does not authenticate or launch work.
"""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic

import modal

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / ".tools/modal-source"
MANIFEST_SHA256 = "1d731847ea0f5ae6ef0693afe6972cec6c5ee7bb7bd0161010d24fadb64abb63"
VOLUME_NAME = "recsysup-ranking"
EXPERIMENTS = (
    "001-pemf-cd-reproduction",
    "002-pemf-cd-text-similarity",
    "006-lightgcn-profile-baseline",
)
VARIANTS = {
    "mf",
    "mf-text",
    "mf-text-shuffled",
    "lightgcn",
    "lightgcn-profile",
    "lightgcn-profile-shuffled",
}

app = modal.App("recsysup-ranking")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_sync(
        uv_project_dir=str(ROOT),
        frozen=True,
        extra_options="--no-dev",
        uv_version="0.13.7",
    )
    .add_local_dir(
        BUNDLE_DIR,
        "/source-input",
        ignore=lambda path: path.name != "source.bundle",
    )
)


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_data(root):
    data = root / "data/processed/amazon-instruments-v1-draft"
    if digest(data / "manifest.json") != MANIFEST_SHA256:
        raise ValueError("prepared manifest differs from the frozen draft split")
    manifest = json.loads((data / "manifest.json").read_text())
    for name, expected in manifest["outputs"].items():
        if Path(name).name != name or digest(data / name) != expected:
            raise ValueError(f"prepared split checksum mismatch: {name}")
    raw = root / "data/raw/amazon-2018/Musical_Instruments_5.json.gz"
    if digest(raw) != manifest["source"]["sha256"]:
        raise ValueError("raw review checksum mismatch")
    return MANIFEST_SHA256


def control_arguments(
    variant,
    profile_source_run,
    profile_source_sha256,
    shuffle_seed,
    profile_source_graph_sha256="",
    profile_threshold=0.0,
):
    if not math.isfinite(profile_threshold) or not 0 <= profile_threshold <= 1:
        raise ValueError("profile threshold must be finite and in [0, 1]")
    if profile_threshold and variant not in {
        "lightgcn-profile",
        "lightgcn-profile-shuffled",
    }:
        raise ValueError("profile threshold requires a LightGCN profile variant")
    needs_profiles = variant in {
        "mf-text-shuffled",
        "lightgcn-profile",
        "lightgcn-profile-shuffled",
    }
    if not needs_profiles:
        if (
            profile_source_run
            or profile_source_sha256
            or shuffle_seed != 0
            or profile_source_graph_sha256
        ):
            raise ValueError(
                "profile source and shuffle options require a cached-profile variant"
            )
        return []
    if not re.fullmatch(r"[a-z0-9]{8}", profile_source_run):
        raise ValueError("shuffled control requires an eight-character source run ID")
    if not re.fullmatch(r"[a-f0-9]{64}", profile_source_sha256):
        raise ValueError("shuffled control requires the pinned source profile SHA-256")
    if shuffle_seed < 0:
        raise ValueError("shuffle seed must be nonnegative")
    if not variant.endswith("-shuffled") and shuffle_seed:
        raise ValueError("shuffle seed requires a shuffled variant")
    extra = [
        "--profile-source-run",
        profile_source_run,
        "--profile-source-sha256",
        profile_source_sha256,
        "--shuffle-seed",
        str(shuffle_seed),
    ]
    if variant.startswith("lightgcn"):
        if not re.fullmatch(r"[a-f0-9]{64}", profile_source_graph_sha256):
            raise ValueError(
                "LightGCN profile variants require pinned source graph SHA256"
            )
        extra += ["--profile-source-graph-sha256", profile_source_graph_sha256]
    elif profile_source_graph_sha256:
        raise ValueError(
            "source graph SHA256 applies only to LightGCN profile variants"
        )
    if profile_threshold:
        extra += ["--profile-threshold", str(profile_threshold)]
    return extra


@app.function(
    image=image,
    gpu="L40S",
    cpu=(8, 8),
    memory=(16384, 16384),
    timeout=7200,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/persist": volume},
    secrets=[modal.Secret.from_name("recsysup-wandb", required_keys=["WANDB_API_KEY"])],
)
def execute(
    commit: str,
    mode: str,
    variant: str,
    max_seconds: int,
    wandb: str,
    profile_source_run: str = "",
    profile_source_sha256: str = "",
    shuffle_seed: int = 0,
    seed: int = 0,
    n_layers: int = 3,
    profile_source_graph_sha256: str = "",
    profile_threshold: float = 0.0,
):
    """Preflight, diagnostic pilot, or one run; never automatically launch both."""
    started = monotonic()
    if mode not in {"preflight", "pilot", "train"}:
        raise ValueError("unknown execution mode")
    if variant not in VARIANTS or not 1 <= max_seconds <= 7080:
        raise ValueError("invalid variant or budget (1..7080 seconds)")
    extra = control_arguments(
        variant,
        profile_source_run,
        profile_source_sha256,
        shuffle_seed,
        profile_source_graph_sha256,
        profile_threshold,
    )
    if (
        seed < 0
        or n_layers < 0
        or (not variant.startswith("lightgcn") and (seed != 0 or n_layers != 3))
    ):
        raise ValueError("nonnegative seed/layer overrides require LightGCN")
    volume.reload()
    with tempfile.TemporaryDirectory(prefix="recsysup-") as temporary:
        root = Path(temporary) / "source"
        subprocess.run(
            ["git", "clone", "--quiet", "/source-input/source.bundle", str(root)],
            check=True,
        )
        if git(root, "rev-parse", "HEAD") != commit:
            raise ValueError("source bundle does not match the requested commit")
        (root / "data").symlink_to("/persist/data", target_is_directory=True)
        for experiment in EXPERIMENTS:
            target = Path("/persist/artifacts") / experiment
            target.mkdir(parents=True, exist_ok=True)
            (root / "research/experiments" / experiment / "artifacts").symlink_to(
                target, target_is_directory=True
            )
        validate_data(root)
        env = {**os.environ, "PYTHONPATH": str(root / "src")}
        env["HF_HOME"] = "/persist/huggingface"
        env.update(OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
        # uv_sync installs dependencies, but deliberately does not install the project.
        # Use its activated Python and the exact Git checkout for maintained source.
        command = [sys.executable, "-m", "recsysup.training.ranking_run"]
        try:
            if mode == "preflight":
                check = (
                    "import torch, transformers, wandb; "
                    "assert torch.cuda.is_available(); "
                    "x=torch.ones((2,2),device='cuda'); assert (x@x).sum().item()==8; "
                    "print({'torch':torch.__version__,'cuda':torch.version.cuda,"
                    "'gpu':torch.cuda.get_device_name(0),"
                    "'transformers':transformers.__version__})"
                )
                subprocess.run(
                    [sys.executable, "-c", check], env=env, cwd=root, check=True
                )
                subprocess.run([*command, "--help"], env=env, cwd=root, check=True)
                return {"mode": mode, "commit": commit, "manifest": MANIFEST_SHA256}
            command += [
                "--variant",
                variant,
                "--max-seconds",
                str(max(1, int(max_seconds - (monotonic() - started)))),
                "--device",
                "cuda",
                "--encoder-device",
                "cuda",
                "--wandb",
                wandb,
            ]
            command += extra
            if variant.startswith("lightgcn"):
                command += ["--seed", str(seed), "--n-layers", str(n_layers)]
            if mode == "pilot":
                command += ["--pilot", "--epochs", "1"]
            result = subprocess.run(command, cwd=root, env=env, check=False)
            if result.returncode:
                raise RuntimeError(
                    f"ranking entrypoint exited with code {result.returncode}"
                )
            return {
                "mode": mode,
                "variant": variant,
                "commit": commit,
                "artifacts_volume": VOLUME_NAME,
            }
        finally:
            volume.commit()


@app.local_entrypoint()
def main(
    mode: str = "preflight",
    variant: str = "mf",
    max_seconds: int = 600,
    gpu: str = "L40S",
    wandb: str = "disabled",
    upload_data: bool = False,
    profile_source_run: str = "",
    profile_source_sha256: str = "",
    shuffle_seed: int = 0,
    seed: int = 0,
    n_layers: int = 3,
    profile_source_graph_sha256: str = "",
    profile_threshold: float = 0.0,
):
    if mode not in {"preflight", "pilot", "train"}:
        raise ValueError("mode must be preflight, pilot, or train")
    if gpu not in {"L4", "L40S"} or variant not in VARIANTS:
        raise ValueError("choose L4/L40S and a supported ranking variant")
    if (
        seed < 0
        or n_layers < 0
        or (not variant.startswith("lightgcn") and (seed != 0 or n_layers != 3))
    ):
        raise ValueError("nonnegative seed/layer overrides require LightGCN")
    control_arguments(
        variant,
        profile_source_run,
        profile_source_sha256,
        shuffle_seed,
        profile_source_graph_sha256,
        profile_threshold,
    )
    if not 1 <= max_seconds <= 7080:
        raise ValueError(
            "max-seconds must be 1..7080 (120 seconds reserved for cleanup)"
        )
    if wandb not in {"disabled", "offline", "online"}:
        raise ValueError("invalid W&B mode")
    if git(ROOT, "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("commit the reviewed source before preparing a Modal bundle")
    commit = git(ROOT, "rev-parse", "HEAD")
    bundle = BUNDLE_DIR / "source.bundle"
    heads = git(ROOT, "bundle", "list-heads", str(bundle)).splitlines()
    if f"{commit} HEAD" not in heads:
        raise ValueError("recreate source.bundle from current HEAD")
    # The image resolves local dependency files; these must equal the bundle's files.
    for name in ("pyproject.toml", "uv.lock"):
        committed = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=ROOT)
        if committed.replace(b"\r\n", b"\n") != (ROOT / name).read_bytes().replace(
            b"\r\n", b"\n"
        ):
            raise ValueError(f"local {name} differs from source bundle")
    if upload_data:
        validate_data(ROOT)
        data = ROOT / "data/processed/amazon-instruments-v1-draft"
        manifest = json.loads((data / "manifest.json").read_text())
        paths = [data / "manifest.json", *(data / name for name in manifest["outputs"])]
        paths.append(ROOT / "data/raw/amazon-2018/Musical_Instruments_5.json.gz")
        with volume.batch_upload() as batch:
            for path in paths:
                batch.put_file(path, "/" + path.relative_to(ROOT).as_posix())
    timeout = 600 if mode == "preflight" else max_seconds + 120
    print(
        execute.with_options(gpu=gpu, timeout=timeout).remote(
            commit,
            mode,
            variant,
            max_seconds,
            wandb,
            profile_source_run,
            profile_source_sha256,
            shuffle_seed,
            seed,
            n_layers,
            profile_source_graph_sha256,
            profile_threshold,
        )
    )
