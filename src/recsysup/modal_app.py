"""Modal function that runs one ``recsysup`` task from a Git bundle of HEAD.

Used by ``recsysup exp run --executor modal`` (``launch.dispatch_modal`` creates
the bundle, sets the limits below and deploys the app). The volume holds ``data/`` (RECSYSUP_DATA), ``runs/`` and
caches; upload data once with ``modal volume put recsysup-pipeline``.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
VOLUME = "recsysup-pipeline"
# Set by the launching process. A container ignores them: Modal fixes the
# resources of a function when the app is deployed.
GPU = os.environ.get("RECSYSUP_MODAL_GPU", "T4")
CONTAINERS = int(os.environ.get("RECSYSUP_MODAL_CONTAINERS", "1"))
PER_GPU = int(os.environ.get("RECSYSUP_MODAL_PER_GPU", "1"))
TIMEOUT = int(os.environ.get("RECSYSUP_MODAL_TIMEOUT", "3600"))

app = modal.App("recsysup-pipeline")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_sync(
        uv_project_dir=str(ROOT),
        frozen=True,
        extra_options="--no-dev",
        uv_version="0.13.7",
    )
    .add_local_file(ROOT / ".tools/modal-source/source.bundle", "/source/source.bundle")
)


@app.function(
    image=image,
    gpu=GPU,
    cpu=(1.5 * PER_GPU, 2 * PER_GPU + 2),
    memory=(4096 * PER_GPU, 8192 * PER_GPU),
    timeout=TIMEOUT,
    retries=0,
    max_containers=CONTAINERS,
    scaledown_window=2,  # an idle GPU costs as much as a busy one
    volumes={"/persist": volume},
    secrets=[modal.Secret.from_name("recsysup-wandb", required_keys=["WANDB_API_KEY"])],
)
@modal.concurrent(max_inputs=PER_GPU)
def run_remote(commit: str, args: list[str], env: dict | None = None) -> int:
    try:
        volume.reload()
    except RuntimeError as error:  # another run in this container has open files
        print(f"volume not reloaded: {error}", file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="recsysup-") as temporary:
        root = Path(temporary) / "source"
        subprocess.run(
            ["git", "clone", "--quiet", "/source/source.bundle", str(root)], check=True
        )
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        )
        if head.strip() != commit:
            raise ValueError("source bundle does not match the requested commit")
        env = {
            **os.environ,
            **(env or {}),  # from the launching shell: W&B project, commit pin
            "PYTHONPATH": str(root / "src"),
            "RECSYSUP_DATA": "/persist/data",
            "RECSYSUP_RUNS": "/persist/runs",
            "HF_HOME": "/persist/huggingface",
            "TORCH_HOME": "/persist/torch",
        }
        command = [sys.executable, "-m", "recsysup", *args]
        try:
            return subprocess.run(command, cwd=root, env=env, check=False).returncode
        finally:
            volume.commit()
