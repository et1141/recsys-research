"""Modal function that runs one ``recsysup`` task from a Git bundle of HEAD.

Used by ``recsysup exp run --executor modal`` (``launch.dispatch_modal`` creates
the bundle first). The volume holds ``data/`` (RECSYSUP_DATA), ``runs/`` and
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
    gpu="L40S",
    timeout=6 * 3600,
    retries=0,
    max_containers=4,
    volumes={"/persist": volume},
    secrets=[modal.Secret.from_name("recsysup-wandb", required_keys=["WANDB_API_KEY"])],
)
def run_remote(commit: str, args: list[str], wandb_env: dict | None = None) -> int:
    volume.reload()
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
            **(wandb_env or {}),  # WANDB_PROJECT/ENTITY of the launching shell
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
