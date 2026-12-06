"""Start a supervised extraction run from a run directory.

The run directory holds run.json and the run inputs. Relative paths in run.json
are resolved against the run directory. Example run.json:

    {
      "dataset": "memorycd-0c444b9a-v1",
      "input": "reviews.jsonl",
      "features": "features.json",
      "state_file": "state.txt",
      "model_id": "clef-flash-q4km-0641f6a2-v1",
      "model_metadata": "model-metadata.json",
      "url": "http://192.168.4.108:8080",
      "args": ["--concurrency", "26", "--max-failures", "500"]
    }

The active database is local (/var/tmp/$USER/<run>/extraction.sqlite). The
supervisor backs it up to <run dir>/extraction.sqlite and logs to
<run dir>/run.log. By default the run starts in a detached tmux session
named extract-<run>; --foreground runs it in this process (for Slurm).
"""

import argparse
import getpass
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("dataset", "input", "features", "state_file", "model_id", "url")
PATHS = ("input", "features", "state_file", "model_metadata")


def build_command(
    run_dir: Path, config: dict, local_root: Path, interval: int
) -> list[str]:
    missing = [key for key in REQUIRED if key not in config]
    if missing:
        raise ValueError(f"run.json is missing: {', '.join(missing)}")
    unknown = set(config) - set(REQUIRED) - {"model_metadata", "args"}
    if unknown:
        raise ValueError(f"run.json has unknown keys: {', '.join(sorted(unknown))}")
    paths = {key: (run_dir / config[key]).resolve() for key in PATHS if key in config}
    for key, path in paths.items():
        if not path.is_file():
            raise ValueError(f"{key} not found: {path}")
    client = [
        "--input", str(paths["input"]),
        "--dataset", config["dataset"],
        "--features", str(paths["features"]),
        "--state-file", str(paths["state_file"]),
        "--model-id", config["model_id"],
        "--url", config["url"],
    ]  # fmt: skip
    if "model_metadata" in paths:
        client += ["--model-metadata", str(paths["model_metadata"])]
    client += [str(arg) for arg in config.get("args", [])]
    return [
        sys.executable, "-u", str(ROOT / "scripts" / "extraction_supervisor.py"),
        "--db", str(local_root / run_dir.name / "extraction.sqlite"),
        "--backup", str(run_dir / "extraction.sqlite"),
        "--interval", str(interval),
        "--", *client,
    ]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--foreground", action="store_true", help="Run here instead of in tmux"
    )
    parser.add_argument(
        "--local-root", type=Path, default=Path("/var/tmp") / getpass.getuser()
    )
    parser.add_argument(
        "--interval", type=int, default=1800, help="Backup interval in seconds"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the command only")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    try:
        command = build_command(run_dir, config, args.local_root, args.interval)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(" ".join(command))
        return 0

    if not args.foreground:
        session = f"extract-{run_dir.name}"
        if shutil.which("tmux") is None:
            parser.error("tmux not found; use --foreground under another supervisor")
        if (
            subprocess.run(
                ["tmux", "has-session", "-t", session], check=False, capture_output=True
            ).returncode
            == 0
        ):
            parser.error(f"tmux session {session} already exists")
        own = [sys.executable, str(Path(__file__).resolve()), str(run_dir), "--foreground",
               "--local-root", str(args.local_root), "--interval", str(args.interval)]  # fmt: skip
        subprocess.run(["tmux", "new-session", "-d", "-s", session, *own], check=True)
        print(f"started tmux session {session}; log: {run_dir / 'run.log'}")
        return 0

    (args.local_root / run_dir.name).mkdir(parents=True, exist_ok=True)
    # Replace this process, so SIGTERM (for example from Slurm) reaches the supervisor.
    log = os.open(run_dir / "run.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(log, 1)
    os.dup2(log, 2)
    os.chdir(ROOT)
    os.execve(command[0], command, dict(os.environ, PYTHONPATH=str(ROOT / "src")))


if __name__ == "__main__":
    sys.exit(main())
