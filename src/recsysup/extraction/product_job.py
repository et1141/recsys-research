"""Own one local Open-Jev server and a bounded product extraction subprocess."""

import argparse
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path


def terminate(process):
    """Stop only a subprocess group created by this invocation."""
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("--startup-seconds", type=int, default=900)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("client_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if (
        min(args.max_seconds, args.startup_seconds, args.max_length, args.batch_size)
        <= 0
    ):
        parser.error("Time limits, context length, and batch size must be positive")
    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not gpu_ids[0] or len(gpu_ids) != 1:
        parser.error("Exactly one scheduler-provided CUDA_VISIBLE_DEVICES is required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    deadline = started + args.max_seconds
    server = client = None
    exit_code = 1
    error = None

    def interrupted(signum, frame):
        raise InterruptedError(f"Received signal {signum}")

    old_handlers = {
        sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)
    }
    url = f"http://127.0.0.1:{args.port}"
    command = [
        sys.executable,
        "-u",
        "-m",
        "jev.server",
        "--checkpoint",
        str(args.checkpoint),
        "--device",
        "cuda:0",
        "--max-length",
        str(args.max_length),
        "--batch-size",
        str(args.batch_size),
        "--backend",
        "torch",
        "--no-prefix-cache",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    metadata = {
        "started_utc": datetime.now(UTC).isoformat(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "server_command": command,
        "max_seconds": args.max_seconds,
        "versions": {},
    }
    for package in ("torch", "transformers", "peft", "accelerate", "open-jev"):
        try:
            metadata["versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            metadata["versions"][package] = None
    try:
        # An existing listener must never be mistaken for this job's own model.
        with socket.socket() as port_check:
            if port_check.connect_ex(("127.0.0.1", args.port)) == 0:
                raise RuntimeError("Server port is occupied by another listener")
        with (args.output_dir / "server.log").open("a") as log:
            server = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            ready = False
            startup_deadline = min(started + args.startup_seconds, deadline - 30)
            while time.monotonic() < startup_deadline:
                if server.poll() is not None:
                    raise RuntimeError(
                        f"Server exited {server.returncode} during startup"
                    )
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as response:
                        health = json.load(response)
                    if health.get("status") == "ready":
                        metadata["health"] = health
                        ready = True
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(2)
            if not ready:
                raise TimeoutError("Open-Jev startup deadline exceeded")
            if server.poll() is not None:
                raise RuntimeError("Owned server exited before client startup")
            metadata["startup_seconds"] = time.monotonic() - started
            (args.output_dir / "runtime.json").write_text(
                json.dumps(metadata, indent=2)
            )
            client_args = args.client_args
            if client_args[:1] == ["--"]:
                client_args = client_args[1:]
            if any(
                x.split("=", 1)[0] in {"--url", "--max-seconds"} for x in client_args
            ):
                raise ValueError("The job owns the client URL and time budget")
            remaining = int(deadline - time.monotonic() - 20)
            if remaining <= 0:
                raise TimeoutError("No remaining client budget")
            client = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "recsysup.extraction.products",
                    "--url",
                    url,
                    "--max-seconds",
                    str(remaining),
                    *client_args,
                ],
                start_new_session=True,
            )
            while time.monotonic() < deadline - 15:
                if client.poll() is not None:
                    exit_code = client.returncode
                    break
                if server.poll() is not None:
                    raise RuntimeError(
                        f"Server exited {server.returncode} during extraction"
                    )
                time.sleep(1)
            else:
                raise TimeoutError("Product job wall-time deadline exceeded")
    except (
        OSError,
        RuntimeError,
        ValueError,
        TimeoutError,
        KeyboardInterrupt,
    ) as exception:
        error = repr(exception)
        print(error, file=sys.stderr, flush=True)
    finally:
        # Prevent a second scheduler signal from interrupting process cleanup.
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        terminate(client)
        terminate(server)
        metadata.update(
            exit_code=exit_code,
            error=error,
            elapsed_seconds=time.monotonic() - started,
            finished_utc=datetime.now(UTC).isoformat(),
        )
        (args.output_dir / "job-summary.json").write_text(
            json.dumps(metadata, indent=2)
        )
        for sig, old_handler in old_handlers.items():
            signal.signal(sig, old_handler)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
