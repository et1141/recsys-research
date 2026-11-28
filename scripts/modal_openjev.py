"""One bounded development call; import and unit tests launch no paid work.

Run after independent review:
    uv run --group remote modal run scripts/modal_openjev.py
Optional --requests accepts a JSON list of 4--6 /v1/systemone request bodies.
No volumes, public endpoints, tracking, persistent caches or automatic retries.
"""

import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "b4339c640f5331ef75098637d1be2c787715ee88"
IMAGE_TAG = "razorback16/openjev:0.7.0"
IMAGE = "razorback16/openjev@sha256:c71689365d2cc461946e6ea3d3893048952a6f0968a12a0636d3fdac48f5e5b5"
GPU_SECONDS = 650
WORK_SECONDS = 600
RATE_PER_SECOND = 0.001736 + 2 * 0.0000131 + 32 * 0.00000222
MODEL = "openjev-latest"
ARTIFACTS = ROOT / "research/experiments/008-diffusiongemma-profiles/artifacts"

app = modal.App("recsysup-openjev-smoke")
image = modal.Image.from_registry(IMAGE, add_python="3.12").entrypoint([])


def default_requests():
    """Synthetic examples for schema/operational checks, not an ontology benchmark."""
    reviews = [
        "A low price matters to me. I need a durable product and simple controls.",
        (
            "Price is irrelevant to me. Durability does not matter and I do not care "
            "whether the controls are easy to use."
        ),
        "Niska cena jest dla mnie ważna. Zależy mi na trwałości i prostej obsłudze.",
        "Cena nie ma dla mnie znaczenia. Nie zależy mi na trwałości ani łatwej obsłudze.",
        "The parcel arrived on Tuesday. The product is blue.",
        (
            "For travel I prioritize low price, durability and easy controls. "
            "For home use none of these three aspects matters to me."
        ),
    ]
    criteria = {
        "yes": "Evidence that the user prioritizes this aspect.",
        "no": "Evidence that this aspect is explicitly unimportant to the user.",
        "mixed": "Conflicting or conditional evidence about importance to the user.",
        "unknown": "No evidence about importance; absence of evidence is not no.",
    }
    return [
        {
            "model": MODEL,
            "state": {"review": review},
            "questions": {
                aspect: {
                    "type": "choice",
                    "instructions": "Does this user prioritize "
                    + description
                    + " Infer importance only from review evidence. Product sentiment "
                    "is not importance: a defect can show concern, not unimportance.",
                    "criteria": criteria.copy(),
                }
                for aspect, description in {
                    "price": "low price and value for money?",
                    "quality_durability": "construction quality and durability?",
                    "ease_of_use": "ease of setup and operation?",
                }.items()
            },
            "samples": 1,
            "steps": 1,
            "think": 0,
        }
        for review in reviews
    ]


def validate_requests(requests):
    if not isinstance(requests, list) or not 4 <= len(requests) <= 6:
        raise ValueError("requests must be a JSON list of 4--6 request bodies")
    if len(json.dumps(requests, allow_nan=False).encode()) > 64 * 1024:
        raise ValueError("requests exceed 64 KiB")
    for body in requests:
        if not isinstance(body, dict):
            raise TypeError("each request must be an object")
        allowed = {"model", "state", "questions", "samples", "steps", "think"}
        if set(body) != allowed or body["model"] != MODEL:
            raise ValueError(
                "use model openjev-latest and the documented request fields"
            )
        if any(
            type(body[k]) is not int or body[k] != v
            for k, v in (("samples", 1), ("steps", 1), ("think", 0))
        ):
            raise ValueError("smoke requires samples=1, steps=1, think=0")
        if not isinstance(body["state"], (str, dict, list)):
            raise TypeError("state must be text, object or list")
        questions = body["questions"]
        if not isinstance(questions, dict) or not 1 <= len(questions) <= 4:
            raise ValueError("use 1--4 typed choice questions per request")
        for question in questions.values():
            if not isinstance(question, dict) or question.get("type") != "choice":
                raise ValueError("only typed choice questions are supported")
            criteria = question.get("criteria")
            if (
                not isinstance(criteria, dict)
                or not 2 <= len(criteria) <= 8
                or not {"unknown", "mixed"} <= set(criteria)
                or not all(isinstance(v, str) and v for v in criteria.values())
            ):
                raise ValueError(
                    "provide 2--8 choices including explicit unknown and mixed"
                )
    return requests


def validate_response(body, response):
    """Check the upstream choice schema and finite normalized probabilities."""
    if not isinstance(response, dict) or not isinstance(response.get("model"), str):
        raise TypeError("response has no model identity")
    answers = response.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(body["questions"]):
        raise ValueError("response question identifiers differ")
    for key, question in body["questions"].items():
        answer = answers[key]
        if not isinstance(answer, dict):
            raise TypeError("answer must be an object")
        probs = answer.get("probabilities")
        if (
            answer.get("type") != "choice"
            or not isinstance(probs, dict)
            or set(probs) != set(question["criteria"])
            or answer.get("choice") not in probs
        ):
            raise ValueError("response choice schema differs")
        values = [*probs.values(), answer.get("confidence")]
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
            for v in values
        ):
            raise ValueError("probabilities/confidence must be finite in [0,1]")
        if not math.isclose(sum(probs.values()), 1.0, abs_tol=1e-5):
            raise ValueError("probabilities must sum to one")
        if probs[answer["choice"]] < max(probs.values()) - 1e-7:
            raise ValueError("chosen answer is not a maximum-probability choice")


def stop_process_groups(process):
    """Kill the child session plus descendant groups, even if the shell exited."""
    groups = {process.pid}
    try:
        rows = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,pgid=,sid="], text=True, timeout=2
        )
        table = [tuple(map(int, row.split())) for row in rows.splitlines()]
        descendants = {process.pid}
        for _ in range(len(table)):
            new = {pid for pid, ppid, _, _ in table if ppid in descendants}
            if new <= descendants:
                break
            descendants |= new
        groups |= {
            pgid
            for pid, _, pgid, sid in table
            if pid in descendants or sid == process.pid
        }
    except (OSError, subprocess.SubprocessError):
        pass
    for group in groups - {os.getpgrp()}:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()


def http_json(path, deadline, body=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("600-second startup/inference budget exhausted")
    request = urllib.request.Request(
        "http://127.0.0.1:8080" + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=min(10, remaining)) as response:
        return json.load(response)


def run_smoke(requests, provenance):
    """Remote body is separately callable for offline failure-path tests."""
    started = time.monotonic()
    deadline = started + WORK_SECONDS
    result = {
        "ok": False,
        "provenance": provenance,
        "responses": [],
        "image": IMAGE,
        "image_tag": IMAGE_TAG,
        "upstream_commit": UPSTREAM_COMMIT,
        "run_class": "development",
        "started_at": datetime.now(UTC).isoformat(),
        "gpu_timeout_seconds": GPU_SECONDS,
        "work_timeout_seconds": WORK_SECONDS,
        "compute_ceiling_usd": (GPU_SECONDS + 60 + 2) * RATE_PER_SECOND,
        "limitations": "Synthetic smoke only; no calibration or accuracy claim.",
    }
    process = watchdog = None
    with tempfile.TemporaryDirectory(prefix="openjev-smoke-") as scratch:
        log_path = Path(scratch) / "startup.log"
        log_path.touch()
        try:
            validate_requests(requests)
            env = os.environ.copy()
            env.update(
                {
                    "PATH": "/opt/venv/bin:/usr/local/cuda/bin:" + env.get("PATH", ""),
                    "WANDB_MODE": "disabled",
                    "OPENJEV_BACKEND": "vllm",
                    "OPENJEV_HOST": "127.0.0.1",
                    "OPENJEV_PORT": "8080",
                    "OPENJEV_MAX_NUM_SEQS": "1",
                    "OPENJEV_MAX_MODEL_LEN": "2048",
                    "OPENJEV_MAX_IMAGES": "0",
                    "OPENJEV_WARMUP": "0",
                    "HF_HOME": scratch + "/hf",
                    "XDG_CACHE_HOME": scratch + "/cache",
                }
            )
            env.pop("OPENJEV_UPSTREAM", None)
            result["environment"] = {
                k: env[k]
                for k in (
                    "PATH",
                    "OPENJEV_BACKEND",
                    "OPENJEV_MAX_NUM_SEQS",
                    "OPENJEV_MAX_MODEL_LEN",
                    "OPENJEV_MAX_IMAGES",
                    "WANDB_MODE",
                )
            }
            with log_path.open("wb") as log:
                process = subprocess.Popen(
                    ["/usr/local/bin/openjev-entrypoint"],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                watchdog = threading.Timer(
                    max(0, deadline - time.monotonic()), stop_process_groups, [process]
                )
                watchdog.daemon = True
                watchdog.start()
                version_code = (
                    "import importlib.metadata as m,json,sys; "
                    "print(json.dumps({'python':sys.version,'executable':sys.executable,"
                    "'packages':{d:m.version(d) for d in "
                    "['openjev','vllm','torch','transformers','fastapi']}}))"
                )
                result["dependencies"] = json.loads(
                    subprocess.check_output(
                        ["/opt/venv/bin/python", "-c", version_code],
                        env=env,
                        text=True,
                        timeout=min(20, max(0.1, deadline - time.monotonic())),
                    )
                )
                result["gpu"] = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,uuid,memory.total,memory.used,driver_version",
                        "--format=csv",
                    ],
                    text=True,
                    timeout=5,
                )
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"OpenJev exited during startup: {process.returncode}"
                        )
                    try:
                        result["health"] = http_json("/health", deadline)
                        if result["health"].get("status") == "ok":
                            break
                    except (urllib.error.URLError, OSError, ValueError):
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "OpenJev startup exceeded 600 seconds"
                            ) from None
                    time.sleep(min(1, max(0, deadline - time.monotonic())))
                result["startup_seconds"] = time.monotonic() - started
                result["gpu_loaded"] = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,memory.total,memory.used",
                        "--format=csv",
                    ],
                    text=True,
                    timeout=5,
                )
                result["memory_interpretation"] = (
                    "Loaded VRAM includes vLLM reserved KV cache; this single-GPU "
                    "smoke does not establish minimum required hardware."
                )
                result["models"] = http_json("/v1/models", deadline)
                for body in requests:
                    before = time.monotonic()
                    entry = {"request": body}
                    result["responses"].append(entry)
                    entry["response"] = http_json("/v1/systemone", deadline, body)
                    entry["seconds"] = time.monotonic() - before
                    validate_response(body, entry["response"])
                    entry["schema_and_finite_probabilities_valid"] = True
                result["ok"] = True
        except Exception as exc:  # noqa: BLE001 -- retain remote failure evidence
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            result["model_snapshots"] = sorted(
                str(path.relative_to(Path(scratch) / "hf/hub"))
                for path in (Path(scratch) / "hf/hub").glob("models--*/snapshots/*")
            )
            if process is not None:
                stop_process_groups(process)
            if watchdog is not None:
                watchdog.cancel()
            log_bytes = log_path.read_bytes()
            result["startup_log"] = log_bytes[-2 * 1024 * 1024 :].decode(
                errors="replace"
            )
            result["startup_log_bytes"] = len(log_bytes)
            result["startup_log_truncated"] = len(log_bytes) > 2 * 1024 * 1024
            result["wall_seconds"] = time.monotonic() - started
            result["finished_at"] = datetime.now(UTC).isoformat()
    return result


@app.function(
    image=image,
    gpu="B200",
    cpu=(2, 2),
    memory=(32768, 32768),
    timeout=GPU_SECONDS,
    startup_timeout=60,
    max_containers=1,
    retries=0,
    scaledown_window=2,
    single_use_containers=True,
)
def smoke(requests: list, provenance: dict) -> dict:
    return run_smoke(requests, provenance)


@app.local_entrypoint()
def main(requests: str = ""):
    bodies = validate_requests(
        json.loads(Path(requests).read_text(encoding="utf-8"))
        if requests
        else default_requests()
    )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:12]
    output = ARTIFACTS / run_id
    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).read_bytes()
    provenance = {
        "run_id": run_id,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "command": sys.argv,
        "requests_sha256": hashlib.sha256(
            json.dumps(bodies, sort_keys=True).encode()
        ).hexdigest(),
    }
    (output / "modal_openjev.py").write_bytes(source)
    (output / "requests.json").write_text(
        json.dumps(bodies, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    try:
        result = smoke.remote(
            bodies, provenance
        )  # Exactly one paid invocation; no retry.
    except Exception as exc:  # noqa: BLE001 -- persist cloud failures before raising
        result = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "provenance": provenance,
            "remote_result_unavailable": True,
        }
    (output / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "startup.log").write_text(result.get("startup_log", ""), encoding="utf-8")
    print(f"OpenJev smoke ok={result['ok']}; evidence: {output}")
    if not result["ok"]:
        raise RuntimeError(
            f"Smoke failed; retained evidence in {output}: {result.get('error')}"
        )
