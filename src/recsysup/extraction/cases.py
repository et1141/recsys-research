"""Run small, ordered case studies without changing supplied states or questions."""

import argparse
import http.client
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

from .products import append, canonical, digest, writer_lock
from .runner import is_context_overflow
from .schema import validate_response


def features_for(request):
    if not isinstance(request, dict) or set(request) - {"state", "questions", "model"}:
        raise ValueError("request requires state and questions, with optional model")
    if "state" not in request:
        raise ValueError("missing request state")
    questions = request.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a nonempty object")
    features = []
    for key, question in questions.items():
        if not isinstance(key, str) or not key or not isinstance(question, dict):
            raise ValueError("question IDs and definitions must be valid")
        if set(question) != {"type", "instructions", "criteria"}:
            raise ValueError("question requires type, instructions and criteria")
        kind = question["type"]
        criteria = question["criteria"]
        if (
            not isinstance(question["instructions"], str)
            or not question["instructions"].strip()
        ):
            raise ValueError("question instructions must be nonempty")
        if kind == "score":
            if (
                not isinstance(criteria, list)
                or not 2 <= len(criteria) <= 10
                or not all(isinstance(v, str) and v.strip() for v in criteria)
                or len(set(criteria)) != len(criteria)
            ):
                raise ValueError("score requires 2 to 10 distinct ordered levels")
        elif kind in {"choice", "noul"}:
            if (
                not isinstance(criteria, dict)
                or not 2 <= len(criteria) <= 255
                or not all(
                    isinstance(k, str) and k and isinstance(v, str) and v.strip()
                    for k, v in criteria.items()
                )
            ):
                raise ValueError("choice requires named alternatives and descriptions")
            if kind == "noul" and set(criteria) != {"true", "false"}:
                raise ValueError("noul requires true and false alternatives")
        else:
            raise ValueError("unsupported question type")
        features.append({"id": key, "question": question})
    canonical(request)
    return features


def run(args):
    started = time.monotonic()
    deadline = started + args.max_seconds
    model_hash = digest(args.model_metadata.read_bytes())
    provenance = {
        "model": args.model,
        "model_metadata_path": str(args.model_metadata.resolve()),
        "model_metadata_hash": model_hash,
        "url": args.url,
        "wire_serialization": "products.canonical-sort-keys-v1",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    counts = {"succeeded": 0, "skipped": 0, "case_errors": 0}
    status = "complete"
    with writer_lock(args.output_dir / "cases.lock"):
        path = args.output_dir / "cases.results.jsonl"
        done = set()
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row.get("wire_serialization") != provenance["wire_serialization"]:
                    continue
                done.add(
                    tuple(
                        row[k]
                        for k in (
                            "case_id",
                            "domain",
                            "source_hash",
                            "model",
                            "model_metadata_hash",
                        )
                    )
                )
        with (
            args.requests.open("rb") as source,
            path.open("a") as results,
            (args.output_dir / "cases.attempts.jsonl").open("a") as attempts,
            (args.output_dir / "cases.errors.jsonl").open("a") as errors,
        ):
            for index, source_line in enumerate(source, 1):
                if time.monotonic() >= deadline:
                    status = "wall_cap"
                    break
                record = {
                    **provenance,
                    "line_number": index,
                    "source_hash": digest(source_line),
                    "timestamp": time.time(),
                }
                try:
                    case = json.loads(source_line)
                    for field in ("case_id", "domain"):
                        if not isinstance(case[field], str) or not case[field]:
                            raise ValueError(f"{field} must be a nonempty string")
                        record[field] = case[field]
                    request = {**case["request"], "model": args.model}
                    features = features_for(request)
                    record["request_hash"] = digest(canonical(request))
                    key = tuple(
                        record[k]
                        for k in (
                            "case_id",
                            "domain",
                            "source_hash",
                            "model",
                            "model_metadata_hash",
                        )
                    )
                    if key in done:
                        counts["skipped"] += 1
                        continue
                except (ValueError, KeyError, TypeError) as exc:
                    counts["case_errors"] += 1
                    append(
                        errors,
                        {
                            **record,
                            "error": str(exc),
                            "raw_source": source_line.decode("utf-8", errors="replace"),
                            "wall_seconds": 0,
                        },
                    )
                    continue
                append(attempts, {**record, "event": "request", "request": request})
                raw_response = None
                wall_seconds = None
                http_started = time.monotonic()
                try:
                    remaining = deadline - http_started
                    if remaining <= 0:
                        status = "wall_cap"
                        break
                    http_request = urllib.request.Request(
                        args.url.rstrip("/") + "/v1/systemone",
                        # Match historical product-baseline wire key ordering.
                        data=canonical(request),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(
                        http_request, timeout=min(args.request_timeout, remaining)
                    ) as response:
                        raw_response = response.read().decode("utf-8", errors="replace")
                    wall_seconds = time.monotonic() - http_started
                    append(
                        attempts,
                        {
                            **record,
                            "event": "response",
                            "raw_response": raw_response,
                            "wall_seconds": wall_seconds,
                        },
                    )
                    parsed = json.loads(raw_response)
                    validate_response(parsed, features)
                except urllib.error.HTTPError as exc:
                    raw_response = exc.read().decode("utf-8", errors="replace")
                    wall_seconds = time.monotonic() - http_started
                    counts["case_errors"] += 1
                    append(
                        errors,
                        {
                            **record,
                            "request": request,
                            "raw_response": raw_response,
                            "error": str(exc),
                            "wall_seconds": wall_seconds,
                            "context_overflow": is_context_overflow(
                                exc.code, raw_response
                            ),
                        },
                    )
                    if exc.code in (413, 422) or is_context_overflow(
                        exc.code, raw_response
                    ):
                        continue
                    status = "server_failure"
                    break
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    http.client.HTTPException,
                ) as exc:
                    counts["case_errors"] += 1
                    append(
                        errors,
                        {
                            **record,
                            "request": request,
                            "raw_response": raw_response,
                            "error": f"{type(exc).__name__}: {exc}",
                            "wall_seconds": wall_seconds
                            if wall_seconds is not None
                            else time.monotonic() - http_started,
                        },
                    )
                    status = "server_failure"
                    break
                result = {
                    **record,
                    "request": request,
                    "response": parsed,
                    "raw_response": raw_response,
                    "wall_seconds": wall_seconds,
                }
                append(results, result)
                done.add(key)
                counts["succeeded"] += 1
                print(
                    json.dumps(
                        {
                            "event": "case_completed",
                            "case_id": case["case_id"],
                            "wall_seconds": wall_seconds,
                            **counts,
                        }
                    ),
                    flush=True,
                )
        summary = {
            **provenance,
            **counts,
            "status": status,
            "elapsed_seconds": time.monotonic() - started,
        }
        with (args.output_dir / "cases.summaries.jsonl").open("a") as summaries:
            append(summaries, summary)
        print(json.dumps(summary), flush=True)
    return (
        0
        if status == "complete"
        and not counts["case_errors"]
        and (counts["succeeded"] or counts["skipped"])
        else 1
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "model-metadata", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--request-timeout", type=float, default=300)
    args = parser.parse_args(argv)
    if not all(
        math.isfinite(v) and v > 0 for v in (args.max_seconds, args.request_timeout)
    ):
        parser.error("time limits must be finite and positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
