"""Resumable metadata-only product extraction against an externally owned server."""

import argparse
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from .runner import is_context_overflow

ALTERNATIVES = {"none", "low", "moderate", "high", "unknown", "not_applicable"}


def context_overflow(body):
    # Open-Jev bd411888 model.py error wording; do not mask other HTTP 400s.
    try:
        error = json.loads(body)["error"]
    except (ValueError, KeyError, TypeError):
        return False
    return (
        isinstance(error, str)
        and re.fullmatch(
            r"Input length [0-9]+ exceeds max_length=[0-9]+; no silent truncation",
            error,
        )
        is not None
    )


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode()


def validate_response(response, questions):
    answers = response.get("answers", {})
    if set(answers) != set(questions):
        raise ValueError("missing or unexpected answers")
    for answer in answers.values():
        probabilities = answer.get("probabilities", {})
        if set(probabilities) != ALTERNATIVES:
            raise ValueError("missing or unexpected alternatives")
        values = list(probabilities.values())
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
            for v in values
        ):
            raise ValueError("non-finite or out-of-range probabilities")
        if abs(sum(values) - 1) > 1e-4:
            raise ValueError("probabilities do not sum to one")


@contextmanager
def writer_lock(path):
    # A persistent advisory lock releases on process exit, including SIGKILL.
    import fcntl

    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another writer owns {path}") from exc
        yield


def append(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def post(url, request, timeout):
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/systemone",
        data=canonical(request),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read().decode("utf-8")
    return raw


def run(args):
    started = time.monotonic()
    deadline = started + args.max_seconds
    schema_bytes = args.schema.read_bytes()
    schema = json.loads(schema_bytes)
    if set(schema["criteria"]) != ALTERNATIVES:
        raise ValueError(
            "schema must contain exactly the six degree/evidence alternatives"
        )
    features = args.features.split(",") if args.features else list(schema["questions"])
    if (
        not features
        or len(set(features)) != len(features)
        or not set(features) <= set(schema["questions"])
    ):
        raise ValueError("features must be unique schema question IDs")
    questions = {
        key: {
            "type": "choice",
            "instructions": schema["questions"][key],
            "criteria": schema["criteria"],
        }
        for key in features
    }
    schema_hash = digest(
        canonical({"schema": schema, "features": features, "model": args.model})
    )
    provenance = {
        "schema_path": str(args.schema.resolve()),
        "schema_file_hash": digest(schema_bytes),
        "schema_hash": schema_hash,
        "model_metadata_path": str(args.model_metadata.resolve()),
        "model_metadata_hash": digest(args.model_metadata.read_bytes()),
        "features": features,
        "url": args.url,
        "model": args.model,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"shard-{args.shard_index:05d}-of-{args.shard_count:05d}"
    results_path = args.output_dir / f"{stem}.results.jsonl"
    counts = {"seen": 0, "skipped": 0, "succeeded": 0, "row_errors": 0, "requests": 0}
    status = "complete"
    with writer_lock(args.output_dir / f"{stem}.lock"):
        done = set()
        if results_path.exists():
            # A torn final append is evidence of an interrupted write: fail closed.
            for line in results_path.read_text().splitlines():
                result = json.loads(line)
                done.add(
                    tuple(
                        result[k]
                        for k in (
                            "product_id",
                            "domain",
                            "source_hash",
                            "schema_hash",
                            "model_metadata_hash",
                        )
                    )
                )
        with (
            args.input.open("rb") as source,
            results_path.open("a") as results,
            (args.output_dir / f"{stem}.attempts.jsonl").open("a") as attempts,
            (args.output_dir / f"{stem}.errors.jsonl").open("a") as errors,
        ):
            for index, raw_line in enumerate(source):
                if index % args.shard_count != args.shard_index:
                    continue
                if time.monotonic() >= deadline:
                    status = "wall_cap"
                    break
                counts["seen"] += 1
                record = {
                    **provenance,
                    "line_number": index + 1,
                    "source_hash": digest(raw_line),
                    "timestamp": time.time(),
                }
                request = None
                try:
                    product = json.loads(raw_line)
                    metadata = product["metadata"]
                    product_id = metadata["parent_asin"]
                    domain = product["domain"]
                    if (
                        not isinstance(product_id, str)
                        or not product_id
                        or not isinstance(domain, str)
                        or not domain
                    ):
                        raise ValueError(
                            "product ID and domain must be nonempty strings"
                        )
                    record.update(product_id=product_id, domain=domain)
                    key = tuple(
                        record[k]
                        for k in (
                            "product_id",
                            "domain",
                            "source_hash",
                            "schema_hash",
                            "model_metadata_hash",
                        )
                    )
                    if key in done:
                        counts["skipped"] += 1
                        continue
                    request = {
                        "model": args.model,
                        "state": {
                            "evidence_policy": schema["shared_instruction"],
                            "product_metadata": metadata,
                        },
                        "questions": questions,
                    }
                    if len(canonical(request)) > args.max_request_bytes:
                        raise ValueError(
                            "request exceeds max-request-bytes; metadata was not truncated"
                        )
                except (ValueError, KeyError, TypeError) as exc:
                    counts["row_errors"] += 1
                    append(
                        errors,
                        {
                            **record,
                            "error": str(exc),
                            "raw_source": raw_line.decode("utf-8", errors="replace"),
                            "request": request,
                        },
                    )
                    if counts["row_errors"] > args.max_row_errors:
                        status = "row_error_budget"
                        break
                    continue
                append(attempts, {**record, "event": "request", "request": request})
                counts["requests"] += 1
                response_raw = None
                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        status = "wall_cap"
                        break
                    response_raw = post(
                        args.url, request, min(args.request_timeout, remaining)
                    )
                    append(
                        attempts,
                        {**record, "event": "response", "raw_response": response_raw},
                    )
                    response = json.loads(response_raw)
                    validate_response(response, questions)
                except urllib.error.HTTPError as exc:
                    body = exc.read().decode("utf-8", errors="replace")
                    append(
                        errors,
                        {
                            **record,
                            "error": str(exc),
                            "raw_response": body,
                            "request": request,
                        },
                    )
                    if (
                        exc.code in (413, 422)
                        or is_context_overflow(exc.code, body)
                        or (exc.code == 400 and context_overflow(body))
                    ):
                        counts["row_errors"] += 1
                        if counts["row_errors"] <= args.max_row_errors:
                            continue
                        status = "row_error_budget"
                    else:
                        status = "server_failure"
                    break
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    append(
                        errors,
                        {
                            **record,
                            "error": f"{type(exc).__name__}: {exc}",
                            "raw_response": response_raw,
                            "request": request,
                        },
                    )
                    status = "server_failure"
                    break
                append(results, {**record, "request": request, "response": response})
                done.add(key)
                counts["succeeded"] += 1
                print(
                    json.dumps(
                        {
                            "event": "product_completed",
                            "product_id": product_id,
                            "domain": domain,
                            **counts,
                            "elapsed_seconds": time.monotonic() - started,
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
        with (args.output_dir / f"{stem}.summaries.jsonl").open("a") as summaries:
            append(summaries, summary)
        print(json.dumps(summary), flush=True)
    return (
        0
        if status in ("complete", "wall_cap")
        and (counts["succeeded"] or counts["skipped"])
        else 1
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "schema", "output-dir", "model-metadata"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="open-jev")
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--max-request-bytes", type=int, default=2_000_000)
    parser.add_argument("--max-row-errors", type=int, default=20)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--features", help="comma-separated schema question IDs")
    args = parser.parse_args(argv)
    if (
        not 0 <= args.shard_index < args.shard_count
        or args.max_seconds <= 0
        or not math.isfinite(args.max_seconds)
        or args.request_timeout <= 0
        or not math.isfinite(args.request_timeout)
        or args.max_row_errors < 0
        or args.max_request_bytes <= 0
    ):
        parser.error("invalid shard, time, size, or error budget")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
