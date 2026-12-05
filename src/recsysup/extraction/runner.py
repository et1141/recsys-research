"""Bounded, resumable native JEV extraction using the standard library."""

import argparse
import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from .schema import canonical, load_features, validate_response
from .store import Store

CLIENT_VERSION = "jev-extraction-v1"


class ContextOverflow(ValueError):
    """The server explicitly reports that a window exceeds its limits."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Do not forward the fleet credential to a redirect destination."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Window:
    text_hash: str
    text: str
    start: int
    end: int


def windows(text, words):
    """Yield contiguous character spans, preserving whitespace exactly."""
    if not text.strip():
        return
    start = 0
    for index, match in enumerate(re.finditer(r"\S+", text)):
        if index and index % words == 0:
            yield start, match.start()
            start = match.start()
    yield start, len(text)


def is_context_overflow(status, detail):
    try:
        body = json.loads(detail)
    except json.JSONDecodeError:
        return False
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return False
    if status == 400 and error.get("type") == "exceed_context_size_error":
        return True
    # In b12676 this is a limit on the whole prompt. An invalid request
    # reporting a limit on the fixed question and options cannot be split.
    message = error.get("message")
    return (
        status == 500
        and error.get("type") == "server_error"
        and isinstance(message, str)
        and re.fullmatch(
            r"input \(\d+ tokens\) is too large to process\. "
            r"increase the physical batch size \(current batch size: \d+\)",
            message,
        )
        is not None
    )


def decide(url, key, payload, features, timeout=600, retries=5):
    """Retry transport failures only; distinguish explicit context overflow."""
    body = canonical(payload).encode("utf-8")
    opener = urllib.request.build_opener(NoRedirect())
    for attempt in range(retries + 1):
        request = urllib.request.Request(
            url.rstrip("/") + "/v1/systemone",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )
        try:
            with opener.open(request, timeout=timeout) as response:
                raw = json.load(response)
                worker = response.headers.get("X-Jev-Worker")
            validate_response(raw, features)
            return raw, worker
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            if is_context_overflow(error.code, detail):
                raise ContextOverflow(f"HTTP {error.code}: {detail[:1000]}") from error
            if error.code not in {502, 503} or attempt == retries:
                raise RuntimeError(f"JEV HTTP {error.code}: {detail[:1000]}") from error
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            OSError,
            http.client.HTTPException,
        ):
            if attempt == retries:
                raise
        time.sleep(min(2**attempt, 30))
    raise AssertionError("unreachable")


def review_windows(path, dataset, store, words, limit):
    """Read source rows without materializing the dataset or its work queue."""
    count = 0
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            if limit and count >= limit:
                return
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"Expected a review object at input line {line_number}")
            review_id = row.get("review_id", row.get("row_id"))
            if type(review_id) not in (int, str) or not str(review_id):
                raise ValueError(f"Invalid review ID at input line {line_number}")
            text = row.get("text")
            if not isinstance(text, str):
                raise TypeError(f"Invalid review text at input line {line_number}")
            text_hash = store.add_review(dataset, str(review_id), text)
            count += 1
            for start, end in windows(text, words):
                yield Window(text_hash, text, start, end)


def run(args):
    features = load_features(args.features, args.select)
    prefix = args.state_file.read_text(encoding="utf-8")
    if not prefix.strip():
        raise ValueError("State instruction must not be empty")
    key = args.api_key_file.expanduser().read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError("API key file is empty")
    metadata = (
        json.loads(args.model_metadata.read_text(encoding="utf-8"))
        if args.model_metadata
        else {}
    )
    questions = {feature["id"]: feature["question"] for feature in features}
    recipe = {
        "client_version": CLIENT_VERSION,
        "implementation_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in ("runner.py", "schema.py", "store.py")
        },
        "state_prefix": prefix,
        "state_wrapper": "\n<review>\n{text}\n</review>",
        "questions": questions,
        "words": args.words,
        "segmentation": "contiguous-word-windows-overflow-character-bisection-v1",
    }
    saved = reused = splits = failed = 0
    with (
        Store(args.db) as store,
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
    ):
        recipe_id = store.register(args.model_id, metadata, features, recipe)
        print(json.dumps({"stage": "start", "recipe_id": recipe_id}), flush=True)
        source = iter(
            review_windows(args.input, args.dataset, store, args.words, args.limit)
        )
        children = deque()
        pending = {}
        active = set()
        exhausted = False
        failure = None
        while pending or children or not exhausted:
            while len(pending) < args.concurrency and not failure:
                if children:
                    window = children.popleft()
                elif not exhausted:
                    try:
                        window = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                    except Exception as error:  # noqa: BLE001 -- drain and commit in-flight work before re-raising
                        failure = error
                        break
                else:
                    break
                identity = (window.text_hash, window.start, window.end)
                if identity in active:
                    continue
                if store.completed(
                    window.text_hash, recipe_id, window.start, window.end
                ):
                    reused += 1
                    continue
                middle = store.split_point(
                    window.text_hash, recipe_id, window.start, window.end
                )
                if middle is not None:
                    children.extend(
                        (
                            Window(window.text_hash, window.text, window.start, middle),
                            Window(window.text_hash, window.text, middle, window.end),
                        )
                    )
                    continue
                payload = {
                    "state": prefix
                    + "\n<review>\n"
                    + window.text[window.start : window.end]
                    + "\n</review>",
                    "questions": questions,
                }
                future = pool.submit(
                    decide, args.url, key, payload, features, args.timeout, args.retries
                )
                pending[future] = window, payload
                active.add(identity)
            if not pending:
                if failure:
                    raise failure
                continue
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                window, payload = pending.pop(future)
                active.remove((window.text_hash, window.start, window.end))
                try:
                    raw, worker = future.result()
                    store.save(
                        window.text_hash,
                        recipe_id,
                        window.start,
                        window.end,
                        payload,
                        raw,
                        worker,
                    )
                    saved += 1
                    if saved <= 5 or saved % 100 == 0:
                        print(
                            json.dumps(
                                {
                                    "stage": "progress",
                                    "saved_windows": saved,
                                    "reused_windows": reused,
                                }
                            ),
                            flush=True,
                        )
                except ContextOverflow as error:
                    if window.end - window.start <= 1:
                        failure = error
                        continue
                    middle = (window.start + window.end) // 2
                    store.split(
                        window.text_hash, recipe_id, window.start, window.end, middle
                    )
                    children.extend(
                        (
                            Window(window.text_hash, window.text, window.start, middle),
                            Window(window.text_hash, window.text, middle, window.end),
                        )
                    )
                    splits += 1
                except Exception as error:  # noqa: BLE001 -- preserve other completed windows before re-raising
                    if failed < args.max_failures:
                        # Nothing is stored for this window, so a later resume retries it.
                        failed += 1
                        print(
                            json.dumps(
                                {
                                    "stage": "failed_window",
                                    "text_hash": window.text_hash,
                                    "start": window.start,
                                    "end": window.end,
                                    "error": f"{type(error).__name__}: {error}"[:500],
                                }
                            ),
                            flush=True,
                        )
                    else:
                        failure = error
            if failure and not pending:
                raise failure
    result = {
        "stage": "complete",
        "saved_windows": saved,
        "reused_windows": reused,
        "split_windows": splits,
        "failed_windows": failed,
    }
    print(json.dumps(result), flush=True)
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSONL with row_id (or review_id) and text",
    )
    result.add_argument("--dataset", required=True, help="Stable source namespace")
    result.add_argument("--features", type=Path, required=True)
    result.add_argument(
        "--select", nargs="+", help="Feature IDs; default: all definitions"
    )
    result.add_argument(
        "--db", type=Path, required=True, help="SQLite file on a local disk"
    )
    result.add_argument("--url", required=True)
    result.add_argument(
        "--api-key-file", type=Path, default=Path("~/.config/jev-fleet/api_key")
    )
    result.add_argument(
        "--model-id", required=True, help="Operator-defined immutable model version"
    )
    result.add_argument("--model-metadata", type=Path)
    result.add_argument(
        "--state-file", type=Path, required=True, help="Shared review instruction text"
    )
    result.add_argument("--words", type=int, default=400)
    result.add_argument("--concurrency", type=int, default=34)
    result.add_argument("--retries", type=int, default=5)
    result.add_argument("--timeout", type=float, default=600)
    result.add_argument(
        "--max-failures",
        type=int,
        default=0,
        help="Windows with a non-retryable error to log and skip before stopping",
    )
    result.add_argument(
        "--limit", type=int, default=0, help="Maximum source rows; zero means all"
    )
    return result


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if (
        min(args.words, args.concurrency, args.timeout) <= 0
        or min(args.retries, args.limit, args.max_failures) < 0
    ):
        cli.error(
            "Words, concurrency and timeout must be positive; "
            "retries, limit and max failures nonnegative"
        )
    run(args)
    return 0
