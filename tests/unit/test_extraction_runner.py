"""Runner contracts: transport policy and durable incremental extraction."""

import io
import json
import sqlite3
import threading
import urllib.error
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock, patch

import pytest

from recsysup.extraction.runner import (
    ContextOverflow,
    NoRedirect,
    decide,
    parser,
    run,
    windows,
)
from recsysup.extraction.store import Store


def feature(kind="noul"):
    return {
        "id": kind,
        "version": 1,
        "description": "Test feature",
        "question": {
            "type": kind,
            "instructions": "Test question",
            "criteria": {"true": "Yes", "false": "No"},
        },
    }


def response():
    return {"model": "test", "answers": {"noul": {"type": "noul", "noul": 0.7}}}


def http_response(raw):
    result = MagicMock()
    result.__enter__.return_value = result
    result.read.return_value = json.dumps(raw).encode()
    result.headers = {"X-Jev-Worker": "lab01"}
    return result


def http_error(code, detail):
    return urllib.error.HTTPError(
        "http://test", code, "error", {}, io.BytesIO(detail.encode())
    )


def llama_error(code, kind, message):
    return http_error(
        code, json.dumps({"error": {"code": code, "type": kind, "message": message}})
    )


@pytest.fixture
def local_server():
    observed = {"requests": [], "redirect": False}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            observed["requests"].append(
                (
                    self.path,
                    self.headers.get("Authorization"),
                    json.loads(self.rfile.read(length)),
                )
            )
            if observed["redirect"]:
                self.send_response(307)
                self.send_header("Location", "/must-not-receive-credential")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            raw = response()
            raw["answers"]["choice"] = {
                "type": "choice",
                "choice": "true",
                "probabilities": {"true": 0.8, "false": 0.2},
            }
            body = json.dumps(raw).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Jev-Worker", "local-test")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", observed
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_actual_http_mixed_response_and_authorization(local_server):
    url, observed = local_server
    payload = {
        "state": "test review",
        "questions": {
            "noul": feature()["question"],
            "choice": feature("choice")["question"],
        },
    }
    raw, worker = decide(url, "test-secret", payload, [feature(), feature("choice")])
    assert raw["answers"]["choice"]["choice"] == "true"
    assert worker == "local-test"
    assert observed["requests"] == [("/v1/systemone", "Bearer test-secret", payload)]


def test_actual_http_redirect_is_not_followed(local_server):
    url, observed = local_server
    observed["redirect"] = True
    with pytest.raises(RuntimeError, match="HTTP 307"):
        decide(url, "test-secret", {}, [feature()])
    assert len(observed["requests"]) == 1
    assert observed["requests"][0][0] == "/v1/systemone"


def arguments(tmp_path, rows=None, concurrency=1):
    (tmp_path / "features.json").write_text(json.dumps({"features": [feature()]}))
    (tmp_path / "state.txt").write_text("Test instruction")
    (tmp_path / "key.txt").write_text("test-key")
    (tmp_path / "input.jsonl").write_text(
        "\n".join(
            json.dumps(row) for row in (rows or [{"row_id": 1, "text": "abcdefgh"}])
        )
    )
    return parser().parse_args(
        [
            "--input",
            str(tmp_path / "input.jsonl"),
            "--features",
            str(tmp_path / "features.json"),
            "--state-file",
            str(tmp_path / "state.txt"),
            "--api-key-file",
            str(tmp_path / "key.txt"),
            "--db",
            str(tmp_path / "results.sqlite"),
            "--dataset",
            "test-v1",
            "--model-id",
            "test-model-v1",
            "--url",
            "http://test",
            "--concurrency",
            str(concurrency),
        ]
    )


def test_retry_503_then_validate_mixed_answers():
    raw = response()
    raw["answers"]["choice"] = {
        "type": "choice",
        "choice": "true",
        "probabilities": {"true": 0.8, "false": 0.2},
    }
    with (
        patch(
            "urllib.request.OpenerDirector.open",
            side_effect=[http_error(503, "unavailable"), http_response(raw)],
        ) as request,
        patch("time.sleep") as sleep,
    ):
        result, worker = decide(
            "http://test", "secret", {}, [feature(), feature("choice")], retries=1
        )
    assert result == raw
    assert worker == "lab01"
    assert request.call_count == 2
    sleep.assert_called_once_with(1)


def test_generic_400_is_not_retried():
    with (
        patch(
            "urllib.request.OpenerDirector.open",
            side_effect=http_error(400, "invalid question"),
        ) as request,
        patch("time.sleep") as sleep,
        pytest.raises(RuntimeError, match="HTTP 400"),
    ):
        decide("http://test", "secret", {}, [feature()])
    assert request.call_count == 1
    sleep.assert_not_called()


@pytest.mark.parametrize(
    ("code", "kind", "message"),
    [
        (400, "exceed_context_size_error", "request exceeds the available context"),
        (
            500,
            "server_error",
            (
                "input (32 tokens) is too large to process. "
                "increase the physical batch size (current batch size: 16)"
            ),
        ),
    ],
)
def test_prompt_overflow_requests_split_without_identical_retry(code, kind, message):
    with (
        patch(
            "urllib.request.OpenerDirector.open",
            side_effect=llama_error(code, kind, message),
        ) as request,
        pytest.raises(ContextOverflow),
    ):
        decide("http://test", "secret", {}, [feature()])
    assert request.call_count == 1


@pytest.mark.parametrize(
    ("code", "kind", "message"),
    [
        (
            400,
            "invalid_request_error",
            (
                "the question and its options (32 tokens) are too large to process. "
                "increase the batch size (current batch size: 16)"
            ),
        ),
        (
            500,
            "server_error",
            "the current context does not support logits computation",
        ),
        (413, "proxy_error", "request body too large"),
    ],
)
def test_non_window_errors_leave_no_split_tree(tmp_path, code, kind, message):
    args = arguments(tmp_path)
    with (
        patch(
            "urllib.request.OpenerDirector.open",
            side_effect=llama_error(code, kind, message),
        ) as request,
        pytest.raises(RuntimeError, match=f"HTTP {code}") as failure,
    ):
        run(args)
    assert message in str(failure.value)
    assert request.call_count == 1
    with closing(sqlite3.connect(args.db)) as db:
        assert db.execute("SELECT COUNT(*) FROM splits").fetchone()[0] == 0


def test_redirect_cannot_forward_authorization():
    handler = NoRedirect()
    assert (
        handler.redirect_request(None, None, 302, "redirect", {}, "http://other")
        is None
    )
    with (
        patch(
            "urllib.request.OpenerDirector.open",
            side_effect=http_error(302, "redirect"),
        ) as request,
        pytest.raises(RuntimeError, match="HTTP 302"),
    ):
        decide("http://test", "secret", {}, [feature()])
    assert request.call_count == 1


def test_duplicate_text_retains_all_review_ids_and_resumes(tmp_path):
    args = arguments(
        tmp_path, [{"row_id": i, "text": "abcdefgh"} for i in range(3)], concurrency=2
    )
    with patch(
        "recsysup.extraction.runner.decide", return_value=(response(), "lab01")
    ) as request:
        run(args)
        assert request.call_count == 1
    with patch(
        "recsysup.extraction.runner.decide", side_effect=AssertionError("must reuse")
    ):
        result = run(args)
        assert result["saved_windows"] == 0
    with closing(sqlite3.connect(args.db)) as db:
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 3
        assert db.execute("SELECT COUNT(*) FROM windows").fetchone()[0] == 1


def test_partial_split_survives_failure_and_reuses_saved_child(tmp_path):
    args = arguments(tmp_path)

    def first_attempt(_url, _key, payload, *_args):
        text = payload["state"].split("<review>\n")[1].split("\n</review>")[0]
        if text == "abcdefgh":
            raise ContextOverflow("context")
        if text == "efgh":
            raise RuntimeError("worker failed")
        assert text == "abcd"
        return response(), "lab01"

    with (
        patch("recsysup.extraction.runner.decide", side_effect=first_attempt),
        pytest.raises(RuntimeError, match="worker failed"),
    ):
        run(args)
    partial = tmp_path / "partial.sqlite"
    with Store(args.db) as store:
        store.backup(partial)
    with patch(
        "recsysup.extraction.runner.decide", return_value=(response(), "lab02")
    ) as request:
        run(args)
        assert request.call_count == 1
        assert "<review>\nefgh\n</review>" in request.call_args.args[2]["state"]
    complete = tmp_path / "complete.sqlite"
    with Store(args.db) as store:
        store.backup(complete)
        recipe_id = store.db.execute("SELECT id FROM recipes").fetchone()[0]

    for path, spans in ((partial, [(0, 4)]), (complete, [(0, 4), (4, 8)])):
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("PRAGMA user_version").fetchone() == (1,)
            rows = db.execute(
                """
                SELECT reviews.review_id, windows.start, windows.end,
                       answers.feature_id, answers.feature_version, answers.value
                FROM reviews
                JOIN windows USING (text_hash)
                JOIN answers ON answers.window_id = windows.id
                WHERE reviews.dataset = ? AND windows.recipe_id = ?
                ORDER BY windows.start
                """,
                (args.dataset, recipe_id),
            ).fetchall()
        assert [
            (review, start, end, feature_id, version, json.loads(value))
            for review, start, end, feature_id, version, value in rows
        ] == [
            ("1", start, end, "noul", 1, response()["answers"]["noul"])
            for start, end in spans
        ]


def test_new_feature_version_gets_distinct_results(tmp_path):
    args = arguments(tmp_path)
    with patch(
        "recsysup.extraction.runner.decide", return_value=(response(), "lab01")
    ) as request:
        run(args)
        changed = feature()
        changed["version"] = 2
        changed["question"]["instructions"] = "Changed question"
        args.features.write_text(json.dumps({"features": [changed]}))
        run(args)
        assert request.call_count == 2
    with closing(sqlite3.connect(args.db)) as db:
        assert db.execute("SELECT COUNT(*) FROM windows").fetchone()[0] == 2


def test_windows_preserve_whitespace_and_trailing_text():
    text = "  first\nsecond   third  "
    spans = list(windows(text, 1))
    assert "".join(text[start:end] for start, end in spans) == text
    assert list(windows("  \n ", 400)) == []


def test_max_failures_skips_bad_window_and_resume_retries_it(tmp_path):
    rows = [{"row_id": i, "text": f"review {i}"} for i in range(3)]
    args = arguments(tmp_path, rows)
    args.max_failures = 1

    def flaky(_url, _key, payload, *_args):
        if "review 1" in payload["state"]:
            raise RuntimeError("JEV HTTP 500: invalid answer")
        return response(), "lab01"

    with patch("recsysup.extraction.runner.decide", side_effect=flaky):
        result = run(args)
    assert result["failed_windows"] == 1
    assert result["saved_windows"] == 2
    with closing(sqlite3.connect(args.db)) as db:
        assert db.execute("SELECT COUNT(*) FROM windows").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == 2
    with patch(
        "recsysup.extraction.runner.decide", return_value=(response(), "lab01")
    ) as request:
        result = run(args)
    assert request.call_count == 1
    assert result["saved_windows"] == 1


def test_failures_beyond_limit_stop_the_run(tmp_path):
    rows = [{"row_id": i, "text": f"review {i}"} for i in range(3)]
    args = arguments(tmp_path, rows)
    args.max_failures = 1
    with (
        patch(
            "recsysup.extraction.runner.decide",
            side_effect=RuntimeError("JEV HTTP 500: invalid answer"),
        ),
        pytest.raises(RuntimeError, match="invalid answer"),
    ):
        run(args)
