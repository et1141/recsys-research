import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from recsysup.extraction.cases import run


@pytest.fixture
def setup(tmp_path):
    questions = {
        "age": {
            "type": "choice",
            "instructions": "Age?",
            "criteria": {"adult": "Adult", "unknown": "No evidence"},
        },
        "style": {
            "type": "choice",
            "instructions": "Style?",
            "criteria": {
                "formal": "Formal",
                "casual": "Casual",
                "unknown": "No evidence",
            },
        },
        "trait": {
            "type": "noul",
            "instructions": "Trait?",
            "criteria": {"true": "Present", "false": "Absent"},
        },
        "degree": {
            "type": "score",
            "instructions": "Degree?",
            "criteria": ["Low", "High"],
        },
    }
    cases = [
        {
            "case_id": str(i),
            "domain": "books",
            "request": {
                "model": "original",
                "state": {"text": "Entire review\nwith whitespace", "id": i},
                "questions": questions,
            },
        }
        for i in range(3)
    ]
    source = tmp_path / "requests.jsonl"
    source.write_text("".join(json.dumps(case) + "\n" for case in cases))
    metadata = tmp_path / "model.json"
    metadata.write_text('{"revision":"fixed"}')
    args = SimpleNamespace(
        requests=source,
        output_dir=tmp_path / "out",
        model_metadata=metadata,
        model="selected",
        url=None,
        max_seconds=20,
        request_timeout=5,
    )
    state = {"mode": "valid"}
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(request)
            if len(received) == 1 and state["mode"] == "context":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(
                    b'{"error":{"type":"exceed_context_size_error","message":"too long"}}'
                )
                return
            self.send_response(200)
            self.end_headers()
            if state["mode"] == "malformed":
                self.wfile.write(b'{"bad":')
                return
            answers = {
                "age": {
                    "type": "choice",
                    "choice": "unknown",
                    "probabilities": {"adult": 0.1, "unknown": 0.9},
                },
                "style": {
                    "type": "choice",
                    "choice": "formal",
                    "probabilities": {"formal": 0.8, "casual": 0.1, "unknown": 0.1},
                },
                "trait": {"type": "noul", "noul": 0.4},
                "degree": {
                    "type": "score",
                    "probabilities": {"0": 0.25, "1": 0.75},
                    "legend": {"0": "Low", "1": "High"},
                    "score": 0.75,
                },
            }
            if state["mode"] == "wrong_type":
                answers["age"]["type"] = "noul"
            self.wfile.write(
                json.dumps({"model": "actual", "answers": answers}).encode()
            )

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    args.url = f"http://127.0.0.1:{server.server_port}"
    yield args, cases, received, state
    server.shutdown()
    server.server_close()
    thread.join()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_heterogeneous_valid_resume_order_and_exact_payload(setup):
    args, cases, received, _ = setup
    assert run(args) == 0
    assert run(args) == 0
    assert received == [{**case["request"], "model": "selected"} for case in cases]
    results = rows(args.output_dir / "cases.results.jsonl")
    assert [row["case_id"] for row in results] == ["0", "1", "2"]
    assert all(row["wall_seconds"] > 0 for row in results)
    assert all(
        len(row[key]) == 64
        for row in results
        for key in ("source_hash", "request_hash", "model_metadata_hash")
    )
    assert len(rows(args.output_dir / "cases.attempts.jsonl")) == 6
    assert rows(args.output_dir / "cases.summaries.jsonl")[-1]["skipped"] == 3


def test_wire_question_order_matches_sorted_product_baseline(setup):
    args, cases, received, _ = setup
    original_order = list(cases[0]["request"]["questions"])
    assert original_order != sorted(original_order)
    assert run(args) == 0
    for case, payload in zip(cases, received, strict=True):
        assert list(payload["questions"]) == sorted(original_order)
        assert payload["state"] == case["request"]["state"]
        assert payload["questions"] == case["request"]["questions"]
        assert payload == {**case["request"], "model": args.model}
    assert [payload["state"]["id"] for payload in received] == [0, 1, 2]
    assert (
        rows(args.output_dir / "cases.results.jsonl")[0]["wire_serialization"]
        == "products.canonical-sort-keys-v1"
    )


@pytest.mark.parametrize("mode", ["malformed", "wrong_type"])
def test_invalid_response_preserved_and_stops(setup, mode):
    args, _, received, state = setup
    state["mode"] = mode
    assert run(args) == 1
    assert len(received) == 1
    error = rows(args.output_dir / "cases.errors.jsonl")[0]
    assert error["raw_response"]
    assert error["wall_seconds"] > 0
    assert (
        rows(args.output_dir / "cases.attempts.jsonl")[-1]["raw_response"]
        == error["raw_response"]
    )


def test_context_overflow_preserved_and_other_cases_proceed(setup):
    args, _, received, state = setup
    state["mode"] = "context"
    assert run(args) == 1
    assert len(received) == 3
    assert [
        row["case_id"] for row in rows(args.output_dir / "cases.results.jsonl")
    ] == ["1", "2"]
    error = rows(args.output_dir / "cases.errors.jsonl")[0]
    assert error["context_overflow"] is True
    assert error["wall_seconds"] > 0
    assert (
        json.loads(error["raw_response"])["error"]["type"]
        == "exceed_context_size_error"
    )
