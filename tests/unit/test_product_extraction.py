import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from recsysup.extraction.products import (
    ALTERNATIVES,
    run,
    validate_response,
    writer_lock,
)


@pytest.fixture
def setup(tmp_path):
    schema = tmp_path / "schema.json"
    schema.write_text(
        json.dumps(
            {
                "criteria": dict.fromkeys(ALTERNATIVES, "description"),
                "questions": {"a": "Question A", "b": "Question B"},
                "shared_instruction": "metadata only",
            }
        )
    )
    source = tmp_path / "input.jsonl"
    source.write_text(
        "".join(
            json.dumps(
                {
                    "domain": "books",
                    "metadata": {"parent_asin": str(i), "title": "complete title"},
                }
            )
            + "\n"
            for i in range(3)
        )
    )
    model = tmp_path / "model.json"
    model.write_text('{"checkpoint":"fixed-revision"}')
    args = SimpleNamespace(
        input=source,
        schema=schema,
        model_metadata=model,
        output_dir=tmp_path / "out",
        features=None,
        model="open-jev",
        max_seconds=10,
        request_timeout=5,
        max_request_bytes=100000,
        max_row_errors=2,
        shard_index=0,
        shard_count=1,
    )
    requests = []
    state = {
        "status": 200,
        "bad": False,
        "first_error": None,
        "first_error_status": 400,
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if len(requests) == 1 and state["first_error"] is not None:
                self.send_response(state["first_error_status"])
                self.end_headers()
                self.wfile.write(json.dumps(state["first_error"]).encode())
                return
            self.send_response(state["status"])
            self.end_headers()
            probabilities = dict.fromkeys(ALTERNATIVES, 0.0)
            probabilities["unknown"] = 1.0 if not state["bad"] else 0.5
            self.wfile.write(
                json.dumps(
                    {
                        "answers": {
                            key: {"probabilities": probabilities}
                            for key in request["questions"]
                        }
                    }
                ).encode()
            )

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    args.url = f"http://127.0.0.1:{server.server_port}"
    yield args, requests, state
    server.shutdown()
    server.server_close()
    thread.join()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_http_resume_and_changed_input_and_feature_partition(setup):
    args, requests, _ = setup
    assert run(args) == 0
    assert len(requests) == 3
    assert run(args) == 0
    assert len(requests) == 3
    args.input.write_text(
        args.input.read_text().replace("complete title", "changed title", 1)
    )
    assert run(args) == 0
    assert len(requests) == 4
    args.features = "b"
    assert run(args) == 0
    assert len(requests) == 7
    assert set(requests[-1]["questions"]) == {"b"}
    result = rows(next(args.output_dir.glob("*.results.jsonl")))[0]
    assert (
        len(result["source_hash"])
        == len(result["schema_hash"])
        == len(result["model_metadata_hash"])
        == 64
    )
    assert result["request"]["state"]["product_metadata"]["title"] == "complete title"
    assert len(rows(next(args.output_dir.glob("*.attempts.jsonl")))) == 14


@pytest.mark.parametrize("status,bad", [(503, False), (200, True)])
def test_systemic_failure_stops_after_first_request(setup, status, bad):
    args, requests, state = setup
    state.update(status=status, bad=bad)
    assert run(args) == 1
    assert len(requests) == 1
    assert (
        rows(next(args.output_dir.glob("*.summaries.jsonl")))[0]["status"]
        == "server_failure"
    )
    assert rows(next(args.output_dir.glob("*.errors.jsonl")))[0]["raw_response"]


def test_oversized_rows_are_preserved_without_requests(setup):
    args, requests, _ = setup
    args.max_request_bytes = 1
    assert run(args) == 1
    assert requests == []
    errors = rows(next(args.output_dir.glob("*.errors.jsonl")))
    assert len(errors) == 3
    assert "complete title" in errors[0]["raw_source"]


def test_shards_cover_each_product_once(setup):
    args, requests, _ = setup
    args.shard_count = 2
    assert run(args) == 0
    args.shard_index = 1
    assert run(args) == 0
    assert sorted(r["state"]["product_metadata"]["parent_asin"] for r in requests) == [
        "0",
        "1",
        "2",
    ]


def test_each_completed_product_reports_progress(setup, capsys):
    args, _, _ = setup
    assert run(args) == 0
    output = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    progress = [row for row in output if row.get("event") == "product_completed"]
    assert [row["product_id"] for row in progress] == ["0", "1", "2"]
    assert [row["succeeded"] for row in progress] == [1, 2, 3]
    assert all(row["elapsed_seconds"] >= 0 for row in progress)


def test_context_overflow_400_retains_error_and_continues(setup):
    args, requests, state = setup
    error = "Input length 5000 exceeds max_length=4096; no silent truncation"
    state["first_error"] = {"error": error}
    assert run(args) == 0
    assert len(requests) == 3
    results = rows(next(args.output_dir.glob("*.results.jsonl")))
    assert [row["product_id"] for row in results] == ["1", "2"]
    errors = rows(next(args.output_dir.glob("*.errors.jsonl")))
    assert len(errors) == 1
    assert json.loads(errors[0]["raw_response"]) == {"error": error}
    assert (
        errors[0]["request"]["state"]["product_metadata"]["title"] == "complete title"
    )
    summary = rows(next(args.output_dir.glob("*.summaries.jsonl")))[0]
    assert summary["row_errors"] == 1
    assert summary["succeeded"] == 2


@pytest.mark.parametrize(
    "status,error",
    [
        (400, {"type": "exceed_context_size_error", "message": "input too long"}),
        (
            500,
            {
                "type": "server_error",
                "message": "input (9000 tokens) is too large to process. increase the physical batch size (current batch size: 8192)",
            },
        ),
    ],
)
def test_native_joint_prompt_limit_preserves_error_and_continues(setup, status, error):
    args, requests, state = setup
    state.update(first_error_status=status, first_error={"error": error})
    assert run(args) == 0
    assert len(requests) == 3
    assert len(rows(next(args.output_dir.glob("*.results.jsonl")))) == 2
    record = rows(next(args.output_dir.glob("*.errors.jsonl")))[0]
    assert json.loads(record["raw_response"])["error"] == error


@pytest.mark.parametrize(
    "error",
    [
        {"error": "invalid model"},
        {"error": "Input length 5000 exceeds max_length=4096"},
        {"detail": "Input length 5000 exceeds max_length=4096; no silent truncation"},
    ],
)
def test_unrelated_400_still_stops(setup, error):
    args, requests, state = setup
    state["first_error"] = error
    assert run(args) == 1
    assert len(requests) == 1
    assert (
        rows(next(args.output_dir.glob("*.summaries.jsonl")))[0]["status"]
        == "server_failure"
    )


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -1, 1.01])
def test_reject_invalid_probabilities(value):
    probabilities = dict.fromkeys(ALTERNATIVES, 0)
    probabilities["unknown"] = value
    with pytest.raises(ValueError):
        validate_response({"answers": {"a": {"probabilities": probabilities}}}, {"a"})


def test_concurrent_writer_rejected(tmp_path):
    with (
        writer_lock(tmp_path / "writer.lock"),
        pytest.raises(RuntimeError),
        writer_lock(tmp_path / "writer.lock"),
    ):
        pass
