"""Server ownership checks do not require model weights or CUDA."""

import json
import socket
import subprocess
import sys

from recsysup.extraction.product_job import main, terminate


def test_occupied_non_http_port_cannot_supply_another_models_answers(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        result = main(
            [
                "--checkpoint",
                str(tmp_path / "unused"),
                "--output-dir",
                str(tmp_path / "run"),
                "--max-seconds",
                "60",
                "--port",
                str(port),
            ]
        )
    assert result == 1
    summary = json.loads((tmp_path / "run" / "job-summary.json").read_text())
    assert "occupied" in summary["error"]
    assert "health" not in summary


def test_cleanup_stops_owned_process_group():
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        terminate(process)
        assert process.poll() is not None
        terminate(process)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_native_job_accepts_native_health_and_keeps_joint_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    fake_server = tmp_path / "llama-server"
    fake_server.write_text(
        f"#!{sys.executable}\n"
        + """import json,sys
from http.server import BaseHTTPRequestHandler,HTTPServer
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_GET(self):
  self.send_response(200);self.end_headers();self.wfile.write(b'{"status":"ok"}')
 def do_POST(self):
  body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  answers={k:{'type':'choice','choice':'unknown','probabilities':{c:float(c=='unknown') for c in q['criteria']}} for k,q in body['questions'].items()}
  self.send_response(200);self.end_headers();self.wfile.write(json.dumps({'model':'fake-clef','answers':answers}).encode())
HTTPServer(('127.0.0.1',int(sys.argv[sys.argv.index('--port')+1])),Handler).serve_forever()
"""
    )
    fake_server.chmod(0o755)
    schema = tmp_path / "schema.json"
    schema.write_text(
        json.dumps(
            {
                "shared_instruction": "Use only metadata; missing evidence is unknown.",
                "questions": {"durability": "How durable is the product?"},
                "criteria": {
                    key: key
                    for key in (
                        "none",
                        "low",
                        "moderate",
                        "high",
                        "unknown",
                        "not_applicable",
                    )
                },
            }
        )
    )
    source = tmp_path / "input.jsonl"
    source.write_text(
        json.dumps({"domain": "toy", "metadata": {"parent_asin": "one"}}) + "\n"
    )
    checkpoint = tmp_path / "model.gguf"
    checkpoint.write_text("Fake server never reads weights")
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = available.getsockname()[1]
    result = main(
        [
            "--engine",
            "llama-cpp",
            "--server-binary",
            str(fake_server),
            "--checkpoint",
            str(checkpoint),
            "--model-alias",
            "fake-clef",
            "--output-dir",
            str(tmp_path / "supervisor"),
            "--max-seconds",
            "45",
            "--max-length",
            "8192",
            "--port",
            str(port),
            "--",
            "--input",
            str(source),
            "--schema",
            str(schema),
            "--model-metadata",
            str(checkpoint),
            "--model",
            "fake-clef",
            "--output-dir",
            str(tmp_path / "results"),
        ]
    )
    assert result == 0
    runtime = json.loads((tmp_path / "supervisor/runtime.json").read_text())
    assert runtime["health"] == {"status": "ok"}
    command = runtime["server_command"]
    for flag in ("-c", "-b", "-ub"):
        assert command[command.index(flag) + 1] == "8192"
    assert "--no-context-shift" in command
    row = json.loads(next((tmp_path / "results").glob("*.results.jsonl")).read_text())
    assert row["response"]["answers"]["durability"]["choice"] == "unknown"
