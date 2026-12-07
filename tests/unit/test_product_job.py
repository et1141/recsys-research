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
