"""Verify supervisor failures without launching training or any subprocess."""

import json
import subprocess

from recsysup.training import ranking_run


def test_supervisor_retains_failure_before_worker_initialization(tmp_path, monkeypatch):
    class FailedChild:
        def wait(self, timeout):
            return 7

    monkeypatch.setattr(ranking_run, "repository_root", lambda _: tmp_path)
    monkeypatch.setattr(ranking_run.subprocess, "Popen", lambda *a, **k: FailedChild())
    assert ranking_run.main(["--variant", "mf", "--max-seconds", "10"]) == 7
    path = next(tmp_path.glob("research/experiments/*/artifacts/*/run.json"))
    record = json.loads(path.read_text())
    assert record["status"] == "failed"
    assert record["exit_code"] == 7
    assert (path.parent / "process.log").exists()


def test_supervisor_times_out_and_terminates_only_owned_child(tmp_path, monkeypatch):
    class SlowChild:
        terminated = False

        def wait(self, timeout):
            if not self.terminated:
                raise subprocess.TimeoutExpired("fake-worker", timeout)
            return -15

        def terminate(self):
            self.terminated = True

    child = SlowChild()
    monkeypatch.setattr(ranking_run, "repository_root", lambda _: tmp_path)
    monkeypatch.setattr(ranking_run.subprocess, "Popen", lambda *a, **k: child)
    assert ranking_run.main(["--variant", "mf-text", "--max-seconds", "1"]) == 124
    assert child.terminated
    path = next(tmp_path.glob("research/experiments/*/artifacts/*/run.json"))
    record = json.loads(path.read_text())
    assert record["status"] == "timed-out"
    assert record["exit_code"] == 124
    assert record["ended_at"]
