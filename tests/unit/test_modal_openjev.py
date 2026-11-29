"""Offline request, probability, failure retention, and single-call budget checks."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("modal")
SPEC = importlib.util.spec_from_file_location(
    "modal_openjev", Path(__file__).resolve().parents[2] / "scripts/modal_openjev.py"
)
assert SPEC is not None and SPEC.loader is not None
wrapper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wrapper)


def answer(body):
    return {
        "model": "openjev-0.1",
        "answers": {
            key: {
                "type": "choice",
                "choice": "unknown",
                "confidence": 1.0,
                "probabilities": {
                    name: float(name == "unknown") for name in question["criteria"]
                },
            }
            for key, question in body["questions"].items()
        },
    }


def test_defaults_and_budget():
    requests = wrapper.validate_requests(wrapper.default_requests())
    assert len(requests) == 6
    assert set(requests[0]["questions"]) == {
        "price",
        "quality_durability",
        "ease_of_use",
    }
    assert "No evidence" in requests[0]["questions"]["price"]["criteria"]["unknown"]
    assert (
        "Conflicting or conditional"
        in requests[0]["questions"]["price"]["criteria"]["mixed"]
    )
    assert wrapper.RATE_PER_SECOND * (650 + 60 + 2) < 1.31
    assert "@sha256:" in wrapper.IMAGE


@pytest.mark.parametrize(
    "key,value", [("samples", 2), ("steps", 2), ("think", 1), ("model", "other")]
)
def test_requests_cannot_expand_work(key, value):
    requests = wrapper.default_requests()
    requests[0][key] = value
    with pytest.raises(ValueError):
        wrapper.validate_requests(requests)


def test_missing_explicit_unknown_is_rejected():
    requests = wrapper.default_requests()
    del requests[0]["questions"]["price"]["criteria"]["unknown"]
    with pytest.raises(ValueError, match="unknown and mixed"):
        wrapper.validate_requests(requests)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_non_probability_is_rejected(bad):
    body = wrapper.default_requests()[0]
    response = answer(body)
    response["answers"]["price"]["probabilities"]["unknown"] = bad
    with pytest.raises(ValueError, match="finite"):
        wrapper.validate_response(body, response)


def test_response_schema_normalization_and_maximum():
    body = wrapper.default_requests()[0]
    response = answer(body)
    wrapper.validate_response(body, response)
    bad = copy.deepcopy(response)
    del bad["answers"]["ease_of_use"]
    with pytest.raises(ValueError, match="identifiers"):
        wrapper.validate_response(body, bad)
    bad = copy.deepcopy(response)
    bad["answers"]["price"]["probabilities"]["yes"] = 0.5
    with pytest.raises(ValueError, match="sum"):
        wrapper.validate_response(body, bad)
    response["answers"]["price"]["choice"] = "yes"
    with pytest.raises(ValueError, match="maximum"):
        wrapper.validate_response(body, response)


def test_startup_failure_retains_log_environment_and_stops(monkeypatch):
    stopped = []

    def launch(command, **kwargs):
        assert command == ["/usr/local/bin/openjev-entrypoint"]
        assert kwargs["start_new_session"] is True
        assert kwargs["env"]["PATH"].startswith("/opt/venv/bin:")
        kwargs["stdout"].write(b"vllm failed: synthetic fixture\n")
        return SimpleNamespace(pid=12345, poll=lambda: 1, returncode=1)

    monkeypatch.setattr(wrapper.subprocess, "Popen", launch)
    monkeypatch.setattr(wrapper, "stop_process_groups", lambda p: stopped.append(p.pid))
    monkeypatch.setattr(
        wrapper.subprocess,
        "check_output",
        lambda cmd, **kw: (
            json.dumps({"executable": "/opt/venv/bin/python"})
            if cmd[0] == "/opt/venv/bin/python"
            else "B200, 180000 MiB"
        ),
    )
    result = wrapper.run_smoke(wrapper.default_requests(), {"fixture": True})
    assert result["ok"] is False
    assert "exited during startup" in result["error"]
    assert "synthetic fixture" in result["startup_log"]
    assert stopped == [12345]
    assert result["wall_seconds"] < 5


def test_local_call_saves_failure_once(monkeypatch, tmp_path):
    calls = []

    def remote(bodies, provenance):
        calls.append(provenance)
        return {"ok": False, "error": "fixture", "startup_log": "startup failed"}

    monkeypatch.setattr(wrapper, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(wrapper, "smoke", SimpleNamespace(remote=remote))
    with pytest.raises(RuntimeError, match="retained evidence"):
        wrapper.main()
    assert len(calls) == 1
    outputs = list(tmp_path.iterdir())
    assert len(outputs) == 1
    assert (outputs[0] / "startup.log").read_text() == "startup failed"
    assert json.loads((outputs[0] / "result.json").read_text())["ok"] is False
    assert (outputs[0] / "modal_openjev.py").is_file()
