"""Exercise actual RecBole Config GPU-mask rewriting without GPU hardware."""

import os
from copy import deepcopy

import numpy as np
import pytest
import torch

from recsysup.data import sequential
from recsysup.data.sequential import SequentialBenchmark
from recsysup.training import sasrec_experiment as experiment


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    benchmark = SequentialBenchmark(
        user_tokens=np.array(["[PAD]", "u1", "u2"]),
        item_tokens=np.array(["[PAD]", "a", "b", "c", "d", "e", "f"]),
        train={1: [1, 2, 3], 2: [2, 1]},
        valid={1: 4, 2: 5},
        test={1: 5, 2: 6},
        manifest={},
        manifest_sha256="fixed-train-split",
    )
    monkeypatch.setattr(sequential, "prepare_sequential", lambda *_: benchmark)
    # Config still executes its real CUDA_VISIBLE_DEVICES=gpu_id rewrite, while
    # unavailable CUDA keeps all actual model operations on CPU for this test.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    root = tmp_path / "artifacts"
    experiment.save(
        root / "preparation/audit.json",
        {"files": {}, "split_manifest_sha256": benchmark.manifest_sha256},
    )
    config = {
        "artifact_root": str(root),
        "raw_path": "fixture.gz",
        "mode": "plain",
        "lambda": 0,
        "seed": 7,
        "epochs": 20,
        "patience": 4,
        "device": "cuda",
    }
    # Restore the environment even though native Config mutates it directly.
    previous_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        yield config, tmp_path / "run"
    finally:
        if previous_mask is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous_mask
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("mask", ["0", "1", "GPU-8f33e814-0730-44d2-8b78-34f34ed4ca34"])
def test_slurm_mask_survives_real_recbole_config(prepared, monkeypatch, mask):
    config, output = prepared
    original = deepcopy(config)
    monkeypatch.setenv("SLURM_JOB_ID", "20200")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    native, model = experiment.load_native(config, output)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == mask
    assert native.config["gpu_id"] == mask
    assert str(native.config["device"]) == "cpu"
    assert model.item_embedding.weight.device.type == "cpu"
    assert (
        config == original
    )  # Physical binding does not alter scientific run identity.
    binding = experiment.read(output / "device-binding.json")
    assert binding["requested_device"] == "cuda"
    assert binding["settings_device"] == "cuda:" + mask
    assert binding["cuda_visible_devices_before"] == mask
    assert binding["cuda_visible_devices_after"] == mask
    assert binding["native_gpu_id"] == mask
    assert binding["logical_device"] == "cpu"


def test_cpu_request_keeps_cpu_settings_under_slurm(prepared, monkeypatch):
    config, output = prepared
    config["device"] = "cpu"
    monkeypatch.setenv("SLURM_JOB_ID", "20200")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    native, _ = experiment.load_native(config, output)
    assert str(native.config["device"]) == "cpu"
    assert native.config["gpu_id"] == ""
    binding = experiment.read(output / "device-binding.json")
    assert binding["settings_device"] == binding["requested_device"] == "cpu"


def test_changed_slurm_visibility_is_recorded_and_rejected(prepared, monkeypatch):
    config, output = prepared
    monkeypatch.setenv("SLURM_JOB_ID", "20200")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    actual_loader = sequential.load_recbole_sequential

    def corrupt_mask(*args):
        native = actual_loader(*args)
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        return native

    monkeypatch.setattr(sequential, "load_recbole_sequential", corrupt_mask)
    with pytest.raises(RuntimeError, match="changed the Slurm"):
        experiment.load_native(config, output)
    binding = experiment.read(output / "device-binding.json")
    assert binding["cuda_visible_devices_before"] == "1"
    assert binding["cuda_visible_devices_after"] == "0"


@pytest.mark.parametrize("mask", [None, "", "0,1", "NoDevFiles"])
def test_missing_or_ambiguous_slurm_gpu_mask_rejected_before_native_config(
    prepared, monkeypatch, mask
):
    config, output = prepared
    monkeypatch.setenv("SLURM_JOB_ID", "20200")
    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr(
        sequential,
        "load_recbole_sequential",
        lambda *_: pytest.fail("must reject before native Config"),
    )
    with pytest.raises(ValueError, match="exactly one GPU"):
        experiment.load_native(config, output)
