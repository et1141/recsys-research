"""Bounded CUDA checks and one-epoch validation-only fits for all screen cells."""

import hashlib
import inspect
import json
import logging
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from torch.version import cuda as torch_cuda_version

from recsysup.training import recbole_run
from recsysup.training.config import ModelConfig, RunConfig


def norm(grads):
    return (
        sum(float(g.detach().double().square().sum()) for g in grads if g is not None)
        ** 0.5
    )


def main(experiment_dir):
    root = Path.cwd().resolve()
    exp = Path(experiment_dir).resolve()
    output = exp / "artifacts" / f"pilot-{os.environ.get('SLURM_JOB_ID', 'local')}"
    output.mkdir(parents=True, exist_ok=False)
    source = Path(inspect.getfile(recbole_run)).resolve()
    assert source.is_relative_to(root / "src"), source
    assert torch.cuda.is_available(), "CUDA pilot requires a GPU allocation"
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    report = {
        "passed": False,
        "started_at": datetime.now(UTC).isoformat(),
        "source": str(source),
        "torch": torch.__version__,
        "cuda": torch_cuda_version,
        "gpu": torch.cuda.get_device_name(0),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--porcelain"], text=True
        ),
        "runs_sha256": hashlib.sha256((exp / "runs.tsv").read_bytes()).hexdigest(),
        "plan": json.loads((exp / "plan.json").read_text()),
        "cells": [],
    }
    original_fit = recbole_run._fit

    def checked_fit(native, model, train, valid, test, run_dir):
        assert native["evaluate_test"] is False
        assert native["epochs"] == 1
        assert next(model.parameters()).is_cuda
        batch = next(iter(train)).to(native["device"])
        params = tuple(model.parameters())
        before = [p.detach().clone() for p in params]
        total, parts = model.calculate_loss_with_components(batch)
        assert torch.isfinite(total)
        assert all(torch.isfinite(value) for value in parts.values())
        bpr_grad = torch.autograd.grad(
            parts["train/bpr"], params, retain_graph=True, allow_unused=True
        )
        assert all(torch.isfinite(g).all() for g in bpr_grad if g is not None)
        cell = {
            "variant": run_dir.name,
            "components": {k: float(v.detach()) for k, v in parts.items()},
            "bpr_gradient_norm": norm(bpr_grad),
        }
        if "train/profile_raw" in parts:
            profile_grad = torch.autograd.grad(
                parts["train/profile_raw"], params, retain_graph=True, allow_unused=True
            )
            assert all(torch.isfinite(g).all() for g in profile_grad if g is not None)
            cell["profile_gradient_norm"] = norm(profile_grad)
            assert cell["profile_gradient_norm"] > 0
            cell["weighted_profile_to_bpr_gradient_ratio"] = (
                float(native["similarity_weight"])
                * cell["profile_gradient_norm"]
                / cell["bpr_gradient_norm"]
            )
            item_gradient = torch.autograd.grad(
                parts["train/profile_raw"],
                model.item_embedding.weight,
                retain_graph=True,
                allow_unused=True,
            )[0]
            cell["profile_item_gradient_norm"] = norm([item_gradient])
            if native["profile_embedding_level"] == "initial":
                assert cell["profile_item_gradient_norm"] == 0
            else:
                assert cell["profile_item_gradient_norm"] > 0
        del total, parts
        metrics = original_fit(native, model, train, valid, test, run_dir)
        assert metrics and all(key.startswith("valid/") for key in metrics)
        assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
        assert all(torch.isfinite(p).all() for p in params)
        assert any(
            not torch.equal(old, new) for old, new in zip(before, params, strict=True)
        )
        checkpoint = torch.load(
            run_dir / "best.pt", map_location=native["device"], weights_only=False
        )
        model.load_state_dict(checkpoint["state_dict"])
        for name, value in model.state_dict().items():
            torch.testing.assert_close(
                value, checkpoint["state_dict"][name], rtol=0, atol=0
            )
        with torch.no_grad():
            expected = tuple(x.clone() for x in model.forward())
            model.user_embedding.weight.add_(0.1)
            model.load_state_dict(checkpoint["state_dict"])
            for name, value in model.state_dict().items():
                torch.testing.assert_close(
                    value, checkpoint["state_dict"][name], rtol=0, atol=0
                )
            forward_max_abs = 0.0
            for actual, saved in zip(model.forward(), expected, strict=True):
                # CUDA sparse reductions need not reproduce their summation order.
                # Parameters above must restore exactly; compare FP32 forwards
                # with an explicit tolerance, rather than a bitwise rank claim.
                torch.testing.assert_close(actual, saved, rtol=1e-5, atol=1e-7)
                forward_max_abs = max(
                    forward_max_abs, float((actual - saved).abs().max())
                )
        cell.update(
            metrics=metrics,
            parameter_updates=True,
            checkpoint_restore=True,
            checkpoint_state_exact=True,
            forward_rtol=1e-5,
            forward_atol=1e-7,
            forward_max_abs=forward_max_abs,
        )
        report["cells"].append(cell)
        print(json.dumps(cell), flush=True)
        return metrics

    recbole_run._fit = checked_fit
    try:
        for line in (exp / "runs.tsv").read_text().splitlines():
            model, variant, path = line.split("\t")
            params = yaml.safe_load(Path(path).read_text())
            dataset = params.pop("dataset")
            data_path = params.pop("data_path")
            params.pop("model")
            seed = params.pop("seed")
            params.update(
                epochs=1, stopping_step=1, evaluate_test=False, log_wandb=False
            )
            config = RunConfig(
                "012-lightgcn-profile-loss",
                f"pilot-{variant}",
                seed,
                dataset,
                "v1",
                f"{data_path}/{dataset}",
                "amazon-instruments-recbole-v1",
                "1",
                ModelConfig(model, params),
            )
            run_dir = output / variant
            run_dir.mkdir()
            recbole_run.train_recbole(config, root, run_dir)
        assert len(report["cells"]) == 11
        report["passed"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["ended_at"] = datetime.now(UTC).isoformat()
        (output / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PILOT_OK {output / 'pilot.json'}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
