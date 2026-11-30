import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/wandb_workspace.py"
COHORT = {
    "--dataset-id": "instruments",
    "--dataset-version": "v1",
    "--data-identity": "a" * 64,
    "--protocol-id": "ranking",
    "--protocol-version": "v2",
}


def workspace_cli(view, *options):
    return subprocess.run(
        [
            sys.executable,
            "-S",
            str(SCRIPT),
            "--entity",
            "local-test",
            "--view",
            view,
            "--metric",
            "test/recall@20",
            *options,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def cohort_options(exclude=None):
    return [
        arg for key, value in COHORT.items() if key != exclude for arg in (key, value)
    ]


def test_diagnostics_dry_run_works_without_site_packages():
    result = workspace_cli("diagnostics", "--history-metric", "train/loss")
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["project"] == "recsysup"
    assert plan["filters"] == {}
    assert plan["groupby"] == []
    assert plan["summary_metrics"] == ["test/recall@20"]
    assert plan["history_metrics"] == ["train/loss"]
    assert "summary:test/recall@20" in plan["pinned_columns"]


@pytest.mark.parametrize("view", ["development", "official"])
@pytest.mark.parametrize("flag", COHORT)
def test_comparison_requires_each_cohort_field(view, flag):
    result = workspace_cli(view, *cohort_options(exclude=flag), "--publish")
    assert result.returncode == 2
    assert flag in result.stderr


@pytest.mark.parametrize("view", ["development", "official"])
def test_comparison_filters_pin_the_cohort_and_view(view):
    result = workspace_cli(view, *cohort_options())
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    filters = plan["filters"]
    assert filters["state"] == "finished"
    assert filters["config"] == {
        "tracking_schema_version": 1,
        "run_class": view,
        "dataset_id": "instruments",
        "dataset_version": "v1",
        "data_identity_sha256": "a" * 64,
        "protocol_id": "ranking",
        "protocol_version": "v2",
    }
    assert plan["groupby"] == []
    if view == "official":
        assert filters["summary"] == {"review_status": "accepted"}
        assert filters["exclude_tags"] == ["invalid", "superseded", "smoke"]
    else:
        assert "summary" not in filters
        assert filters["exclude_tags"] == ["invalid", "superseded"]
    assert plan["history_metrics"] == []


def test_sdk_workspace_windows_url_normalizes_for_readback():
    normalize = runpy.run_path(str(SCRIPT))["normalize_workspace_url"]
    assert normalize(r"https://wandb.ai/local-test\recsysup?nw=view-id") == (
        "https://wandb.ai/local-test/recsysup?nw=view-id"
    )


@pytest.mark.parametrize(
    ("sdk_url", "expected"),
    [
        (
            "https://forge.coreweave.com/local-test/recsysup?nw=view-id",
            "https://wandb.ai/local-test/recsysup/workspace?nw=view-id",
        ),
        (
            "https://wandb.ai/local-test/recsysup/workspace?nw=view-id",
            "https://wandb.ai/local-test/recsysup/workspace?nw=view-id",
        ),
        (
            r"https://forge.coreweave.com/local-test\recsysup?nw=view-id",
            "https://wandb.ai/local-test/recsysup/workspace?nw=view-id",
        ),
        (
            "https://tracking.example.com/local-test/recsysup?nw=view-id",
            "https://tracking.example.com/local-test/recsysup?nw=view-id",
        ),
    ],
)
def test_browser_workspace_url_preserves_view_query(sdk_url, expected):
    browser_url = runpy.run_path(str(SCRIPT))["browser_workspace_url"]
    assert browser_url(sdk_url) == expected
