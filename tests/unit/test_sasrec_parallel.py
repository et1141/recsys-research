"""Independent fake-scheduler checks; this suite submits no Slurm jobs."""

import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "sasrec_parallel",
    Path(__file__).resolve().parents[2] / "scripts/sasrec_parallel.py",
)
parallel = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(parallel)


def finished_fit(root, config, *, pilot=False, score=0.3):
    output = root / "runs" / config["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    parallel.save(output / "config.json", config)
    (output / "best.pt").write_bytes(config["run_id"].encode())
    epochs = 2 if pilot else 12
    (output / "epochs.jsonl").write_text(
        "".join(
            json.dumps({"epoch": i + 1, "train/loss": 0.5, "valid/ndcg@10": score})
            + "\n"
            for i in range(epochs)
        )
    )
    record = {
        **config,
        "status": "finished",
        "exit_code": 0,
        "checkpoint_restore_exact": True,
        "checkpoint_sha256": parallel.digest(output / "best.pt"),
        "parameter_max_changes": {
            "item_embedding.weight": 0.1,
            "trm_encoder.query.weight": 0.1,
            "user_embedding.weight": 0.1,
        },
        "result": {"epochs_completed": epochs, "metrics": {"valid/ndcg@10": score}},
    }
    parallel.save(output / "run.json", record)
    return record


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    (root / "source").mkdir(parents=True)
    (root / "source/native.py").write_text("# immutable native worker\n")
    parallel.save(
        root / "source-manifest.json",
        {"files": {"native.py": parallel.digest(root / "source/native.py")}},
    )
    monkeypatch.setattr(
        parallel, "NATIVE_SHA256", parallel.digest(root / "source-manifest.json")
    )
    monkeypatch.setattr(parallel, "PILOT_NATIVE_SHA256", "a" * 64)
    (root / "preparation").mkdir()
    (root / "preparation/real-graph.npz").write_bytes(b"real graph")
    (root / "preparation/shuffled-graph.npz").write_bytes(b"shuffled graph")
    parallel.save(
        root / "preparation/audit.json",
        {
            "split_manifest_sha256": "split",
            "files": {
                "real-graph.npz": parallel.digest(root / "preparation/real-graph.npz"),
                "shuffled-graph.npz": parallel.digest(
                    root / "preparation/shuffled-graph.npz"
                ),
            },
        },
    )
    parallel.save(
        root / "independent-launch-review.json",
        {
            "source_manifest_sha256": parallel.PILOT_NATIVE_SHA256,
            "verdict": "accepted_for_development_pilot_and_full_subject_to_pilot_health_and_runtime",
            "blocking_findings": [],
        },
    )
    review = root / "parallel-launch-review.json"
    parallel.save(
        review,
        {
            "accepted": True,
            "approved_protocol": parallel.PROTOCOL,
            "native_source_manifest_sha256": parallel.NATIVE_SHA256,
            "pilot_native_source_manifest_sha256": parallel.PILOT_NATIVE_SHA256,
            "controller_sha256": parallel.digest(parallel.__file__),
            "independent_review_sha256": parallel.digest(
                root / "independent-launch-review.json"
            ),
            "max_concurrent_gpus": 4,
            "epochs": 60,
            "deadline_utc": parallel.ABSOLUTE_STOP,
        },
    )
    configs = []
    for index, mode in enumerate(parallel.MODES):
        config = {
            "run_id": f"pilot-{index}",
            "mode": mode,
            "epochs": 2,
            "source_manifest_sha256": parallel.PILOT_NATIVE_SHA256,
        }
        configs.append(config)
        finished_fit(root, config, pilot=True)
    parallel.save(
        root / "pilot-operation.json",
        {
            "status": "pilot-finished",
            "exit_code": 0,
            "source_manifest_sha256": parallel.PILOT_NATIVE_SHA256,
            "runs": configs,
        },
    )
    clock = [1000.0]
    monkeypatch.setattr(parallel.time, "time", lambda: clock[0])
    monkeypatch.setattr(
        parallel.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    args = SimpleNamespace(
        artifact_root=root,
        review=review,
        raw_path=root / "raw.gz",
        python=Path(sys.executable),
        deadline_utc=parallel.ABSOLUTE_STOP,
        concurrency=4,
    )
    return root, args, clock


class FakeScheduler:
    def __init__(self, monkeypatch, root, *, fail_stage=None):
        self.root = root
        self.submissions = []
        self.cancelled = []
        self.accounted = []
        self.fail_stage = fail_stage
        monkeypatch.setattr(parallel, "command", self.command)
        monkeypatch.setattr(parallel.subprocess, "run", self.cancel)

    def cancel(self, argv, **kwargs):
        assert argv[0] == "scancel"
        self.cancelled.append(argv[1])
        return SimpleNamespace(returncode=0, stderr="")

    def command(self, argv, deadline):
        parallel.remaining(deadline)
        if argv[0] == "sbatch":
            tokens = shlex.split(argv[argv.index("--wrap") + 1])
            path = Path(tokens[tokens.index("--task-manifest") + 1])
            assert tokens[tokens.index("--manifest-sha256") + 1] == parallel.digest(
                path
            )
            manifest = parallel.read(path)
            job = str(8000 + len(self.submissions))
            self.submissions.append((job, argv, manifest))
            if manifest["phase"] == "eval":
                assert self.accounted == (
                    ["8000"]
                    if manifest["protocol"]
                    in (parallel.QUICK_PROTOCOL, parallel.OVERNIGHT_PROTOCOL)
                    else ["8000", "8001"]
                )
                freeze = parallel.read(self.root / "parallel-frozen-selection.json")
                assert len(freeze["runs"]) == (
                    15
                    if manifest["protocol"] == parallel.OVERNIGHT_PROTOCOL
                    else (3 if manifest["protocol"] == parallel.QUICK_PROTOCOL else 24)
                )
                assert manifest["freeze_sha256"] == parallel.digest(
                    self.root / "parallel-frozen-selection.json"
                )
                for frozen in freeze["runs"]:
                    assert frozen["checkpoint_sha256"] == parallel.digest(
                        self.root / "runs" / frozen["run_id"] / "best.pt"
                    )
            for row in manifest["rows"]:
                config = parallel.read(row["config_path"])
                if manifest["phase"] == "fit":
                    # All positive weights tie zero, exercising the declared diagnostic policy.
                    finished_fit(self.root, config)
                else:
                    parallel.save(
                        Path(row["config_path"]).parent / "test-metrics.json",
                        {"test/ndcg@10": 0.25},
                    )
                    if manifest["protocol"] == parallel.OVERNIGHT_PROTOCOL:
                        directory = Path(row["config_path"]).parent
                        (directory / "test-topk.jsonl").write_text(
                            json.dumps(
                                {
                                    "user_id": "u",
                                    "top_items": [
                                        "a",
                                        "b",
                                        *[f"i{i}" for i in range(18)],
                                    ],
                                    "relevant_items": ["b"],
                                    "metrics": {"ndcg@10": -999},
                                }
                            )
                            + "\n"
                        )
                        parallel.save(
                            directory / "test-metrics.json",
                            {
                                f"test/{name}@{k}": value
                                for k in (5, 10, 20)
                                for name, value in (
                                    ("ndcg", 1 / __import__("math").log2(3)),
                                    ("recall", 1),
                                    ("hitrate", 1),
                                    ("mrr", 0.5),
                                )
                            },
                        )
                parallel.save(
                    parallel.task_record_path(manifest, row),
                    {
                        "status": "finished",
                        "exit_code": 0,
                        "manifest_sha256": parallel.digest(path),
                        "config_sha256": row["config_sha256"],
                    },
                )
            return job + ";fake-cluster"
        assert argv[0] == "sacct"
        assert "--format=JobID%100,State,ExitCode" in argv
        assert "--array" in argv
        job = argv[argv.index("--jobs") + 1]
        _, _, manifest = next(row for row in self.submissions if row[0] == job)
        if self.fail_stage == len(self.submissions):
            return f"{job}_0|OUT_OF_MEMORY|0:125|"
        self.accounted.append(job)
        return "\n".join(
            f"{job}_{i}|COMPLETED|0:0|" for i in range(len(manifest["rows"]))
        )


def test_all_thirty_fits_finish_before_frozen_twenty_four_tests(prepared, monkeypatch):
    root, args, _ = prepared
    scheduler = FakeScheduler(monkeypatch, root)
    parallel.controller(args)
    state = parallel.read(root / "parallel-operation.json")
    assert state["status"] == "finished"
    assert (
        state["owned_arrays"] == state["completed_arrays"] == ["8000", "8001", "8002"]
    )
    assert scheduler.cancelled == []
    assert [len(row[2]["rows"]) for row in scheduler.submissions] == [11, 19, 24]
    assert [row[2]["phase"] for row in scheduler.submissions] == ["fit", "fit", "eval"]
    for _, argv, _ in scheduler.submissions:
        assert "--partition=student-nvidia" in argv
        assert "--exclude=opus0,opus1" in argv
        assert (
            "--gres=gpu:1" in argv
            and "--cpus-per-task=4" in argv
            and "--mem=20G" in argv
        )
        assert "--no-requeue" in argv
        assert any(
            token.startswith("--array=0-") and token.endswith("%4") for token in argv
        )
    selection = parallel.read(root / "parallel-selection.json")
    for choice in selection["choices"].values():
        assert choice["positive_lambda"] == 0.001
        assert choice["selected_lambda"] == 0
        assert choice["selected_run_id"] == choice["zero_control_run_id"]
        assert choice["positive_role"] == "positive-regularization-diagnostic"
    frozen = parallel.read(root / "parallel-frozen-selection.json")["runs"]
    assert len({row["run_id"] for row in frozen}) == 24
    assert len(parallel.read(root / "parallel-results.json")) == 24
    runs = [
        parallel.read(row["config_path"])
        for _, _, m in scheduler.submissions[:2]
        for row in m["rows"]
    ]
    assert len({r["run_id"] for r in runs}) == 30
    assert all(
        r["epochs"] == 60 and r["patience"] == 8 and r["max_seconds"] == 3600
        for r in runs
    )
    assert {r["seed"] for r in runs if r["graph"] == "shuffled"} == {0, 1, 2}
    with pytest.raises(FileExistsError):
        parallel.controller(args)
    assert len(scheduler.submissions) == 3


def test_failed_stage_cancels_only_its_owned_unfinished_array(prepared, monkeypatch):
    root, args, _ = prepared
    scheduler = FakeScheduler(monkeypatch, root, fail_stage=2)
    with pytest.raises(RuntimeError, match="OUT_OF_MEMORY"):
        parallel.controller(args)
    assert scheduler.cancelled == ["8001"]
    assert len(scheduler.submissions) == 2
    assert not (root / "parallel-frozen-selection.json").exists()
    assert parallel.read(root / "parallel-operation.json")["status"] == "failed"


@pytest.mark.parametrize(
    "case", ["missing", "failed", "nan", "test", "restore", "source"]
)
def test_bad_pilot_blocks_all_submissions(prepared, monkeypatch, case):
    root, args, _ = prepared
    scheduler = FakeScheduler(monkeypatch, root)
    operation = parallel.read(root / "pilot-operation.json")
    if case == "missing":
        operation["runs"].pop()
    elif case == "source":
        operation["source_manifest_sha256"] = "changed"
    else:
        output = root / "runs" / operation["runs"][0]["run_id"]
        record = parallel.read(output / "run.json")
        if case == "failed":
            record["status"] = "failed"
        elif case == "restore":
            record["checkpoint_restore_exact"] = False
        elif case == "nan":
            record["result"]["metrics"]["valid/ndcg@10"] = float("nan")
        elif case == "test":
            (output / "test-topk.jsonl").write_text("leaked\n")
        (output / "run.json").write_text(json.dumps(record))
    parallel.save(root / "pilot-operation.json", operation)
    with pytest.raises(ValueError):
        parallel.controller(args)
    assert scheduler.submissions == []


@pytest.mark.parametrize(
    "case", ["code", "acceptance", "budget", "native-review", "native-source"]
)
def test_unbound_review_or_source_blocks_submission(prepared, monkeypatch, case):
    root, args, _ = prepared
    scheduler = FakeScheduler(monkeypatch, root)
    review = parallel.read(args.review)
    if case == "code":
        review["controller_sha256"] = "changed"
    elif case == "acceptance":
        review["accepted"] = False
    elif case == "budget":
        review["max_concurrent_gpus"] = 8
    elif case == "native-review":
        review["independent_review_sha256"] = "changed"
    else:
        (root / "source/native.py").write_text("changed source\n")
    parallel.save(args.review, review)
    with pytest.raises(ValueError):
        parallel.controller(args)
    assert scheduler.submissions == []


def test_absent_accounting_is_pending_and_deadline_cancels_owned_array(
    prepared, monkeypatch
):
    root, args, clock = prepared
    scheduler = FakeScheduler(monkeypatch, root)
    original_command = scheduler.command

    def pending(argv, deadline):
        if argv[0] == "sacct":
            clock[0] = deadline
            return ""  # Never treat a missing row as successful completion.
        return original_command(argv, deadline)

    monkeypatch.setattr(parallel, "command", pending)
    with pytest.raises(TimeoutError):
        parallel.controller(args)
    assert scheduler.cancelled == ["8000"]
    assert len(scheduler.submissions) == 1
    assert not (root / "parallel-frozen-selection.json").exists()


@pytest.mark.parametrize(
    "text,complete",
    [
        ("", False),
        ("9_0|RUNNING|0:0|", False),
        ("9_0|COMPLETED|0:0|", False),
        ("9_0|COMPLETED|0:0|\n9_1|COMPLETED|0:0|", True),
    ],
)
def test_accounting_requires_every_array_task(text, complete):
    assert parallel.accounting(text, "9", 2) is complete


def task_fixture(root, args, *, phase="fit"):
    config = parallel.create_config(root, args, "query", 0.01, 0)
    reviews = parallel.verify_reviews(root, args.review, args.deadline_utc)
    path = parallel.make_manifest(root, args, phase, [config], 2000, reviews)
    return (
        config,
        path,
        SimpleNamespace(
            task_manifest=path, manifest_sha256=parallel.digest(path), index=0
        ),
    )


def test_task_invokes_exact_native_worker_with_environment_and_bounded_timeout(
    prepared, monkeypatch
):
    root, args, _ = prepared
    config, manifest, task_args = task_fixture(root, args)
    observed = []
    monkeypatch.setattr(parallel, "environment", lambda *_: {"gpu": "fixture GPU"})

    def native(argv, env, cwd, timeout, log):
        observed.append((argv, env, cwd, timeout))
        return 0

    monkeypatch.setattr(parallel, "run_child", native)
    parallel.task(task_args)
    argv, env, cwd, timeout = observed[0]
    assert argv == [
        str(args.python.absolute()),
        "-u",
        "-m",
        "recsysup.training.sasrec_experiment",
        "--worker-config",
        str(root / "runs" / config["run_id"] / "config.json"),
    ]
    assert env["PYTHONPATH"] == f"{root / 'source/src'}:{root / 'encoder-deps'}"
    assert env["WANDB_MODE"] == "disabled" and env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["OMP_NUM_THREADS"] == "4"
    assert cwd == root / "source" and timeout == 990
    record = parallel.read(root / "runs" / config["run_id"] / "task-fit.json")
    assert record["status"] == "finished" and record["exit_code"] == 0
    assert record["manifest_sha256"] == parallel.digest(manifest)
    with pytest.raises(FileExistsError, match="retries"):
        parallel.task(task_args)
    assert len(observed) == 1


@pytest.mark.parametrize(
    "case", ["configuration", "deadline", "native-error", "timeout", "pilot"]
)
def test_task_failures_record_exit_without_unreviewed_native_launch(
    prepared, monkeypatch, case
):
    root, args, clock = prepared
    config, _manifest_path, task_args = task_fixture(root, args)
    output = root / "runs" / config["run_id"]
    launches = []
    monkeypatch.setattr(parallel, "environment", lambda *_: {})

    def native(*_):
        launches.append(True)
        if case == "timeout":
            raise subprocess.TimeoutExpired("native", 1)
        return 7

    monkeypatch.setattr(parallel, "run_child", native)
    if case == "configuration":
        value = parallel.read(output / "config.json")
        value["lambda"] = 0.5
        parallel.save(output / "config.json", value)
    elif case == "deadline":
        clock[0] = 2000
    elif case == "pilot":
        operation = parallel.read(root / "pilot-operation.json")
        operation["status"] = "failed"
        parallel.save(root / "pilot-operation.json", operation)
    with pytest.raises(
        (ValueError, RuntimeError, TimeoutError, subprocess.TimeoutExpired)
    ):
        parallel.task(task_args)
    record = parallel.read(output / "task-fit.json")
    assert record["status"] == "failed" and record["exit_code"] != 0
    assert len(launches) == (1 if case in ("native-error", "timeout") else 0)
    assert not (output / "test-metrics.json").exists()


def test_eval_task_cannot_run_without_complete_hash_bound_freeze(prepared, monkeypatch):
    root, args, _ = prepared
    config, _, _ = task_fixture(root, args)
    config["frozen_checkpoint_sha256"] = "fake"
    parallel.save(root / "parallel-selection.json", {"choices": {}})
    freeze = root / "parallel-frozen-selection.json"
    parallel.save(
        freeze,
        {
            "selection_sha256": parallel.digest(root / "parallel-selection.json"),
            "runs": [],
        },
    )
    path = parallel.make_manifest(
        root,
        args,
        "eval",
        [config],
        2000,
        parallel.verify_reviews(root, args.review, args.deadline_utc),
        freeze,
    )
    monkeypatch.setattr(
        parallel, "run_child", lambda *_: pytest.fail("must not evaluate")
    )
    with pytest.raises(ValueError, match="incomplete checkpoint freeze"):
        parallel.task(
            SimpleNamespace(
                task_manifest=path, manifest_sha256=parallel.digest(path), index=0
            )
        )
    assert not (root / "runs" / config["run_id"] / "test-metrics.json").exists()


def test_venv_python_symlink_path_is_preserved_in_task_and_submission(
    prepared, monkeypatch
):
    root, args, _ = prepared
    venv_python = root / "fake venv/bin/python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(sys.executable)
    args.python = venv_python
    _, path, _ = task_fixture(root, args)
    assert parallel.read(path)["python"] == str(venv_python.absolute())
    observed = []

    def submit(argv, deadline):
        observed.append(argv)
        return "123;cluster"

    monkeypatch.setattr(parallel, "command", submit)
    assert parallel.submit_array(path, 2000)[0] == "123"
    wrapped = shlex.split(observed[0][observed[0].index("--wrap") + 1])
    assert wrapped[0] == str(venv_python.absolute())
    assert wrapped[0] != str(venv_python.resolve())


def test_run_child_timeout_terminates_whole_process_group_then_forces_kill(
    monkeypatch, tmp_path
):
    import signal

    waits, kills, launches = [], [], []

    class Child:
        pid = 123456

        def wait(self, timeout=None):
            waits.append(timeout)
            if len(waits) <= 2:
                raise subprocess.TimeoutExpired("native", timeout)
            return -9

    def launch(*args, **kwargs):
        launches.append(kwargs)
        return Child()

    monkeypatch.setattr(parallel.subprocess, "Popen", launch)
    monkeypatch.setattr(
        parallel.os, "killpg", lambda pid, sig: kills.append((pid, sig))
    )
    with (
        (tmp_path / "process.log").open("w") as log,
        pytest.raises(subprocess.TimeoutExpired),
    ):
        parallel.run_child(["python", "native"], {}, tmp_path, 10, log)
    assert launches[0]["start_new_session"] is True
    assert kills == [(123456, signal.SIGTERM), (123456, signal.SIGKILL)]
    assert waits == [10, 5, None]


@pytest.mark.parametrize("case", ["audit", "graph"])
def test_task_rejects_changed_preparation_before_training(prepared, monkeypatch, case):
    root, args, _ = prepared
    config, _, task_args = task_fixture(root, args)
    if case == "audit":
        path = root / "preparation/audit.json"
        path.write_text(path.read_text() + " ")
    else:
        (root / "preparation/real-graph.npz").write_bytes(b"changed graph")
    monkeypatch.setattr(parallel, "run_child", lambda *_: pytest.fail("must not train"))
    with pytest.raises(ValueError, match="preparation audit|prepared graph"):
        parallel.task(task_args)
    assert (
        parallel.read(root / "runs" / config["run_id"] / "task-fit.json")["status"]
        == "failed"
    )


def quick_args(args):
    args.quick = True
    review = parallel.read(args.review)
    review.update(approved_protocol=parallel.QUICK_PROTOCOL, epochs=20, fits=3)
    parallel.save(args.review, review)
    return args


def test_quick_predeclares_three_arms_without_search_or_seed_repeats(
    prepared, monkeypatch
):
    root, args, _ = prepared
    quick_args(args)
    scheduler = FakeScheduler(monkeypatch, root)
    parallel.controller(args)
    assert [len(row[2]["rows"]) for row in scheduler.submissions] == [3, 3]
    assert [row[2]["phase"] for row in scheduler.submissions] == ["fit", "eval"]
    assert scheduler.accounted == ["8000", "8001"]
    configs = [
        parallel.read(row["config_path"]) for row in scheduler.submissions[0][2]["rows"]
    ]
    assert [(c["mode"], c["lambda"], c["seed"], c["graph"]) for c in configs] == [
        ("plain", 0, 0, "real"),
        ("query", 0.01, 0, "real"),
        ("target", 0.01, 0, "real"),
    ]
    assert all(
        c["epochs"] == 20 and c["patience"] == 4 and c["max_seconds"] == 1800
        for c in configs
    )
    assert (
        parallel.read(root / "parallel-selection.json")["selection_rule"]
        == "predeclared-no-search"
    )
    assert len(parallel.read(root / "parallel-frozen-selection.json")["runs"]) == 3
    assert len(parallel.read(root / "parallel-results.json")) == 3
    assert (
        parallel.read(root / "parallel-operation.json")["protocol"]
        == parallel.QUICK_PROTOCOL
    )


def test_quick_task_actually_reaches_unchanged_native_worker(prepared, monkeypatch):
    root, args, _ = prepared
    quick_args(args)
    config = parallel.create_config(root, args, "query", 0.01, 0)
    reviews = parallel.verify_reviews(root, args.review, args.deadline_utc, quick=True)
    path = parallel.make_manifest(root, args, "fit", [config], 2000, reviews)
    calls = []
    monkeypatch.setattr(parallel, "environment", lambda *_: {})
    monkeypatch.setattr(
        parallel, "run_child", lambda *arguments: calls.append(arguments) or 0
    )
    parallel.task(
        SimpleNamespace(
            task_manifest=path, manifest_sha256=parallel.digest(path), index=0
        )
    )
    assert len(calls) == 1
    assert "--worker-config" in calls[0][0]
    assert calls[0][3] == 990
    assert (
        parallel.read(root / "runs" / config["run_id"] / "task-fit.json")["status"]
        == "finished"
    )


def test_accounting_uses_captured_cluster_array_indices_not_raw_task_ids():
    # Captured probe 20123: JobIDRaw was 20124 for index0 and 20123 for index1.
    captured_jobid_rows = (
        "20123_0|COMPLETED|0:0\n20123_0.batch|COMPLETED|0:0\n"
        "20123_1|COMPLETED|0:0\n20123_1.batch|COMPLETED|0:0\n"
    )
    assert parallel.accounting(captured_jobid_rows, "20123", 2)
    assert not parallel.accounting(
        "20124|COMPLETED|0:0\n20123|COMPLETED|0:0\n", "20123", 2
    )


def test_gpu_repair_binds_new_worker_and_old_pilot_separately(prepared):
    root, args, _ = prepared
    assert parallel.NATIVE_SHA256 != parallel.PILOT_NATIVE_SHA256
    parallel.verify_reviews(root, args.review, args.deadline_utc)
    parallel.verify_pilot(root)
    review = parallel.read(args.review)
    review["pilot_native_source_manifest_sha256"] = parallel.NATIVE_SHA256
    parallel.save(args.review, review)
    with pytest.raises(ValueError, match="parallel review does not bind"):
        parallel.verify_reviews(root, args.review, args.deadline_utc)


def overnight_args(args):
    args.overnight = True
    args.deadline_utc = "2026-12-03T03:00:00+00:00"
    review = parallel.read(args.review)
    review.update(
        approved_protocol=parallel.OVERNIGHT_PROTOCOL,
        epochs=150,
        fits=15,
        patience=8,
        max_seconds_per_fit=10800,
        controller_max_seconds=43200,
        no_tuning=True,
        arms=[list(arm) for arm in parallel.overnight_arms()],
        deadline_utc=args.deadline_utc,
        audit_sha256=parallel.digest(
            Path(parallel.__file__).with_name("sasrec_audit.py")
        ),
    )
    parallel.save(args.review, review)
    return args


def test_overnight_fixed_fifteen_freeze_and_independent_audit(prepared, monkeypatch):
    root, args, clock = prepared
    overnight_args(args)
    audit = parallel.audit_module()
    monkeypatch.setattr(
        audit,
        "load_cohort",
        lambda *_: (
            {"u": "b"},
            {"u": set()},
            {"a", "b", *[f"i{i}" for i in range(18)]},
        ),
    )
    monkeypatch.setattr(parallel, "audit_module", lambda: audit)
    scheduler = FakeScheduler(monkeypatch, root)
    parallel.controller(args)
    assert [len(row[2]["rows"]) for row in scheduler.submissions] == [15, 15]
    configs = [
        parallel.read(row["config_path"]) for row in scheduler.submissions[0][2]["rows"]
    ]
    assert [
        (c["mode"], c["lambda"], c["seed"], c["graph"]) for c in configs
    ] == parallel.overnight_arms()
    assert all(
        c["epochs"] == 150 and c["patience"] == 8 and c["max_seconds"] == 10800
        for c in configs
    )
    assert all(
        m[2]["stop_timestamp"] == clock[0] + 43200 for m in scheduler.submissions
    )
    assert "--time=03:05:00" in scheduler.submissions[0][1]
    text = (root / "audit.md").read_text()
    assert "sample standard deviations" in text
    assert "Independent scientific review is pending" in text
    assert "0.63092975" in text and "0.50000000" in text
    assert parallel.read(root / "parallel-operation.json")["status"] == "finished"


@pytest.mark.parametrize(
    "field,value",
    [
        ("fits", 14),
        ("max_seconds_per_fit", 10801),
        ("controller_max_seconds", 43201),
        ("no_tuning", False),
        ("audit_sha256", "changed"),
        ("arms", []),
    ],
)
def test_overnight_review_binds_all_budgets_and_audit(
    prepared, monkeypatch, field, value
):
    root, args, _ = prepared
    overnight_args(args)
    review = parallel.read(args.review)
    review[field] = value
    parallel.save(args.review, review)
    scheduler = FakeScheduler(monkeypatch, root)
    with pytest.raises(ValueError, match="parallel review"):
        parallel.controller(args)
    assert scheduler.submissions == []


def test_overnight_incomplete_writes_status_without_results(prepared, monkeypatch):
    root, args, _ = prepared
    overnight_args(args)
    scheduler = FakeScheduler(monkeypatch, root, fail_stage=1)
    with pytest.raises(RuntimeError):
        parallel.controller(args)
    text = (root / "audit.md").read_text()
    assert (
        "Incomplete: no new results" in text
        and "Missing fit: plain/real/seed 0" in text
    )
    assert "Means and sample" not in text
    assert scheduler.cancelled == ["8000"]


def test_overnight_task_reaches_native_with_three_hour_budget(prepared, monkeypatch):
    root, args, _ = prepared
    overnight_args(args)
    config = parallel.create_config(root, args, "query", 0.01, 2, "shuffled")
    reviews = parallel.verify_reviews(
        root, args.review, args.deadline_utc, overnight=True
    )
    path = parallel.make_manifest(root, args, "fit", [config], 20000, reviews)
    calls = []
    monkeypatch.setattr(parallel, "environment", lambda *_: {})
    monkeypatch.setattr(
        parallel, "run_child", lambda *arguments: calls.append(arguments) or 0
    )
    parallel.task(
        SimpleNamespace(
            task_manifest=path, manifest_sha256=parallel.digest(path), index=0
        )
    )
    assert calls[0][3] == 10980


def test_audit_independent_binary_metric_formulas_and_duplicate_rejection(tmp_path):
    audit = parallel.audit_module()
    path = tmp_path / "topk.jsonl"
    rows = [
        {
            "user_id": "u1",
            "top_items": ["x", "a", "b"],
            "relevant_items": ["a", "b"],
            "metrics": {"ndcg@2": 999},
        },
        {"user_id": "u2", "top_items": ["c", "d"], "relevant_items": ["z"]},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    metrics, _ = audit.recompute(path, (2,))
    assert metrics["test/recall@2"] == 0.25
    assert metrics["test/hitrate@2"] == 0.5
    assert metrics["test/mrr@2"] == 0.25
    assert metrics["test/ndcg@2"] == pytest.approx(
        (1 / __import__("math").log2(3)) / (1 + 1 / __import__("math").log2(3)) / 2
    )
    path.write_text(path.read_text() + json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        audit.recompute(path, (2,))


@pytest.mark.parametrize(
    "case", ["label", "mask", "catalog", "missing-user", "short-topk"]
)
def test_audit_checks_predictions_against_independent_cohort(tmp_path, case):
    audit = parallel.audit_module()
    row = {
        "user_id": "u",
        "top_items": [str(i) for i in range(20)],
        "relevant_items": ["2"],
    }
    cohort = ({"u": "2"}, {"u": set()}, {str(i) for i in range(20)})
    if case == "label":
        row["relevant_items"] = ["3"]
    elif case == "mask":
        cohort[1]["u"].add("0")
    elif case == "catalog":
        row["top_items"][0] = "unknown"
    elif case == "missing-user":
        cohort[0]["other"] = "4"
    else:
        row["top_items"].pop()
    path = tmp_path / "topk.jsonl"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        audit.recompute(path, cohort=cohort)


@pytest.mark.parametrize(
    "case", ["metrics", "checkpoint", "config", "manifest", "task", "labels", "mask"]
)
def test_audit_failure_never_reports_partial_results(prepared, monkeypatch, case):
    root, args, _ = prepared
    overnight_args(args)
    audit = parallel.audit_module()
    cohort = ({"u": "b"}, {"u": set()}, {"a", "b", *[f"i{i}" for i in range(18)]})
    monkeypatch.setattr(audit, "load_cohort", lambda *_: cohort)
    monkeypatch.setattr(parallel, "audit_module", lambda: audit)
    FakeScheduler(monkeypatch, root)
    parallel.controller(args)
    frozen = parallel.read(root / "parallel-frozen-selection.json")["runs"]
    directory = root / "runs" / frozen[0]["run_id"]
    if case == "metrics":
        parallel.save(directory / "test-metrics.json", {"test/ndcg@10": 0.1})
    elif case == "checkpoint":
        (directory / "best.pt").write_bytes(b"changed")
    elif case == "config":
        config = parallel.read(directory / "config.json")
        config["epochs"] = 151
        parallel.save(directory / "config.json", config)
    elif case == "manifest":
        state = parallel.read(root / "parallel-operation.json")
        Path(state["phases"][0]["manifest"]).write_text("{}")
    elif case == "task":
        record = parallel.read(directory / "task-eval.json")
        record["manifest_sha256"] = "changed"
        parallel.save(directory / "task-eval.json", record)
    elif case == "labels":
        # Every arm has the same wrong label: cross-export consistency is insufficient.
        for fit in frozen:
            path = root / "runs" / fit["run_id"] / "test-topk.jsonl"
            row = json.loads(path.read_text())
            row["relevant_items"] = ["a"]
            path.write_text(json.dumps(row) + "\n")
    else:
        cohort[1]["u"].add("a")
    assert audit.write_audit(root, root / "audit.md") is False
    text = (root / "audit.md").read_text()
    assert "Incomplete: no new results" in text
    assert "Means and sample standard deviations" not in text
    assert "TEST NDCG@10 summary" not in text


def test_audit_reads_independent_manifest_hashed_split(tmp_path, monkeypatch):
    audit = parallel.audit_module()
    monkeypatch.setattr(audit, "EXPECTED_USERS", 1)
    root = tmp_path
    split = root / "preparation/split"
    split.mkdir(parents=True)
    for phase, items in (("train", ["a", "b"]), ("valid", ["c"]), ("test", ["d"])):
        (split / f"{phase}.inter").write_text(
            "user_id:token\titem_id:token\ttimestamp:float\n"
            + "".join(f"u\t{item}\t1\n" for item in items)
        )
    parallel.save(
        split / "manifest.json",
        {
            "users": 1,
            "outputs": {
                f"{phase}.inter": parallel.digest(split / f"{phase}.inter")
                for phase in ("train", "valid", "test")
            },
        },
    )
    parallel.save(
        root / "preparation/audit.json",
        {
            "users": 1,
            "files": {},
            "split_manifest_sha256": parallel.digest(split / "manifest.json"),
        },
    )
    state = {
        "preparation_audit_sha256": parallel.digest(root / "preparation/audit.json")
    }
    assert audit.load_cohort(root, state) == (
        {"u": "d"},
        {"u": {"a", "b", "c"}},
        {"a", "b", "c", "d"},
    )
    (split / "test.inter").write_text("changed")
    with pytest.raises(ValueError, match="split file changed"):
        audit.load_cohort(root, state)


@pytest.mark.parametrize("delayed", ["missing", "running", "metrics"])
def test_completed_accounting_waits_for_delayed_files(prepared, monkeypatch, delayed):
    root, args, clock = prepared
    quick_args(args)
    scheduler = FakeScheduler(monkeypatch, root)
    original_command = scheduler.command
    pending = {}
    polls = []

    def command(argv, deadline):
        result = original_command(argv, deadline)
        if argv[0] == "sbatch" and scheduler.submissions[-1][2]["phase"] == "eval":
            manifest = scheduler.submissions[-1][2]
            row = manifest["rows"][-1]
            path = parallel.task_record_path(manifest, row)
            if delayed == "metrics":
                path = Path(row["config_path"]).parent / "test-metrics.json"
            pending["path"], pending["value"] = path, path.read_text()
            if delayed == "running":
                status = json.loads(pending["value"])
                status.update(status="running", exit_code=None)
                parallel.save(path, status)
            else:
                path.unlink()
        if argv[0] == "sacct" and pending:
            polls.append(True)
            if len(polls) == 2:
                pending["path"].write_text(pending["value"])
        return result

    monkeypatch.setattr(parallel, "command", command)
    parallel.controller(args)
    assert len(polls) == 2
    assert parallel.read(root / "parallel-operation.json")["status"] == "finished"
    assert clock[0] == 1020
    assert scheduler.cancelled == []


def test_completed_accounting_still_rejects_bad_record_hash(prepared, monkeypatch):
    root, args, _ = prepared
    quick_args(args)
    scheduler = FakeScheduler(monkeypatch, root)
    original_command = scheduler.command

    def command(argv, deadline):
        result = original_command(argv, deadline)
        if argv[0] == "sbatch":
            manifest = scheduler.submissions[-1][2]
            path = parallel.task_record_path(manifest, manifest["rows"][0])
            status = parallel.read(path)
            status["manifest_sha256"] = "wrong"
            parallel.save(path, status)
        return result

    monkeypatch.setattr(parallel, "command", command)
    with pytest.raises(ValueError, match="bound worker record"):
        parallel.controller(args)


def finalizer_fixture(prepared, monkeypatch):
    import shutil
    from datetime import UTC, datetime

    root, args, clock = prepared
    overnight_args(args)
    monkeypatch.setattr(
        parallel, "timestamp", lambda: datetime.fromtimestamp(clock[0], UTC).isoformat()
    )
    audit = parallel.audit_module()
    cohort = ({"u": "b"}, {"u": set()}, {"a", "b", *[f"i{i}" for i in range(18)]})
    monkeypatch.setattr(audit, "load_cohort", lambda *_: cohort)
    monkeypatch.setattr(parallel, "audit_module", lambda: audit)
    FakeScheduler(monkeypatch, root)
    parallel.controller(args)
    original = parallel.read(root / "parallel-operation.json")
    original.update(
        status="failed",
        exit_code=1,
        completed_arrays=["8000"],
        error="FileNotFoundError: task-eval.json",
    )
    parallel.save(root / "parallel-operation.json", original)
    original_code = root / "controller/scripts"
    original_code.mkdir(parents=True)
    for name in ("sasrec_parallel.py", "sasrec_audit.py"):
        shutil.copy(Path(parallel.__file__).with_name(name), original_code / name)
    frozen = parallel.read(root / "parallel-frozen-selection.json")
    for fit in frozen["runs"]:
        directory = root / "runs" / fit["run_id"]
        (directory / "best.identity.json").write_text("{}")
        for phase in ("fit", "eval"):
            path = directory / f"task-{phase}.json"
            task = parallel.read(path)
            task.update(
                started_at=parallel.timestamp(),
                ended_at=parallel.timestamp(),
                controller_sha256=original["controller_sha256"],
                native_source_manifest_sha256=original["native_source_manifest_sha256"],
            )
            parallel.save(path, task)
    spec = importlib.util.spec_from_file_location(
        "sasrec_finalize", Path(parallel.__file__).with_name("sasrec_finalize.py")
    )
    finalizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(finalizer)
    monkeypatch.setattr(
        finalizer,
        "load_module",
        lambda path, name: parallel if "original" in name else audit,
    )
    review = root / "recovery-review.json"
    parallel.save(
        review,
        {
            "accepted": True,
            "approved_protocol": finalizer.PROTOCOL,
            "original_operation_sha256": parallel.digest(
                root / "parallel-operation.json"
            ),
            "original_controller_sha256": original["controller_sha256"],
            "finalizer_sha256": parallel.digest(finalizer.__file__),
            "controller_sha256": parallel.digest(parallel.__file__),
            "audit_sha256": parallel.digest(audit.__file__),
            "blocking_findings": [],
        },
    )

    def accounting(argv, **kwargs):
        assert argv[0] == "sacct"
        job = argv[argv.index("--jobs") + 1]
        return SimpleNamespace(
            stdout="".join(f"{job}_{i}|COMPLETED|0:0\n" for i in range(15)),
            returncode=0,
        )

    monkeypatch.setattr(finalizer.subprocess, "run", accounting)
    return root, finalizer, review


def test_readonly_finalizer_retains_originals_and_rejects_second_attempt(
    prepared, monkeypatch
):
    root, finalizer, review = finalizer_fixture(prepared, monkeypatch)
    original = (root / "parallel-operation.json").read_bytes()
    old_audit = (root / "audit.md").read_bytes()
    state = finalizer.finalize(root, review)
    assert state["status"] == "finished"
    assert len(parallel.read(root / "recovered-results.json")) == 15
    assert (
        "No training or evaluation was rerun"
        in (root / "recovered-audit.md").read_text()
    )
    assert (root / "parallel-operation.json").read_bytes() == original
    assert (root / "audit.md").read_bytes() == old_audit
    with pytest.raises(FileExistsError):
        finalizer.finalize(root, review)


@pytest.mark.parametrize("case", ["accounting", "checkpoint", "review"])
def test_finalizer_rejects_incomplete_or_altered_evidence(prepared, monkeypatch, case):
    root, finalizer, review = finalizer_fixture(prepared, monkeypatch)
    if case == "accounting":
        monkeypatch.setattr(
            finalizer.subprocess,
            "run",
            lambda *_a, **_kw: SimpleNamespace(stdout="", returncode=0),
        )
    elif case == "checkpoint":
        fit = parallel.read(root / "parallel-frozen-selection.json")["runs"][0]
        (root / "runs" / fit["run_id"] / "best.pt").write_bytes(b"changed")
    else:
        value = parallel.read(review)
        value["audit_sha256"] = "changed"
        parallel.save(review, value)
    with pytest.raises(ValueError):
        finalizer.finalize(root, review)
    assert not (root / "recovered-results.json").exists()


def test_completed_accounting_missing_record_times_out_and_cancels(
    prepared, monkeypatch
):
    root, args, clock = prepared
    quick_args(args)
    scheduler = FakeScheduler(monkeypatch, root)
    original_command = scheduler.command

    def command(argv, deadline):
        result = original_command(argv, deadline)
        if argv[0] == "sbatch":
            manifest = scheduler.submissions[-1][2]
            parallel.task_record_path(manifest, manifest["rows"][-1]).unlink()
        return result

    monkeypatch.setattr(parallel, "command", command)
    monkeypatch.setattr(
        parallel.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + 21600)
    )
    with pytest.raises(TimeoutError):
        parallel.controller(args)
    assert scheduler.cancelled == ["8000"]
    assert not (root / "parallel-frozen-selection.json").exists()
