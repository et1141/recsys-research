"""Supervisor backup: a consistent copy of a live WAL database."""

import importlib.util
import json
import os
import signal
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "extraction_supervisor.py"
spec = importlib.util.spec_from_file_location("extraction_supervisor", SCRIPT)
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


def test_backup_includes_uncheckpointed_wal_rows(tmp_path):
    source = tmp_path / "live.sqlite"
    target = tmp_path / "shared" / "copy.sqlite"
    with closing(sqlite3.connect(source)) as live:
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("PRAGMA wal_autocheckpoint=0")
        live.execute("CREATE TABLE t(x)")
        live.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(100)])
        live.commit()
        assert (tmp_path / "live.sqlite-wal").stat().st_size > 0
        assert supervisor.backup(source, target)
    with closing(sqlite3.connect(target)) as copy:
        assert copy.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 100
    assert not target.with_name(target.name + ".part").exists()


def test_sigterm_stops_client_and_writes_final_backup(tmp_path):
    fake = tmp_path / "fake" / "recsysup" / "extraction"
    fake.mkdir(parents=True)
    (fake.parent / "__init__.py").write_text("")
    (fake / "__init__.py").write_text("")
    (fake / "__main__.py").write_text(
        "import sqlite3, sys, time\n"
        "db = sqlite3.connect(sys.argv[sys.argv.index('--db') + 1])\n"
        "db.execute('CREATE TABLE IF NOT EXISTS t(x)'); db.commit()\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    shared = tmp_path / "shared" / "run.sqlite"
    process = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPT),
            "--db",
            str(tmp_path / "live.sqlite"),
            "--backup",
            str(shared),
            "--",
            "--input",
            "unused",
        ],
        env={**os.environ, "PYTHONPATH": str(tmp_path / "fake")},
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout.readline().strip() == "ready"
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=20) != 0
    status = json.loads(shared.with_name("run.status.json").read_text())
    assert status["state"] == "stopped"
    assert shared.exists()


def test_backup_without_source_is_a_no_op(tmp_path):
    assert not supervisor.backup(tmp_path / "missing.sqlite", tmp_path / "copy.sqlite")
