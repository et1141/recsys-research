"""Keep one extraction client running and back up its database to shared storage.

The client resumes from its local SQLite database after a crash, so a restart
repeats at most the in-flight windows. A consistent copy goes to the backup path
every --interval seconds and when the supervisor stops. To move a run to another
host, copy the backup to that host's local disk and start the supervisor there.

Example (lab host, repository on the shared disk):
    PYTHONPATH=src python3.12 scripts/extraction_supervisor.py \
        --db /var/tmp/$USER/run/extraction.sqlite \
        --backup /ziob/$USER/extractions/run/extraction.sqlite \
        -- --input reviews.jsonl --dataset ... --features ... --url ...
"""

import argparse
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path


def backup(source, target):
    """Copy a live WAL database consistently, then replace the target atomically."""
    if not source.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    temporary.unlink(missing_ok=True)
    with (
        closing(sqlite3.connect(f"file:{source}?mode=ro", uri=True)) as live,
        closing(sqlite3.connect(temporary)) as copy,
    ):
        live.backup(copy)
        if copy.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("Backup failed its integrity check")
    os.replace(temporary, target)
    return True


def write_status(path, **fields):
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(fields, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Local active database")
    parser.add_argument("--backup", type=Path, required=True, help="Shared copy")
    parser.add_argument("--interval", type=float, default=900)
    parser.add_argument("--max-restarts", type=int, default=50)
    parser.add_argument("--restart-delay", type=float, default=60)
    parser.add_argument("client", nargs=argparse.REMAINDER, help="-- runner arguments")
    args = parser.parse_args()
    client = args.client[1:] if args.client[:1] == ["--"] else args.client
    if "--db" in client:
        parser.error("Pass the database with the supervisor's --db only")
    command = [
        sys.executable,
        "-m",
        "recsysup.extraction",
        *client,
        "--db",
        str(args.db),
    ]
    args.backup.parent.mkdir(parents=True, exist_ok=True)
    status = args.backup.with_name(args.backup.stem + ".status.json")
    host = os.uname().nodename
    stop = threading.Event()
    lock = threading.Lock()

    def safe_backup():
        with lock:
            try:
                return backup(args.db, args.backup)
            except Exception as error:  # noqa: BLE001 -- a failed copy must not stop extraction
                print(
                    json.dumps({"stage": "backup_failed", "error": str(error)}),
                    flush=True,
                )
                return False

    def periodic():
        while not stop.wait(args.interval):
            if safe_backup():
                print(json.dumps({"stage": "backup", "time": time.time()}), flush=True)

    threading.Thread(target=periodic, daemon=True).start()
    child = None

    def terminate(signum, _frame):
        # Slurm sends SIGTERM before its time limit: stop cleanly and back up.
        stop.set()
        if child and child.poll() is None:
            child.terminate()
        print(json.dumps({"stage": "signal", "signal": signum}), flush=True)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    restarts = 0
    while True:
        write_status(
            status, state="running", host=host, restarts=restarts, started=time.time()
        )
        child = subprocess.Popen(command)
        code = child.wait()
        if code == 0 or stop.is_set():
            break
        restarts += 1
        print(
            json.dumps({"stage": "client_exit", "code": code, "restarts": restarts}),
            flush=True,
        )
        if restarts > args.max_restarts or stop.wait(args.restart_delay):
            break
    stopped = stop.is_set() and code != 0
    stop.set()
    safe_backup()
    state = "complete" if code == 0 else "stopped" if stopped else "failed"
    write_status(
        status, state=state, host=host, restarts=restarts, finished=time.time()
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
