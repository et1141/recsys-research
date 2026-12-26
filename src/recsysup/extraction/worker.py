"""Dataset-agnostic, stdlib-only shard worker for cluster feature extraction.

Each worker starts one local ``llama-server``, runs a smoke gate against the
shared reference, then atomically claims JSONL shards from ``--shards-dir`` and
publishes compressed ``answers.jsonl.gz`` files into ``--run-dir/out/<shard>/``.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gzip
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

from . import runner

OTHER_CARD_TOL = 0.02
SMOKE_LIMIT = 10
DEFAULT_MIN_FREE_BYTES = 5 * 2**30
DEFAULT_STALE_SEC = 900
DEFAULT_MAX_FAILURES = 3
DEFAULT_WORDS = 1500
DEFAULT_CONCURRENCY = 4
_STOPPING = threading.Event()


def _die_with_parent() -> None:
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def _terminate_process(proc: subprocess.Popen[Any], timeout: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
        proc.wait(timeout=timeout)


def _default_port() -> int:
    return 18622 + int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")) * 10


def start_server(
    server_bin: str,
    model_path: str,
    model_id: str,
    local_dir: Path,
    port: int,
    ctx: int | None = None,
) -> subprocess.Popen[Any]:
    """Start a local llama-server instance and wait until /health returns ok."""
    with socket.socket() as check:
        if check.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use")
    ctx_size = str(ctx if ctx is not None else os.environ.get("LLAMA_CTX", "8192"))
    cmd = [
        server_bin,
        "-m",
        model_path,
        "--alias",
        model_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "999",
        "--fit",
        "off",
        "-c",
        ctx_size,
        "-b",
        ctx_size,
        "-ub",
        ctx_size,
        "-np",
        "1",
        "-t",
        "4",
        "--no-cache-prompt",
    ]
    log_path = local_dir / "server.log"
    with log_path.open("a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            # Called before heartbeat thread starts, so preexec_fn is safe.
            preexec_fn=_die_with_parent if sys.platform == "linux" else None,  # noqa: PLW1509
        )
    for _ in range(450):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=2
            ) as resp:
                if json.load(resp).get("status") == "ok":
                    return proc
        except (OSError, ValueError):
            time.sleep(2)
    _terminate_process(proc)
    raise TimeoutError("Timed out waiting for llama-server /health")


def answer_to_probs(value: dict[str, Any]) -> dict[str, float]:
    """Convert one native JEV answer dict into a label->probability dict."""
    qtype = value.get("type")
    if qtype == "choice":
        return {k: float(v) for k, v in value["probabilities"].items()}
    if qtype == "noul":
        p_true = min(1.0, max(0.0, float(value["noul"])))
        p_false = min(1.0, max(0.0, round(1.0 - p_true, 10)))
        return {"true": p_true, "false": p_false}
    if qtype == "score":
        legend = value["legend"]
        return {str(legend[k]): float(v) for k, v in value["probabilities"].items()}
    if "probabilities" in value:
        return {k: float(v) for k, v in value["probabilities"].items()}
    raise ValueError(f"Unsupported answer type {qtype!r}")


def _shard_nonblank_ids(shard_path: Path, limit: int = 0) -> list[str]:
    ids: list[str] = []
    with shard_path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit and i >= limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            if not str(row.get("text", "")).strip():
                continue
            rid = row.get("review_id", row.get("row_id"))
            ids.append(str(rid))
    return ids


def export_shard_answers(
    db_path: Path,
    *,
    dataset: str,
    recipe_id: str,
    shard_path: Path,
    out_path: Path,
    meta: dict[str, Any],
    limit: int = 0,
) -> dict[str, Any]:
    """Export committed window answers from SQLite into gzipped JSONL."""
    ids = _shard_nonblank_ids(shard_path, limit=limit)
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    query = """
        SELECT r.review_id, w.start, w.end, a.feature_id, a.value, w.response
        FROM reviews r
        JOIN windows w ON w.text_hash = r.text_hash AND w.recipe_id = ?
        JOIN answers a ON a.window_id = w.id
        WHERE r.dataset = ? AND r.review_id IN (SELECT value FROM json_each(?))
        ORDER BY r.review_id, w.start, a.feature_id
    """
    with contextlib.closing(sqlite3.connect(db_path)) as con:
        for rid, start, end, feature_id, value_json, response_json in con.execute(
            query, (recipe_id, dataset, json.dumps(ids))
        ):
            key = (str(rid), int(start))
            entry = rows.setdefault(
                key,
                {
                    "dataset": dataset,
                    "review_id": str(rid),
                    "start": int(start),
                    "end": int(end),
                    "input_tokens": int(
                        json.loads(response_json).get("usage", {}).get("input_tokens")
                        or 0
                    ),
                    "answers": {},
                },
            )
            entry["answers"][str(feature_id)] = answer_to_probs(json.loads(value_json))

    found_ids = {k[0] for k in rows}
    missing = set(ids) - found_ids
    if missing:
        raise ValueError(
            f"Missing extracted answers for {len(missing)} reviews (sample: {sorted(missing)[:5]})"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    header = {
        "meta": {
            **meta,
            "dataset": dataset,
            "recipe_id": recipe_id,
            "reviews": len(ids),
            "windows": len(rows),
        }
    }
    try:
        with gzip.open(tmp_path, "wt", encoding="utf-8") as fh:
            fh.write(json.dumps(header, ensure_ascii=False) + "\n")
            for row in rows.values():
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return header["meta"]


def _load_answers_map(
    path: Path,
) -> dict[tuple[str, int, int], dict[str, dict[str, float]]]:
    data: dict[tuple[str, int, int], dict[str, dict[str, float]]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            raise ValueError(f"Empty answers file: {path}")
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row["review_id"]), int(row["start"]), int(row["end"]))
            data[key] = row["answers"]
    return data


def compare_smoke(
    reference_path: Path, candidate_path: Path, *, tol: float = OTHER_CARD_TOL
) -> float:
    """Validate candidate smoke answers match reference within `tol`."""
    ref = _load_answers_map(reference_path)
    cand = _load_answers_map(candidate_path)
    if set(ref.keys()) != set(cand.keys()):
        missing = sorted(set(ref) - set(cand))[:5]
        extra = sorted(set(cand) - set(ref))[:5]
        raise ValueError(f"Smoke window mismatch: missing={missing}, extra={extra}")
    max_diff = 0.0
    for key in sorted(ref.keys()):
        ref_ans = ref[key]
        cand_ans = cand[key]
        if set(ref_ans.keys()) != set(cand_ans.keys()):
            raise ValueError(
                f"Smoke feature mismatch for {key}: "
                f"{sorted(ref_ans)} vs {sorted(cand_ans)}"
            )
        for fid in sorted(ref_ans.keys()):
            rp = ref_ans[fid]
            cp = cand_ans[fid]
            if set(rp.keys()) != set(cp.keys()):
                raise ValueError(
                    f"Smoke option mismatch for {key} {fid}: "
                    f"{sorted(rp)} vs {sorted(cp)}"
                )
            for opt in rp:
                diff = abs(float(rp[opt]) - float(cp[opt]))
                max_diff = max(max_diff, diff)
                if diff > tol:
                    raise ValueError(
                        f"Smoke diff {diff:.4f} > {tol} at {key} {fid}[{opt}]"
                    )
    return max_diff


def claim(
    claims_dir: Path, unit: str, owner: str, *, stale_sec: int = DEFAULT_STALE_SEC
) -> bool:
    """Atomically claim a shard via mkdir, reclaiming stale claims older than stale_sec."""
    path = claims_dir / unit
    owner_file = path / "owner"
    try:
        path.mkdir()
    except FileExistsError:
        try:
            current_owner = owner_file.read_text(encoding="utf-8").strip()
            age = time.time() - owner_file.stat().st_mtime
        except FileNotFoundError:
            current_owner = ""
            try:
                age = time.time() - path.stat().st_mtime
            except FileNotFoundError:
                return False
        if current_owner != owner and age <= stale_sec:
            return False
        if current_owner != owner:
            # Reclaim stale claim atomically by renaming it aside first.
            stale = claims_dir / f".stale.{unit}.{os.getpid()}.{time.time_ns()}"
            try:
                os.replace(path, stale)
            except OSError:
                return False
            shutil.rmtree(stale, ignore_errors=True)
            try:
                path.mkdir()
            except FileExistsError:
                return False
    owner_file.write_text(owner, encoding="utf-8")
    os.utime(owner_file, None)
    return True


def release(claims_dir: Path, unit: str, owner: str) -> None:
    path = claims_dir / unit
    owner_file = path / "owner"
    with contextlib.suppress(OSError):
        if owner_file.read_text(encoding="utf-8").strip() == owner:
            shutil.rmtree(path, ignore_errors=True)


def stop_reason(
    run_dir: Path, *, min_free_bytes: int = DEFAULT_MIN_FREE_BYTES
) -> str | None:
    if (run_dir / "STOP").exists():
        return "STOP file"
    free = shutil.disk_usage(run_dir).free
    if free < min_free_bytes:
        return f"disk guard: {free / 2**30:.2f} GiB free < {min_free_bytes / 2**30:.2f} GiB"
    return None


def _heartbeat(current: list[Path], run_dir: Path, min_free_bytes: int) -> None:
    while not _STOPPING.is_set():
        time.sleep(30)
        with contextlib.suppress(OSError, IndexError):
            if current:
                os.utime(current[0] / "owner", None)
        with contextlib.suppress(OSError):
            reason = stop_reason(run_dir, min_free_bytes=min_free_bytes)
            if reason:
                print(f"stop: {reason}", flush=True)
                _STOPPING.set()
                os.kill(os.getpid(), signal.SIGTERM)
                return


def _publish_shard_dir(staging_dir: Path, target_dir: Path, tmp_root: Path) -> None:
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = tmp_root / f"{target_dir.name}.{os.getpid()}.{time.time_ns()}"
    shutil.copytree(staging_dir, tmp_dir)
    if (target_dir / "answers.jsonl.gz").is_file():
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return
    try:
        os.replace(tmp_dir, target_dir)
    except OSError:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if not (target_dir / "answers.jsonl.gz").is_file():
            raise


def run_shard(
    shard_path: Path,
    db_path: Path,
    target_dir: Path,
    *,
    run_dir: Path,
    local_dir: Path,
    dataset: str,
    model_id: str,
    port: int,
    words: int,
    concurrency: int,
    worker_id: str,
    limit: int = 0,
    publish: bool = True,
) -> float:
    """Run extraction on one shard and atomically publish ``answers.jsonl.gz``."""
    t0 = time.monotonic()
    runner_args = argparse.Namespace(
        input=shard_path,
        dataset=dataset,
        features=run_dir / "features.json",
        select=None,
        db=db_path,
        url=f"http://127.0.0.1:{port}",
        api_key_file=local_dir / "key",
        model_id=model_id,
        model_metadata=run_dir / "model-metadata.json"
        if (run_dir / "model-metadata.json").is_file()
        else None,
        state_file=run_dir / "state.txt",
        words=words,
        concurrency=concurrency,
        retries=5,
        timeout=600,
        limit=limit,
    )
    runner.run(runner_args)
    with contextlib.closing(sqlite3.connect(db_path)) as con:
        recipe_row = con.execute("SELECT id FROM recipes LIMIT 1").fetchone()
    if recipe_row is None:
        raise RuntimeError(f"No recipe registered in {db_path}")
    recipe_id = str(recipe_row[0])

    meta = {
        "worker": worker_id,
        "model_id": model_id,
        "shard": shard_path.stem,
        "llama_ctx": int(os.environ.get("LLAMA_CTX", "8192")),
    }
    if publish:
        staging = local_dir / "staging" / shard_path.stem
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        export_shard_answers(
            db_path,
            dataset=dataset,
            recipe_id=recipe_id,
            shard_path=shard_path,
            out_path=staging / "answers.jsonl.gz",
            meta=meta,
            limit=limit,
        )
        _publish_shard_dir(staging, target_dir, run_dir / "tmp")
        shutil.rmtree(staging, ignore_errors=True)
    else:
        export_shard_answers(
            db_path,
            dataset=dataset,
            recipe_id=recipe_id,
            shard_path=shard_path,
            out_path=target_dir / "answers.jsonl.gz",
            meta=meta,
            limit=limit,
        )
    return time.monotonic() - t0


def _failure_counts(failed_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not failed_dir.is_dir():
        return counts
    for entry in failed_dir.iterdir():
        stem = entry.name.split(".", 1)[0]
        counts[stem] = counts.get(stem, 0) + 1
    return counts


def work_loop(
    shards: list[Path],
    *,
    run_dir: Path,
    local_dir: Path,
    dataset: str,
    model_id: str,
    port: int,
    words: int,
    concurrency: int,
    worker_id: str,
    stale_sec: int = DEFAULT_STALE_SEC,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    max_failures: int = DEFAULT_MAX_FAILURES,
    small: bool = False,
    alive=lambda: True,
    wait_sec: float = 60.0,
    current: list[Path] | None = None,
    shard_runner=run_shard,
) -> dict[str, int]:
    """Claim and process free shards until none remain or stop triggers."""
    out_dir = run_dir / "out"
    claims_dir = run_dir / "claims"
    failed_dir = run_dir / "failed"
    for d in (out_dir, claims_dir, failed_dir, local_dir):
        d.mkdir(parents=True, exist_ok=True)
    if current is None:
        current = []
    consecutive_failures = 0
    done_by_me = 0
    failed_by_me = 0

    while not _STOPPING.is_set():
        done = {
            name
            for name in os.listdir(out_dir)
            if (out_dir / name / "answers.jsonl.gz").is_file()
        }
        fail_counts = _failure_counts(failed_dir)
        mine = {p.name.split(".", 1)[0] for p in failed_dir.glob(f"*.{worker_id}.*")}
        todo = [
            s
            for s in shards
            if s.stem not in done
            and fail_counts.get(s.stem, 0) < max_failures
            and s.stem not in mine
        ]
        if small:
            todo = [s for s in todo if "-L" not in s.stem]
        if not todo:
            break
        todo.sort(key=lambda s: not (local_dir / f"{s.stem}.sqlite").exists())
        claimed_any = False
        for shard in todo:
            reason = stop_reason(run_dir, min_free_bytes=min_free_bytes)
            if reason:
                print(f"stop: {reason}", flush=True)
                return {"done": done_by_me, "failed": failed_by_me}
            if not claim(claims_dir, shard.stem, worker_id, stale_sec=stale_sec):
                continue
            claimed_any = True
            current[:] = [claims_dir / shard.stem]
            db_path = local_dir / f"{shard.stem}.sqlite"
            target_dir = out_dir / shard.stem
            try:
                if not (target_dir / "answers.jsonl.gz").is_file():
                    elapsed = shard_runner(
                        shard,
                        db_path,
                        target_dir,
                        run_dir=run_dir,
                        local_dir=local_dir,
                        dataset=dataset,
                        model_id=model_id,
                        port=port,
                        words=words,
                        concurrency=concurrency,
                        worker_id=worker_id,
                    )
                    print(f"{shard.stem} {elapsed:.1f}s", flush=True)
                    done_by_me += 1
                    consecutive_failures = 0
                for p in local_dir.glob(f"{db_path.name}*"):
                    with contextlib.suppress(OSError):
                        p.unlink()
            except Exception as error:
                if _STOPPING.is_set():
                    raise SystemExit(143) from error
                traceback.print_exc()
                failed_path = failed_dir / f"{shard.stem}.{worker_id}.{time.time_ns()}"
                failed_path.write_text(repr(error)[:2000], encoding="utf-8")
                failed_by_me += 1
                consecutive_failures += 1
                if consecutive_failures >= max_failures or not alive():
                    raise
            finally:
                current.clear()
                release(claims_dir, shard.stem, worker_id)
            break
        if not claimed_any:
            time.sleep(wait_sec)
    return {"done": done_by_me, "failed": failed_by_me}


def _select_smoke_shard(shards_dir: Path, shards: list[Path]) -> tuple[Path, int]:
    smoke_file = shards_dir / "smoke" / "smoke.jsonl"
    if smoke_file.is_file():
        return smoke_file, 0
    return shards[0], SMOKE_LIMIT


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--local-dir", type=Path, required=True)
    p.add_argument("--server", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--words", type=int, default=DEFAULT_WORDS)
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--min-free-bytes", type=int, default=DEFAULT_MIN_FREE_BYTES)
    p.add_argument("--stale-sec", type=int, default=DEFAULT_STALE_SEC)
    p.add_argument("--max-failures", type=int, default=DEFAULT_MAX_FAILURES)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--small", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _STOPPING.clear()
    worker_id = os.environ.get("FULL_WORKER", socket.gethostname().split(".")[0])
    port = args.port if args.port is not None else _default_port()

    def _on_signal(*_: Any) -> None:
        _STOPPING.set()
        sys.exit(143)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGHUP, _on_signal)

    for d in (
        args.local_dir,
        *(
            args.run_dir / sub
            for sub in ("out", "claims", "failed", "tmp", "logs", "smoke")
        ),
    ):
        d.mkdir(parents=True, exist_ok=True)
    (args.local_dir / "key").write_text("local-server-without-key", encoding="utf-8")

    shards = sorted((args.shards_dir / "reviews").glob("*.jsonl"))
    if not shards:
        print(f"No shards found under {args.shards_dir / 'reviews'}", flush=True)
        return 0

    server = start_server(args.server, args.model, args.model_id, args.local_dir, port)
    print(f"server ready {worker_id} {len(shards)} shards port={port}", flush=True)
    try:
        try:
            smoke_shard, smoke_limit = _select_smoke_shard(args.shards_dir, shards)
            smoke_local = args.local_dir / "smoke"
            shutil.rmtree(smoke_local, ignore_errors=True)
            smoke_local.mkdir(parents=True)
            smoke_out = args.run_dir / "smoke" / worker_id
            elapsed = run_shard(
                smoke_shard,
                smoke_local / "smoke.sqlite",
                smoke_out,
                run_dir=args.run_dir,
                local_dir=args.local_dir,
                dataset=args.dataset,
                model_id=args.model_id,
                port=port,
                words=args.words,
                concurrency=args.concurrency,
                worker_id=worker_id,
                limit=smoke_limit,
                publish=False,
            )
            print(f"smoke {worker_id} {elapsed:.1f}s", flush=True)
            ref_path = args.run_dir / "smoke" / "reference" / "answers.jsonl.gz"
            cand_path = smoke_out / "answers.jsonl.gz"
            if args.smoke_only:
                if not ref_path.is_file():
                    ref_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_ref = ref_path.with_name(f".{ref_path.name}.{os.getpid()}.tmp")
                    shutil.copyfile(cand_path, tmp_ref)
                    os.replace(tmp_ref, ref_path)
                print(f"smoke reference ready: {ref_path}", flush=True)
                return 0
            if not ref_path.is_file():
                raise FileNotFoundError(f"Missing smoke reference: {ref_path}")
            max_diff = compare_smoke(ref_path, cand_path)
            print(f"smoke gate passed max_diff={max_diff:.6f}", flush=True)
        except Exception:  # noqa: BLE001 -- exit 3 prevents launcher restart loops
            traceback.print_exc()
            print("SMOKE TEST FAILED", flush=True)
            return 3

        current: list[Path] = []
        hb = threading.Thread(
            target=_heartbeat,
            args=(current, args.run_dir, args.min_free_bytes),
            daemon=True,
        )
        hb.start()
        summary = work_loop(
            shards,
            run_dir=args.run_dir,
            local_dir=args.local_dir,
            dataset=args.dataset,
            model_id=args.model_id,
            port=port,
            words=args.words,
            concurrency=args.concurrency,
            worker_id=worker_id,
            stale_sec=args.stale_sec,
            min_free_bytes=args.min_free_bytes,
            max_failures=args.max_failures,
            small=args.small,
            alive=lambda: server.poll() is None,
            current=current,
        )
        print(f"worker finished {summary}", flush=True)
        return 0
    finally:
        _STOPPING.set()
        _terminate_process(server)
        print("stopped", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
