import json
import subprocess

import pytest

from recsysup.extraction import slurm


def write_args(tmp_path, *extra):
    out = tmp_path / "job.sbatch"
    argv = [
        "sbatch",
        "--track",
        "products",
        "--model",
        "flash",
        "--input",
        "/cluster/books.jsonl",
        "--schema",
        "/cluster/schema.json",
        "--src",
        "/cluster/src",
        "--run-dir",
        "/cluster/runs",
        "--run-name",
        "books-v1",
        "--shards",
        "3",
        "--time",
        "10:00:00",
        "--out",
        str(out),
        *extra,
    ]
    return argv, out


def test_products_array_script(tmp_path):
    argv, out = write_args(tmp_path)
    assert slurm.main(argv) == 0
    text = out.read_text()
    assert "#SBATCH --array=0-2%2" in text
    assert "--shard-index $TASK --shard-count 3" in text
    assert "--port $((18500 + TASK))" in text
    assert "--max-seconds 35700" in text
    assert 'OUT=/cluster/runs/books-v1/shard-$(printf %03d "$TASK")' in text
    assert "recsysup/extraction/product_job.py" in text
    assert "-eq 6732781824" in text
    assert subprocess.run(["bash", "-n", str(out)], check=False).returncode == 0


def test_cases_rejects_shards(tmp_path):
    argv, _ = write_args(tmp_path)
    argv[argv.index("products")] = "cases"
    with pytest.raises(SystemExit):
        slurm.main(argv)


def test_short_time_rejected(tmp_path):
    argv, _ = write_args(tmp_path)
    argv[argv.index("10:00:00")] = "00:10:00"
    with pytest.raises(SystemExit):
        slurm.main(argv)


def test_prepare_filters_domains(tmp_path, capsys):
    catalog = tmp_path / "catalog.jsonl"
    rows = [
        {"domain": d, "metadata": {"parent_asin": str(i)}}
        for i, d in enumerate(["books", "home", "books"])
    ]
    catalog.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "books.jsonl"
    slurm.main(
        ["prepare", "--catalog", str(catalog), "--domains", "books", "--out", str(out)]
    )
    assert [
        json.loads(x)["metadata"]["parent_asin"] for x in out.read_text().splitlines()
    ] == ["0", "2"]
    assert json.loads(capsys.readouterr().out)["rows"] == {"books": 2}
