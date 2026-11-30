"""Summarize validation-only screening runs without choosing by test scores."""

import argparse
import json
from pathlib import Path


def main(experiment_dir):
    root = Path(experiment_dir)
    rows = []
    for manifest in (root / "artifacts").glob("*/run.json"):
        record = json.loads(manifest.read_text())
        metrics_file = manifest.parent / "metrics.json"
        metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
        rows.append(
            (
                record["variant"],
                record["seed"],
                record["status"],
                metrics.get("valid/ndcg@10"),
                metrics.get("valid/recall@10"),
            )
        )
    print("variant\tseed\tstatus\tvalid_ndcg10\tvalid_recall10")
    for row in sorted(rows):
        print("\t".join("-" if value is None else str(value) for value in row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    main(parser.parse_args().experiment_dir)
