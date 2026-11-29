"""Build the fixed mixed-feature graph for experiment 011."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from recsysup.data.mixed_profiles import build_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shuffle-seed", type=int)
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args()
    profiles = np.load(args.profiles, allow_pickle=False)
    graph, diagnostics = build_graph(
        profiles["users"],
        profiles["probabilities"],
        json.loads(args.metadata.read_text()),
        block_size=args.block_size,
        shuffle_seed=args.shuffle_seed,
    )
    diagnostics["inputs_sha256"] = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (args.profiles, args.metadata)
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, **graph)
    args.output.with_suffix(".diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
