"""ASIN -> title table (titles.parquet) for the reviewed items, from the public Amazon metadata.

Usage: python -I titles.py META_MOVIES_2018 META_BOOKS_2018 META_MOVIES_2014   (three .json.gz files)
2018: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/
2014: https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/
"""

import ast
import gzip
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

OUT = Path("/Users/adrianwalczak/Files/recsys-research/data/local/exp025-coldstart")


def read(path, want, parse, asin):
    found = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            m = asin.search(line)
            if m and m.group(1) in want and m.group(1) not in found:
                title = parse(line).get("title") or ""
                if title and "<" not in title and len(title) < 300:
                    found[m.group(1)] = re.sub(
                        r"\s+", " ", html.unescape(title)
                    ).strip()
    return found


def main():
    movies18, books18, movies14 = sys.argv[1:4]
    items = pd.read_parquet(
        OUT / "reviews.parquet", columns=["domain", "item"]
    ).drop_duplicates()
    want = {d: set(g["item"]) for d, g in items.groupby("domain")}
    new, old = re.compile(r'"asin": "(\w+)"'), re.compile(r"^\{'asin': '(\w+)'")
    titles = {
        "books": read(books18, want["books"], json.loads, new),
        "movies": read(movies18, want["movies"], json.loads, new),
    }
    titles["movies"] = {
        **read(movies14, want["movies"], ast.literal_eval, old),
        **titles["movies"],
    }
    for d, t in titles.items():
        print(d, len(t), "of", len(want[d]))
    rows = [(d, a, t) for d, ts in titles.items() for a, t in ts.items()]
    pd.DataFrame(rows, columns=["domain", "item", "title"]).to_parquet(
        OUT / "titles.parquet", index=False
    )


if __name__ == "__main__":
    main()
