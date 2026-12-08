"""MiniLM embeddings for the dense-text baseline of the profile-signal analysis.

Embeds (1) every Electronics product (title + features + description) and
(2) every review of the 323 MemoryCD users (title + text), all domains.
Vectors are L2-normalized. Texts are truncated to 128 word pieces.

Usage (from the repository root; sentence-transformers is not a project dependency):

    uv run --with sentence-transformers python \
        research/experiments/015-user-product-profiles/analysis-profile-signal/embed.py \
        --reviews <exp015>/artifacts/clef-case-study-20261208/review-selection/sources/cross_domain_users_sampled.jsonl.gz \
        --products <exp015>/artifacts/memorycd-products-20261207/sources/Electronics.jsonl.gz \
        --out <scratch>/embeddings.npz
"""

import argparse
import gzip
import json
import time

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", required=True)
    ap.add_argument("--products", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # CPU: MPS was ~20x slower here with variable-length batches.
    model = SentenceTransformer(MODEL, device="cpu")
    model.max_seq_length = 128

    item_ids, item_txt = [], []
    with gzip.open(a.products, "rt") as fh:
        for line in fh:
            m = json.loads(line)
            parts = [m.get("title") or "", " ".join(m.get("features") or []),
                     " ".join(m.get("description") or [])]
            item_ids.append(m["parent_asin"])
            item_txt.append(" ".join(p for p in parts if p)[:2000])

    # Review key: user_id, domain, index in the user's list for that domain (as in case ids).
    rev_keys, rev_txt = [], []
    with gzip.open(a.reviews, "rt") as fh:
        for line in fh:
            u = json.loads(line)
            for dom, rows in u["interactions"].items():
                for i, r in enumerate(rows):
                    rev_keys.append(f"{u['user_id']}:{dom}:{i}")
                    rev_txt.append(((r.get("title") or "") + ". " + (r.get("text") or ""))[:2000])

    t = time.time()
    enc = dict(batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    items = model.encode(item_txt, **enc).astype(np.float16)
    print(f"items {len(items)} in {time.time() - t:.0f}s", flush=True)
    t = time.time()
    reviews = model.encode(rev_txt, **enc).astype(np.float16)
    print(f"reviews {len(reviews)} in {time.time() - t:.0f}s", flush=True)
    np.savez(a.out, item_ids=np.array(item_ids), items=items,
             review_keys=np.array(rev_keys), reviews=reviews)


if __name__ == "__main__":
    main()
