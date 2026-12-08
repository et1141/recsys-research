"""Cut case20 cases.results.jsonl to {case_id, p: {question: {option: prob}}} rows.

Run on a lab host: python3 slim_case20.py cases.results.jsonl out.jsonl && gzip out.jsonl
"""

import json
import sys

src, dst = sys.argv[1], sys.argv[2]
with open(src) as f, open(dst, "w") as o:
    for line in f:
        try:
            d = json.loads(line)
        except Exception:
            continue  # possibly a partial last line
        a = d["response"]["answers"]
        o.write(json.dumps({"case_id": d["case_id"], "p": {k: v["probabilities"] for k, v in a.items()}}) + "\n")
