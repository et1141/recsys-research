"""Check one discovery output: python3 check_output.py c0_open_01"""

import json
import re
import sys
from pathlib import Path

ART = Path(__file__).resolve().parent / "artifacts"
UNIT = {"c0": ("reviews", "review_id"), "c1": ("pairs", "pair_id"), "c2": ("dossiers", "dossier_id"), "c3": ("pairs", "twin_pair_id")}
QUOTES = {"c0": ["short_quote"], "c1": ["low_quote", "high_quote"], "c2": ["quotes"], "c3": ["low_quote", "high_quote"]}
FLAGS = {"c0": [], "c1": ["agreed_work_property_diff_taste"], "c2": ["explains_both_like_and_dislike"], "c3": ["splits_similar_viewers_by_taste"]}
KINDS = {"horizontal_taste", "user_evaluative_lens", "reviewer_habit", "vertical_quality", "edition_delivery_noise"}


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def check(stem):
    stream = stem[:2]
    key, uid = UNIT[stream]
    units = {u[uid]: u for u in json.loads((ART / "batches" / f"{stem}.json").read_text())[key]}
    out = json.loads((ART / "outputs" / f"{stem}.json").read_text())
    errors = []
    if out.get("n_units_read") != len(units):
        errors.append(f"n_units_read should be {len(units)}")
    for i, m in enumerate(out["mentions"]):
        if m.get(uid) not in units:
            errors.append(f"{i}: unknown {uid} {m.get(uid)}")
            continue
        source = norm(json.dumps(units[m[uid]], ensure_ascii=False).replace("\\n", " ").replace('\\"', " "))
        for field in ("name", "low_pole", "high_pole"):
            if not str(m.get(field, "")).strip():
                errors.append(f"{i}: empty {field}")
        if m.get("kind") not in KINDS:
            errors.append(f"{i}: bad kind {m.get('kind')}")
        if m.get("evidence_level") not in {"explicit_preference", "evaluative_reaction"}:
            errors.append(f"{i}: bad evidence_level")
        for flag in FLAGS[stream]:
            if not isinstance(m.get(flag), bool):
                errors.append(f"{i}: {flag} must be true or false")
        if stream == "c2" and not isinstance(m.get("n_films_evidenced"), int):
            errors.append(f"{i}: n_films_evidenced must be an integer")
        for field in QUOTES[stream]:
            value = m.get(field) or ""
            for q in value if isinstance(value, list) else [value]:
                parts = [norm(p) for p in re.split(r"\.\.\.|…|\[\.*\]", re.sub(r"^\[film \d+\]", "", q))]
                if not any(parts) or any(p not in source for p in parts):
                    errors.append(f"{i}: quote not verbatim: {q!r}")
    return len(out["mentions"]), errors


if __name__ == "__main__":
    bad = False
    for stem in sys.argv[1:]:
        n, errors = check(stem)
        bad |= bool(errors)
        print(stem, n, "mentions", "OK" if not errors else f"{len(errors)} errors")
        print("\n".join(errors))
    sys.exit(bad)
