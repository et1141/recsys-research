"""Write the pilot results of iteration 02 (and the 033 verdicts) into ../../candidates.csv and render candidates.md.

Safe to run again: rows are set, not appended twice.
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TICKET = HERE.parent.parent
IT = "02-scaled-discovery"
ROBUST = ("star_driven", "director_loyalty", "music_prominence", "period_immersion", "nostalgia_attachment", "black_and_white")  # fmt: skip
KEEP_033 = ("grounded_realism", "violence_gore", "franchise_continuity", "vintage_era_style")
DROP_033 = ("disturbing_dread", "irreverent_profanity", "emotional_sentimentality", "ending_optimism")
VERDICT_033 = dict.fromkeys(KEEP_033, "keep") | dict.fromkeys(DROP_033, "drop")
SECTIONS = (
    ("in_production", "In production (EXP-025)"),
    ("pilot_passed", "Passed a Clef-Flash pilot"),
    ("pilot_ready", "Pilot ready"),
    ("backlog_unaudited", "Backlog (found, not yet audited)"),
    ("pilot_pruned", "Pruned after a Clef-Flash pilot"),
    ("deferred", "Deferred"),
    ("rejected", "Rejected"),
)


def read(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def num(value):
    return f"{float(value):.2f}" if value else "NA"


def main():
    rows = read(TICKET / "candidates.csv")
    fields = list(rows[0])
    by_id = {r["canonical_id"]: r for r in rows}
    synthesis = {c["canonical_id"]: c for c in json.loads((HERE / "artifacts/synthesis.json").read_text())["candidates"]}
    pack = {
        f["id"].removeprefix("work_"): f"iterations/{IT}/{p.parent.name}"
        for p in sorted(HERE.glob("features-pack-0*/movies.json"))
        for f in json.loads(p.read_text())["features"]
    }
    for axis in read(HERE / "artifacts/pilot/axes.csv"):
        if axis["role"] != "candidate":
            continue
        cid, slug = axis["canonical_id"], axis["slug"]
        found = synthesis[cid]
        row = by_id.get(cid)
        if row is None:
            row = dict.fromkeys(fields, "")
            row |= {"canonical_id": cid, "first_seen_in": IT, "tier": "niche_boundary"}
            rows.append(row)
            by_id[cid] = row
        seen = [s for s in row["seen_in_iterations"].split(";") if s]
        row["seen_in_iterations"] = ";".join(dict.fromkeys([*seen, IT]))
        row["name"] = found["name"]
        passed = axis["decision"] == "selected"
        row["status"] = "pilot_passed" if passed else "pilot_pruned"
        # Rows of iteration 01 keep their audit record and pack; the v2 question lives in this iteration.
        if row["last_audited_in"] != "01-method-c-plus":
            row["last_audited_in"] = IT
        if not row["pilot_pack"]:
            row["pilot_pack"], row["jev_slug"] = pack[slug], slug
        metrics = (
            f"pilot 02: work_cov={num(axis['work_coverage'])}; pref_cov={num(axis['preference_coverage'])}; "
            f"item_icc_work={num(axis['work_item_icc'])}; user_icc_adj_pref={num(axis['preference_viewer_icc'])} "
            f"(lower {num(axis['preference_viewer_icc_lo'])}); max_abs_r={num(axis['max_abs_r_accepted'])}"
        )
        row["key_metrics"] = "; ".join([m for m in [row["key_metrics"].split("; pilot 02:")[0]] if m and not m.startswith("pilot 02")] + [metrics])
        if passed:
            row["decision_note"] = (
                "Passes the gates at certainty 0.5 and 0.8" if slug in ROBUST
                else "Passes the gates only at certainty 0.5; most sampled preference answers have no support in the text"
            )  # fmt: skip
        else:
            row["decision_note"] = f"Gate failed: {axis['reason']}"
    for row in rows:
        verdict = VERDICT_033.get(row["jev_slug"])
        if verdict:
            row["status"] = "pilot_passed" if verdict == "keep" else "pilot_pruned"
            row["decision_note"] = f"033 pilot: {verdict}. " + row["decision_note"].split(f"033 pilot: {verdict}. ")[-1]
    with (TICKET / "candidates.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Movies feature candidate registry", "",
        ("**TL;DR.** One place for every known Amazon Movies & TV feature candidate, its status, and the iteration that found or "
        "tested it. Source of truth: [candidates.csv](candidates.csv). Read it before a new iteration and update it afterwards "
        "([how](iterations/README.md))."), "",
        ("Status: `backlog_unaudited` -> `pilot_ready` -> `pilot_passed` / `pilot_pruned`; side exits `deferred` (weak, may be "
        "tested again) and `rejected` (redundant, quality proxy or noise). `in_production` = already extracted in EXP-025."),
    ]  # fmt: skip
    for status, title in SECTIONS:
        part = [r for r in rows if r["status"] == status]
        if not part:
            continue
        lines += ["", f"## {title} ({len(part)})", "", "| Candidate | Name | First seen | Pack | Key metrics | Note |", "|---|---|---|---|---|---|"]
        for r in part:
            cells = [f"`{r['canonical_id']}`", r["name"], r["first_seen_in"],
                     f"[pack]({r['pilot_pack']})" if r["pilot_pack"] else "", r["key_metrics"], r["decision_note"]]  # fmt: skip
            lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    (TICKET / "candidates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = {s: sum(r["status"] == s for r in rows) for s, _ in SECTIONS}
    print(counts, len(rows))


if __name__ == "__main__":
    main()
