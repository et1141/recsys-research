# Papers

Standalone literature database backed by Obsidian Properties and [papers.base](papers.base).

## Citekey pattern

Use lowercase ASCII with a 4-digit year and no hyphens or spaces:

```text
<first_author_surname><YYYY><short>
```

`<short>` is the method acronym (preferred) or the first meaningful title word, e.g. `zhao2020catn`, `ma2011recommender`, `wang2024rehcl`, `acharyya2025pemfcd`. Use the same citekey for the folder, note filename, `citekey` property, and future BibTeX entries.

## Folder layout

Each paper has its own folder:

```text
papers/
  <citekey>/
    <citekey>.md          # Paper note (tracked in Git)
    local/                # Ignored by Git (**/local/)
      <citekey>.pdf       # Local PDF(s), slides, or supplements
```

- Keep cloned reference code outside the vault in repo-root `references/`.
- Put external extras (talks, blog posts, slides URLs) under `## Resources` in the note body.

## Adding a paper

1. Create `papers/<citekey>/<citekey>.md`.
2. Insert the `paper` template (`templates/paper.md`) — `citekey` and heading fill automatically from the filename.
3. Fill `title`, `authors` (YAML list), `year` (integer), `venue`, `doi`, `url`, `code`, `aliases` (e.g. method acronym), and `tags`.
4. Save local PDFs in `papers/<citekey>/local/<citekey>.pdf` and link them in `local_files` as `["[[<citekey>.pdf]]"]`.

## Citing in notes

Cite any paper from experiments or meeting notes using `[[<citekey>]]` or an alias such as `[[CATN]]`.

## Status values

- `unread` — Metadata/PDF saved, not read yet.
- `skimmed` — Checked abstract, figures, and main idea; short TL;DR ready.
- `read` — Read thoroughly; method, results, and research relevance documented.
- `audited` — Deep scientific check of math, evaluation protocol, leakage, and/or reference code.
- `implemented` — Method built or adapted in our experiments (link in `experiments`).
