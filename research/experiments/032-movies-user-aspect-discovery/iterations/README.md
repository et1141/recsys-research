# Aspect-discovery iterations

**TL;DR.** One folder per discovery run: `NN-<slug>/`. Candidates live in one place, [../candidates.csv](../candidates.csv) ([readable view](../candidates.md)). Iterations add to it.

| Iteration | Method | Status | Report |
|---|---|---|---|
| [01-method-c-plus](01-method-c-plus/agent.md) | LLM extraction in 4 streams (single, same film, same user, CF twins), MiniLM clustering, blind audit | done, review `PASS WITH MINOR NOTES` | [report](01-method-c-plus/report.md) |
| [02-scaled-discovery](02-scaled-discovery/agent.md) | Same method, 1,762 new reviews, 38 candidates, Clef-Flash pilot on 7,002 reviews | done; 15 axes pass the gates, 6 also at certainty 0.8 | [report](02-scaled-discovery/report.md) |

## Start a new iteration

1. Read [../candidates.csv](../candidates.csv). Do not rediscover `rejected` or `in_production` axes. Consider auditing `backlog_unaudited` candidates first.
2. Create `NN-<slug>/`. Copy the scripts of the closest earlier iteration, and change the seed and sampling. The scripts use `Path(__file__)`, so they run from any location.
3. Keep the rules of iteration 01: reviews before 2012-01-01, discovery (`D`) and audit (`H`) disjoint in users and items, blind audit, no target examples in discovery prompts, protocol pre-registered before the audit.
4. Keep run state in `NN-<slug>/agent.md` and results in `NN-<slug>/report.md`.

## Update the registry after an iteration

1. Add new candidates as `backlog_unaudited`, or `pilot_ready` if packaged.
2. For existing candidates, append the iteration to `seen_in_iterations` (`;`-separated), and set `last_audited_in`, `key_metrics`, `decision_note`.
3. Change `status` only with evidence. Record it in `decision_note`, for example `pilot_passed` after a Clef-Flash pilot.
4. Regenerate [../candidates.md](../candidates.md) from the CSV. Add a row to the table above and in [../agent.md](../agent.md). `test_exp032.py` checks the registry against iteration 01.
