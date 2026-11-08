---
status: planned
type: infrastructure
---

# Research infrastructure

## Objective

Add supporting infrastructure after iteration 1 of the [repository specification](../../plan.md) works. These tasks do not block the first experiments.

## Scope and acceptance criteria

- [ ] Configure GitHub Actions for Ruff, Pyright, fast unit tests, and lightweight integration tests. CI must not require private data, W&B credentials, GPUs, large downloads, or expensive training.
- [ ] Agree on concise reusable templates for paper notes, research issues, and experiments. Reuse the existing experiment-workflow ticket template where suitable; avoid duplicate formats and unnecessary changes to existing tickets.
- [ ] Create `docs/glossary.md` for concepts whose meanings must remain consistent, such as method, model, experiment, run, reproduction, replication, dataset version, evaluation protocol, and artifact.
- [ ] Create `docs/architecture.md` when the package has enough structure to describe.
- [ ] Create `research/README.md` as a concise overview for the researcher and supervisors: research goals, active issues, ongoing and completed experiments with main findings, open questions, and links to the W&B workspace and reports. Keep time-sensitive status out of global documentation where possible.
- [ ] Add development guides under `docs/guides/` when a procedure is repeated and not covered elsewhere.
- [ ] Add data commands (`just download-data`, `just prepare-data`) and a separate `just evaluate` command when a ticket needs them.
- [ ] Define artifact management and durable storage after decisions D-003 and D-006 in the specification.
- [ ] Create a central comparison view, preferably using native W&B views. Filter by method, dataset, dataset version, protocol, experiment, seed, status, date, and run class; include metrics, configuration, runtime, epochs, commit SHA, run links, checkpoint references, and seed statistics when available. Use validation for model selection and compare only compatible protocols. Add a small aggregation script only if native views are insufficient; do not build a separate dashboard application.
- [ ] Create the W&B Report `RECSYSUP — Research Overview`, linking comparable results, experiments, plots, and research documentation. Distinguish measurements from interpretation; do not fabricate results.
- [ ] Define remote execution automation after the compute environment is selected, if manual execution proves insufficient. Reuse its supported job management and logging facilities; do not build a generic scheduler.

## Existing work

Experiment tickets and the agent workflow already exist. Reuse them; recreating them is not part of this issue.

## References

- [Repository specification](../../plan.md)
- [Experiment 001](../experiments/001-pemf-cd-reproduction/001-pemf-cd-reproduction.md)
- [Agent workflow](../../docs/local/agent-workflow.md)
- [W&B conventions](../../docs/wandb-conventions.md)
- [Existing backlog](backlog.md)
