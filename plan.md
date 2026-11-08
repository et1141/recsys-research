# RECSYSUP — Repository Specification

**Version:** 0.2  
**Purpose:** Research infrastructure for recommender systems  
**Primary user:** Individual researcher preparing a master's thesis

### Implementation scope

This specification is implemented in two iterations (Section 9):

1. **Iteration 1:** the minimal repository infrastructure needed for development runs of [experiment 001](research/experiments/001-pemf-cd-reproduction/001-pemf-cd-reproduction.md). It does not require a W&B account or remote compute.
2. **Iteration 2:** official runs, online W&B tracking, and the compute environment.

Reuse the existing experiment tickets, agent roles, skills, and workflow. Do not recreate them.

Other infrastructure is deferred to [research issue 001](research/issues/001-research-infrastructure.md). It is not required by either iteration.

---

## 1. Project goals

RECSYSUP is a Python project for research on recommender systems.

The project must support:

1. Studying and documenting research papers.
2. Implementing and comparing recommendation methods.
3. Preparing and versioning datasets.
4. Designing and executing reproducible experiments.
5. Tracking experiments and results using Weights & Biases (W&B).
6. Documenting research questions, hypotheses, findings, and decisions.
7. Building a traceable research history that can support a master's thesis.
8. Working effectively with coding agents.
9. Staying easy to maintain over time.

### Core principles

- **Scientific correctness first.** A working implementation is not necessarily a faithful implementation.
- **Keep it simple.** Prefer readable, direct code over unnecessary abstractions.
- **Reuse before implementing.** Use existing libraries when they meet the scientific and technical requirements.
- **Reproducibility by design.** Official results must be traceable to code, configuration, data, and evaluation protocol.
- **Research-driven architecture.** Design software around actual research needs, not hypothetical future requirements.
- **Document decisions.** Important architectural and scientific choices must have a short written rationale.
- **Avoid premature infrastructure.** Do not build tools or systems without a clear use case.

The project is research software, not a general-purpose recommender systems framework or production serving platform.

## 2. Technology and project structure

### 2.1. Initial technology stack

| Component | Choice |
|---|---|
| Language | Python (pinned version compatible with numba, for example 3.12) |
| Package and dependency management | uv |
| Task runner | just |
| Formatting and linting | Ruff |
| Static type checking | Pyright (basic mode) |
| Testing | pytest |
| Git hooks | pre-commit |
| Configuration | TOML read with stdlib `tomllib`, validated with dataclasses |
| Experiment tracking | W&B |
| Documentation | Markdown |
| Version control | Git |

Pin dependencies and commit `uv.lock`.

Avoid adding libraries until there is a concrete need.

Commands must work on Windows (local workstation) and Linux (likely remote compute). Set `windows-shell` in the `justfile`.

### 2.2. Package structure

Use a single Python package:

- Project/distribution name: `RECSYSUP`
- Python import name: `recsysup`
- Source layout: `src/recsysup/`

Do not create a monorepo or multiple workspace packages at this stage.

The package may be split later if there are clear technical reasons, such as incompatible dependency stacks, independently reusable components, or excessive coupling.

Document this decision in `docs/decisions/0001-single-package.md`.

### 2.3. Repository layout

```text
RECSYSUP/
├── README.md
├── pyproject.toml
├── uv.lock
├── justfile
├── .gitignore
├── .pre-commit-config.yaml
│
├── src/
│   └── recsysup/
│       ├── __init__.py
│       ├── cli.py
│       ├── models/
│       ├── data/
│       ├── training/
│       ├── evaluation/
│       └── tracking/
│
├── configs/
│   └── experiments/
│
├── research/
│   ├── papers/
│   ├── issues/
│   └── experiments/
│       └── <NNN-slug>/
│           ├── <NNN-slug>.md
│           └── artifacts/   # Gitignored run outputs
│
├── docs/
│   ├── decisions/
│   ├── local/
│   └── wandb-conventions.md
│
├── tests/
│   ├── unit/
│   └── integration/
│
├── data/           # Gitignored dataset files
└── references/     # Gitignored external source material
```

Create directories only when needed. Use placeholder files where Git must preserve an empty directory.

Do not create empty Python modules merely to populate the structure.

### 2.4. Directory responsibilities

**`src/recsysup/`**

Contains the project's Python implementation.

Methods belong under `models/<method>/`. Start with simple modules; create additional layers only when necessary.

Shared code belongs in `data/`, `training/`, `evaluation/`, or `tracking/`, according to responsibility.

Do not introduce a complex model registry, plugin architecture, or universal base class without evidence that it is needed.

**`configs/`**

Contains version-controlled, human-readable configurations. Start with complete experiment configurations under `configs/experiments/`. Add separate reusable model or dataset settings only when several experiments share them.

**`research/`**

Contains scientific knowledge and the research process. It should remain understandable without reading the implementation.

**`docs/`**

Contains software documentation, development guides, conventions, and architectural decisions.

**`references/`**

Contains local PDFs, supplementary material, and copies of authors' repositories.

This directory is ignored by Git. Agents should treat reference material as read-only unless explicitly instructed otherwise.

**`data/`**

Contains downloaded and processed datasets. Data files are ignored by Git.

**Run outputs**

Store run outputs under `research/experiments/<NNN-slug>/artifacts/<run-id>/`, as defined in [docs/wandb-conventions.md](docs/wandb-conventions.md). Do not create run directories in the repository root.

Important artifacts must also be stored in durable, versioned storage when needed for long-term reproducibility.

---

## 3. Research documentation

Research documentation must be concise, factual, and useful when preparing the master's thesis.

Prefer plain English and short sentences. Apply ASD-STE100 writing principles where practical.

Avoid boilerplate and unnecessary sections.

### 3.1. Papers

Location:

`research/papers/<paper-id>.md`

The `paper-to-spec` skill creates and updates these notes. A reusable template is deferred.

Required content:

- **Reference:** Title, authors, year, publication link, code repository.
- **Problem:** What problem does the paper address?
- **Core idea:** What is the proposed contribution?
- **Method:** Architecture, equations, losses, and training procedure.
- **Data and evaluation:** Datasets, preprocessing, protocols, and metrics.
- **Implementation specification:** Details required to implement the method.
- **Ambiguities:** Missing details and conflicting information.
- **Notes:** Limitations, observations, and possible research directions.

A paper note is both a readable explanation and a technical specification.

Distinguish explicitly between:

- Claims supported by the paper.
- Implementation details found in the authors' code.
- Interpretations or assumptions made by the researcher.

Do not silently resolve contradictions between the paper and its reference implementation.

### 3.2. Research issues

Location:

`research/issues/<NNN>-<slug>.md`

Research issues describe tasks, problems, questions, or investigations. Record `status` and `type` in the front matter.

Recommended content:

- Title
- Status
- Type
- Objective or question
- Context
- Acceptance criteria
- Relevant links
- Outcome

Suggested types: `implementation`, `research`, `bug`, `investigation`, `infrastructure`.

Suggested statuses: `planned`, `in_progress`, `blocked`, `completed`, `cancelled`.

Do not require every issue to contain a hypothesis.

Keep issues focused. Prefer one clear objective per issue.

### 3.3. Research experiments

Follow [research/experiments/README.md](research/experiments/README.md). Each experiment has a folder `research/experiments/<NNN-slug>/` with a short ticket file `<NNN-slug>.md` for the researcher, a tracked `agent.md` for agent working state, and an optional `report.md`. Ticket status values and required ticket content are defined in `.agents/skills/experiment-workflow/SKILL.md`.

An experiment is a scientific investigation, not an individual training run. One experiment may produce many W&B runs. One method may participate in many experiments.

A completed experiment must state its conclusion or explain why the evidence was inconclusive.

Do not create artificial experiments merely to test the infrastructure. Unit tests and integration tests belong under `tests/`.

### 3.4. Architectural decisions

Location:

`docs/decisions/`

Use lightweight Architecture Decision Records (ADRs).

Each record contains:

- Context
- Decision
- Alternatives considered
- Consequences
- Status

Create an ADR only for decisions with significant or lasting consequences.

Iteration 1 ADRs:

- `0001-single-package.md`
- `0002-training-stack.md` (Section 11)

Write additional ADRs when the relevant decision has actually been made. Do not invent decisions to fill the directory.

A changelog is not required. Git history, ADRs, and research issues already record different kinds of project changes.

---

## 4. Engineering principles

### 4.1. Simplicity

Follow these rules:

- Prefer straightforward implementations.
- Avoid unnecessary abstraction layers.
- Avoid speculative generalization.
- Keep functions and interfaces understandable.
- Minimize hidden state and implicit behavior.
- Prefer explicit configuration over magic defaults.
- Reuse reliable libraries where appropriate.
- Make changes focused and reviewable.

### 4.2. Existing scientific libraries

Do not reimplement mature, suitable functionality without a clear reason.

However, using an existing library is not automatically scientifically correct.

Evaluate compatibility with:

- Planned recommendation methods.
- Required training procedures.
- Dataset formats and preprocessing.
- Evaluation protocols and metric definitions.
- Expected experimental modifications.
- Dependency and maintenance constraints.

Record the decision and its rationale in an ADR. For experiment 001, see Section 11.

### 4.3. Scientific fidelity

Implementation must preserve the scientific meaning of the method.

Pay particular attention to:

- Mathematical definitions.
- Loss functions and regularization.
- Initialization.
- Sampling strategies.
- Data splitting.
- Sequential masking.
- Graph construction and normalization.
- Candidate ranking.
- Full-ranking versus sampled evaluation.
- Exclusion of previously interacted items.
- Hyperparameter selection.
- Statistical variation across seeds.

Do not silently replace paper-specific behavior with a generic framework default.

### 4.4. Testing

Use pytest.

Prioritize tests for actual implemented behavior:

- Loss calculations.
- Tensor dimensions and masking.
- Metric correctness.
- Data transformations.
- Data leakage prevention.
- Sampling.
- Configuration validation.
- Checkpoint loading.
- Integration between existing components.

Use small, deterministic fixtures and synthetic inputs when appropriate for tests.

These are software correctness tests, not research experiments. Do not publish their outputs as scientific results.

Do not create a fake training experiment solely to demonstrate the repository.

---

## 5. Dataset management

### 5.1. Dataset lifecycle

Support a clear workflow:

1. Obtain original data.
2. Preserve raw data.
3. Apply explicit preprocessing.
4. Generate a named processed dataset version.
5. Record metadata needed to reproduce the transformation.
6. Use the processed version in experiments.

In iteration 1, obtain data manually. Document the source and download steps in the experiment ticket. Some sources (for example, the TripAdvisor dataset on ResearchGate) cannot be downloaded automatically.

### 5.2. Dataset manifests

Each processed dataset version has a small tracked manifest describing:

- Dataset name and source.
- Source version or checksum.
- Preprocessing configuration.
- Filtering rules.
- Splitting strategy.
- Random seed where applicable.
- Preprocessing code version.
- Output checksums.
- Relevant evaluation assumptions.

Processed dataset versions must not be silently overwritten.

Do not store datasets in Git. The durable storage mechanism (D-003) is decided in iteration 2.

### 5.3. Evaluation protocols

Evaluation protocols must be explicit and identifiable.

Two results must not be compared as equivalent if their data splitting, candidate sets, masking, or metric calculations differ.

Protocol identifiers and versions must be recorded with every run.

Do not select the best configuration using test-set performance. Choose configurations according to the declared validation procedure. Report test-set results only after model selection.

---

## 6. Training and CLI

### 6.1. Interface

Use `just` as the simple user-facing command interface. Implement the underlying operations in Python and expose them through the project CLI.

Iteration 1 commands:

```bash
just setup
just check
just test
just train-config <config-path> [--mode development|official] [--wandb disabled|offline|online]
```

Deferred commands, added only when a ticket needs them:

```bash
just download-data <dataset>
just prepare-data <dataset> <version>
just evaluate <run-id>
```

Do not introduce multiple competing command systems.

### 6.2. Training configuration

A run uses a fully resolved configuration.

It must specify or record:

- Model and model parameters.
- Dataset and version.
- Evaluation protocol.
- Training settings.
- Optimizer and scheduler, where applicable.
- Random seed.
- Experiment identifier.
- Output and tracking settings.

Resolve defaults before training. Persist the resolved configuration and its hash with the run.

Do not rely on undocumented defaults.

### 6.3. Run outputs

Each run writes to `research/experiments/<NNN-slug>/artifacts/<run-id>/`:

- Resolved configuration and its hash.
- Metrics as JSON.
- Environment versions (Python, core libraries, device).
- Git commit SHA and a dirty-tree flag.
- The exact command.
- Start and end timestamps and the exit status.

### 6.4. Official versus development runs

**Development** (iteration 1)

- Can run with uncommitted changes.
- Is clearly marked as development.
- Must not enter official comparisons.
- May use reduced tracking requirements.

**Official** (iteration 2)

- Requires a clean Git working tree.
- Uses a recorded commit SHA.
- Requires valid configuration and dataset provenance.
- Logs required metadata to W&B.
- Is eligible for official research comparisons.

The official mode must reject modified, staged, or untracked non-ignored files.

Do not automatically commit changes to bypass this requirement.

If W&B tracking or required provenance recording fails, do not mark the execution as an official completed run.

In iteration 1, `--mode official` must fail with a clear message.

---

## 7. W&B experiment tracking

[docs/wandb-conventions.md](docs/wandb-conventions.md) is the single source of truth for project and run naming, required config fields, tags, tracking modes, provenance, resume and retry, failure retention, cleanup, and comparisons. Do not duplicate these rules here.

Iteration 1 requirements:

- Set the W&B mode per invocation (`--wandb`), never through global settings.
- Tests default to `disabled` and must work without credentials or network.
- Development runs may use `disabled` or `offline`. A W&B account is not required.

Iteration 2 adds `online` tracking, synchronization of selected offline runs, and the official-run gate.

A Git commit alone is not sufficient for reproducibility. An official run must be traceable to source code, locked dependencies, configuration, dataset version, evaluation protocol, random seed, and relevant environment details. Do not promise bit-for-bit reproducibility across different hardware and software environments.

---

## 8. Agent instructions and automation

### 8.1. Existing agent workflow

Follow `AGENTS.md`, `.agents/AGENTS.md`, and `docs/local/agent-workflow.md`.
Use the existing roles in `.codex/agents/` and procedures in `.agents/skills/`.
Do not recreate the agent workflow or experiment tickets as part of repository setup.

### 8.2. Ownership boundary

This specification covers repository tooling and shared run plumbing: package setup, CLI, configuration loading, run output and provenance recording, W&B mode handling, and shared rating-prediction metrics.

Method and data code is out of scope for the agent that executes this specification. The MF and PEMF models, data preprocessing, data split, and evaluation protocol are implemented through the experiment 001 ticket with `.agents/skills/experiment-workflow/SKILL.md`, including independent review before training.

### 8.3. Major decisions

Do not silently make important architectural decisions when user requirements are insufficient.

For consequential choices:

1. Identify the decision.
2. Identify relevant constraints and missing information.
3. Compare practical alternatives.
4. Ask the user targeted questions if the answer materially affects the design.
5. Record the decision and rationale.
6. Implement the selected approach.

Examples include dataset storage, evaluation framework design, major dependency choices, splitting the package, and replacing existing infrastructure.

Routine, reversible implementation details do not require user approval.

---

## 9. Implementation iterations

### Iteration 1 — Development runs of experiment 001

**Step 0 — Git baseline**

- Unstage the staged-then-deleted file `research/experiments/RES-001-pemf-cd-baseline-ablations.md`.
- Extend `.gitignore` with `data/`, `.venv/`, and `wandb/`. Keep the existing `research/experiments/*/artifacts/` entry.
- Make the first commit of the existing repository content.

**Step 1 — Repository foundation**

- `pyproject.toml`, uv, and `uv.lock` with a pinned Python version.
- Ruff, Pyright (basic mode), pytest, pre-commit.
- `justfile` with `windows-shell` set.
- `README.md` with setup instructions and the repository structure.
- ADR `0001-single-package.md`.
- A minimal, real CLI entry point.

**Step 2 — Run plumbing**

- `just train-config` loads a TOML configuration, validates it, and resolves defaults.
- Run outputs and provenance as defined in Section 6.3.
- W&B mode handling as defined in Section 7.
- `--mode official` is rejected.
- ADR `0002-training-stack.md` (Section 11).
- Tests for configuration validation, configuration hashing, and run output writing. Use a tiny synthetic fixture, not a research experiment.
- Shared rating-prediction metrics in `src/recsysup/evaluation/`: standard global RMSE and MAE computed from explicit arrays of true ratings and predictions. Do not clip predictions silently. Reject empty input and non-finite values with a clear error. Test against hand-computed values. All experiments use this module so that their metrics stay comparable.
- `protocol_id` and `protocol_version` are required configuration fields and are written to run outputs. The protocol content (split, filtering, cold-start handling, validation) is defined later by the experiment 001 ticket.
- Independent review of the metrics module before experiment 001 uses it.

**Step 3 — Hand off to experiment 001**

Start experiment 001 through its ticket (Section 8.2). The ticket owns the model, data, evaluation protocol, and compute decisions.

### Iteration 2 — Official runs and compute

Start after W&B and the compute environment are configured.

- Official-run gate (Section 6.4).
- W&B `online` mode and synchronization of selected offline runs.
- Decisions D-003, D-005, and D-006 (Section 11).

### Deferred

Glossary, architecture documentation, research overview, guides, runs workspace, artifact management, CI, and templates are tracked in [research issue 001](research/issues/001-research-infrastructure.md).

---

## 10. Acceptance criteria

### Iteration 1

- `uv sync`, `just check`, and `just test` pass on Windows.
- The package imports correctly, and the CLI displays its available commands.
- Dependency versions are locked.
- `just train-config <config> --mode development --wandb disabled` runs end to end on a tiny synthetic fixture. It writes the resolved configuration, metrics, and provenance to the experiment artifacts folder.
- `--mode official` fails with a clear message. No run can claim official status.
- ADRs 0001 and 0002 exist.
- README explains setup and the repository structure.

### Iteration 2

- Official runs reject dirty Git states.
- Official W&B runs record the provenance required by `docs/wandb-conventions.md`.
- Comparable runs can be filtered and inspected in W&B.

### Quality

- No unnecessary framework abstractions.
- No fabricated scientific results.
- No artificial research experiments.
- No placeholder features presented as working.
- No important architectural choices made without adequate requirements.
- No claim of successful verification without executed checks.

---

## 11. Decisions

### Closed for experiment 001

| ID | Decision | Rationale |
|---|---|---|
| D-001 | Training stack: maintained port of the reference PEMF code (numpy, scipy, numba) in `src/recsysup/models/pemf/` | The reference implementation is a numpy rating-prediction model that runs on CPU. |
| D-002 | No RecBole for experiment 001 | Experiment 001 measures rating prediction (RMSE, MAE). RecBole defaults target ranking. Reconsider for later ranking experiments. |
| D-004 | Configuration: TOML with stdlib `tomllib` and dataclass validation | No new dependency. Sufficient for single-run configurations without sweeps. |

Record D-001 and D-002 in `docs/decisions/0002-training-stack.md`. These decisions apply to experiment 001 only.

### Open (iteration 2)

| ID | Decision | Information needed |
|---|---|---|
| D-003 | Dataset storage | Dataset sizes, environment, machine and storage constraints |
| D-005 | Experiment execution | Local workstation, remote GPU, cluster, or mixed setup |
| D-006 | W&B artifact retention | Storage budget, checkpoint size, reproduction needs |

Resolve these decisions when they are needed. Do not invent requirements to resolve them early.

---

## 12. Definition of done

Iteration 1 is complete when:

1. The project can be installed and checked with the documented commands.
2. Its directory structure and conventions are consistent with existing repository documents.
3. A development run of a synthetic configuration produces traceable outputs.
4. Experiment 001 can start through its ticket.

Infrastructure must serve the research, not become the research project itself.
