# Research agent workflow

## Start

Open the repository in an agent session and say:

> Execute research/experiments/001-pemf-cd-reproduction/001-pemf-cd-reproduction.md end to end. Clarify unresolved protocol and compute-budget decisions, then follow the experiment workflow through independent review and a final report.

For an idea, ask the main agent to refine it and create a ticket first. For interrupted work, give the same ticket and ask it to resume from recorded state.

The main agent acts as Orchestrator. Researcher interprets sources, Implementer owns code, Reviewer checks independently, and Experiment Runner owns runs and monitoring. Debugging is a shared procedure routed to the relevant specialist. Role definitions live in `.codex/agents/`; procedures live in `.agents/skills/`. Models and permissions inherit the session settings.

Named custom agents require a runtime that loads project TOML definitions. When unavailable, the Orchestrator passes the role instructions to general subagents. A sequential self-check must not be described as independent review.

## Outputs and autonomy

The paper note explains the method and records its implementation specification. The experiment ticket owns scope and status and stays readable for the researcher. `agent.md` beside the ticket holds decisions, progress, reviews, and run links. The final report answers the research question and links reproducible evidence. Follow `research/experiments/README.md` for storage.

Routine evidence-backed implementation decisions can proceed within the agreed protocol. Major scientific/architectural choices and budget changes require user input unless explicitly delegated in the ticket. Valid negative findings are useful completed outcomes.

Agent instructions do not provide a persistent execution service. Before a long run, verify that the chosen execution environment supports the required process lifetime, logging, checkpointing, and supervision. Interrupted sessions resume from durable run state. Report any supervision gap explicitly.

## Configuration references

- [Custom agent configuration](https://learn.chatgpt.com/docs/agent-configuration/subagents)
- [AGENTS.md scope](https://learn.chatgpt.com/docs/agent-configuration/agents-md)
