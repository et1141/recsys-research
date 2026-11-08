---
name: paper-to-spec
description: Read a research paper and reference implementation to produce a human-readable explanation and a source-backed implementation specification, or resolve a scientific ambiguity during an experiment.
---

# Paper to specification

Read the paper, supplement, relevant reference code, and experiment ticket. Use the available PDF reader/extractor; inspect equations and figures visually when extraction is ambiguous. Keep missing or inaccessible evidence explicit.

Create or update one canonical note under `research/papers/`, linked from the ticket. Use this order (sections):

```md
# TL;DR 
key thought from the paper; question, mechanism, required inputs, and main limitations.
# Explanation
intuition and data flow; a compact Mermaid diagram when useful. Define symbols before relying on them.
# Implementation specification 
equation/section references, tensor shapes, objective terms and scaling, sampling, initialization, update algorithm, preprocessing, training, inference, and evaluation. Label each decision as paper evidence, reference-code behavior, or our assumption. Document disagreements rather than merging them silently.
# Implementation audit
if source code for the paper exists, map equations/protocol requirements to code locations and verification evidence. Mark unchecked items as such
# Open questions checkboxes; 
close with a short answer, source/reason, date, and impact. Keep resolved questions as a concise decision record.
```

Prioritize the requested experiment over unrelated paper details. For rating prediction, verify rating scales, RMSE/MAE aggregation, and target-domain protocol. For ranking, verify candidates, negatives, masking, and metric definitions. Check whether review text, similarity construction, or cross-domain mappings expose held-out information.

When consulted during implementation, return a bounded recommendation and alternatives with evidence. Resolve routine interpretation within the agreed protocol; escalate material protocol changes through the Orchestrator. Do not invent paper results or infer fidelity from successful execution.
