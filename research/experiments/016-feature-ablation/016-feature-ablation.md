---
status: analyzing
---

# 016 — Extracted-feature profiles for MF: value and feature ablation

TL;DR: Do user profiles built from LLM-extracted review features improve MF through
the neighbour penalty, beyond shuffled profiles, and which features carry the signal?

## Steps

- Data: Amazon Instruments 2018, split `instruments-2018-l2o-v1` (5-core,
  leave-last-two). Profiles use TRAIN reviews only.
- Features: Clef-Flash extractions already in the central store.
  `mixed18` (18 score/choice features) and `noul30` (30 NOUL features).
- Phase 1 (`spec.toml`), MF only, protocol as in 013:
  - controls: MF without a profile; shuffled `f18` and `n30` profiles;
    MiniLM text profile (reference from 013);
  - all features: `f18`, `n30`;
  - groups of `mixed18`: values (5), review style (4), demographics and
    lifestyle (8), technical expertise (1).
- Phase 2 (after phase 1): greedy forward selection of single features,
  VALID only, several seeds per step; a feature joins only if its gain exceeds the
  seed spread. Runs only if phase 1 shows a content-specific gain.
- Metrics: NDCG, Recall, Hit, MRR at 5/10/20; selection on VALID NDCG@10;
  TEST once in stage 2.

## Done when

- Phase 1 stage 1 and stage 2 runs are done (W&B group `016-feature-ablation`).
- Report: per variant, TEST NDCG@10 vs baseline and vs its shuffle control,
  with figures made locally.
- Phase 2 is run or explicitly dropped with the reason.

## References

- [013 report](../013-unified-rerun/report.md): same split, grid and controls with
  MiniLM profiles.
- [ISS-003](../../issues/ISS-003-feature-extraction/ISS-003.md): extraction and
  feature quality.

## Result (phase 1)

See [report](report.md). Full feature sets beat their shuffle controls on TEST NDCG@10
(30 NOUL +7.8%, 18 score/choice +5.1%), about half of the MiniLM gain. Single feature
groups are not separable from the control. Phase 2 awaits the researcher's decision.
