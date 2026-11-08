---
status: draft
---

# Replace personality prediction with user similarity from review embeddings

Replace personality prediction with user similarity based on review embeddings from a newer text encoder.

- Model: BPR-MF with the user similarity penalty from [001](../001-pemf-cd-reproduction/001-pemf-cd-reproduction.md). Control: the same model with a shuffled similarity matrix.
- User profile: mean embedding of the user's training-split Amazon reviews, from a pretrained encoder (no fine-tuning).
- Depends on the shared base from 001 (data, [evaluation protocol](../../eval_protocol.md), baselines).
- When poor results: try other encoders. 