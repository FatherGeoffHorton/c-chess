---
name: Deferred tasks
description: Low-priority cleanup items to address eventually
type: project
---

- **Rename `max_moves` → `max_plies`** across `ml_vs_sf.py`, `run_sf_training.py`, `run_auto_eval.py`, and configs. The variable counts half-moves (plies) but is named `max_moves`, causing confusion. Also consider aligning the default value with `run_match.py`'s `MAX_PLIES = 400` (auto_eval currently uses 200, which artificially inflates draw count and starves the training replay buffer).
