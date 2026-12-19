---
slug: run-manifests
status: confirmed   # draft | confirmed
mode: thorough   # thorough | two-part | proof-of-concept
created: 2026-12-19
---

# Dated, reproducible output folders

## What we're building

Every folder this repo writes into `~/franka_data` (recordings, training runs, rollouts,
sysid runs, eval packages) gets a dated name under one predictable root. Each folder gets a
manifest, a small file saying what produced it. A small tool lists runs and reruns one from
its manifest.

## Why — the problem

Today each script picks its own place and its own naming in `~/franka_data`. Some use a
timestamp, some a date, some no date at all, so a second run can overwrite the first. The
sysid scripts write somewhere else entirely (`~/sysid/outputs`). Only the rollouts record
what produced them; recordings, training runs, sysid runs and eval packages do not. A month
later nobody can tell which commit, config or checkpoint made a folder, or redo it.

## What good looks like

- Every run of every output-writing script lands in its own new folder under one root in
  `~/franka_data`, with the date and time in its name. Running it twice never overwrites.
- Every such folder holds a manifest that says: the command that was run, the git commit
  (and whether the code had uncommitted changes), the config files used, the input
  datasets and checkpoints, and the machine.
- One command lists the runs, newest first, and can filter them by kind (recording,
  training, rollout, sysid, eval package).
- The same tool reruns a run from its manifest, warning when something differs from the
  original: the code has moved on, a config changed, or an input dataset or checkpoint is
  missing or changed.
- The tools that read these folders today (rollout summaries, the eval package, the
  training pipeline reusing earlier stages) keep working.

## Not doing

- The shared visualizations that read these manifests: that is a later part of the package.
- Changing what `sysid/multi-fast` (the sim submodule) writes inside itself.
- Changing LeRobot's own `lerobot-record` code.
- Promising a rerun gives identical results: a real-robot run can be repeated, not replayed
  bit for bit.

## Constraints

- The data root lives in `config/` and is read through `franka_config`, like every other
  environment constant.
- The manifest code must stay importable from the SAIL and B-Spline venvs, which do not have
  this repo's packages installed (the existing rollout manifest code is standard-library only
  for this reason).
- No data goes into the repo.
- `sysid/multi-fast` is a submodule and is not edited.
