---
slug: standard-viz
status: draft   # draft | confirmed
mode: thorough
created: 2026-12-19
---

# Standardized visualizations

## What we're building

One shared plotting library that every kind of run uses to show its results. Any rollout,
sim or real, of the base policy, the residual, or any B-Spline or SAIL setting gets the same
page for one episode and the same summary sheet for a whole run or a comparison of runs.
The summaries find runs and their details through the run manifests that every output
folder now carries.

## Why — the problem

Each path grew its own plot script: residual, baselines, sysid, real reach, dataset
coverage and reports, about 9,000 lines across 18 files in `viz/`. They show the same
things (EE paths, gripper, errors, success) in different layouts and with different
inputs, so comparing two methods, or sim against real, means opening differently shaped
pages and sometimes running a different script for each. Fixing a plot means fixing it in
several places.

## What good looks like

- An episode page for a real residual rollout and one for a sim SAIL rollout have the
  same sections in the same order, and the same controls.
- One summary sheet can put the base policy, the residual and every B-Spline or SAIL
  setting trained on one task side by side, sim and real, picked by pointing it at run
  folders (or a task), with no per-method flags.
- The summary says what produced each run (command, commit, checkpoint) by reading its
  manifest.
- The old per-path scripts are gone or reduced to thin entry points over the library;
  every live entry point still works.
- The offline test suite covers the library with no robot.

## Not doing

- Changing what any rollout, training or sysid run records, beyond what the pages need
  to read it.
- Changing the control stack, the policies or the sysid fitting.
- Rewriting CLAUDE.md and the docs (the next part of the restructure).

## Constraints

- Offline: building pages needs no robot, NUC, camera or GPU.
- Runs already on disk in `~/franka_data` stay viewable.
- The sim replay scripts in the multi-fast submodule currently skip their comparison
  pages because of a path bug left by the layout move (the coordinator's note); the plan
  must either fix it or work around it.
