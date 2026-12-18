---
slug: directory-layout
status: confirmed   # draft | confirmed
mode: thorough   # thorough | two-part | proof-of-concept
created: 2026-12-18
---

# Move franka-bimanual into a clear directory layout

## What we're building

A new layout for the repo, with one top-level folder per part of the system. The scripts
now in one big scripts/ folder move into the part they belong to, and code that finds
other code by editing Python's import path at runtime uses normal package imports instead.

## Why — the problem

Today scripts/ mixes teleop, recording, training, rollouts, sysid, plotting and offline
checks. Related code is spread across scripts/, residual_wrapper/, baselines/, sysid/ and
the top level, so it is hard to find where something lives. Many scripts only work because
they edit the import path at startup, which breaks when a file moves. The later parts of
the restructure package (one test suite, dated output folders, shared visualizations,
rewritten docs) assume this layout exists.

## What good looks like

- The top level has one folder per part: robot interfaces (the lerobot packages), config,
  camera calibration, the shared diffusion policy recipe (ZAP, B-Spline and SAIL),
  rollouts (residual and baselines), sysid (with its sim outputs and multi-fast),
  visualization, and tests.
- scripts/ is gone or reduced to a small, obvious set; each script lives in its part.
- No script edits the import path to find code in this repo.
- Every live entry point (teleop, recording, replay, training, rollouts, sysid, NUC deploy,
  the offline checks and tests) still runs from its new path.
- The docs, the Dockerfile and the editor settings name the new paths, and the doc
  reference check passes.

## Not doing

- Gathering the offline checks into one test suite (package part 3).
- Dated output folders and run manifests (part 4).
- Merging the plotting scripts into one shared library (part 5).
- Rewriting CLAUDE.md and folding the top-level notes into docs/ (part 6); this part only
  updates paths in them.
- Changing what any script does, beyond the paths and imports it uses.

## Constraints

- Nothing under config/ changes meaning; franka_config stays the only reader of it.
- Code deployed to the NUC stays numpy + pylibfranka only, with its existing flat-import
  fallback.
- No edits inside the multi-fast, SAIL or B-Spline submodules.
- The baselines keep running in their own interpreters (.venv-sail, .venv-bspline).
