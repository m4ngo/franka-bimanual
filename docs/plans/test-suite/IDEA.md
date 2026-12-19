---
slug: test-suite
status: confirmed   # draft | confirmed
mode: two-part   # thorough | two-part | proof-of-concept
created: 2026-12-19
---

# One test suite for every layer

## What we're building

All the checks that can run without the robot live in one place, `tests/`, sorted into
one folder per part of the stack: control stack, config, calibration, policy, rollouts,
sysid and visualization. One command runs every one of them and says what passed, what
failed and what it skipped and why. Parts that have no tests today get a few small ones.

## Why — the problem

The offline checks are scattered: most sit in a flat `tests/` folder, others are
self-tests hidden behind `--selftest` flags in sysid scripts. Each is run by hand, one
file at a time, and the docs do not say which ones need the sim submodule or the full
workstation venv. Nobody can easily answer "does everything still work?" after a change,
and config, calibration, sysid and visualization have no tests at all.

## What good looks like

- On the workstation, one command runs every no-robot check and ends with a clear
  summary: passed, failed, skipped (with the reason, such as "sysid/multi-fast submodule
  not checked out").
- A check that cannot run on this machine is reported as skipped, never as a silent pass.
- `tests/` has one folder per layer, and each layer has at least one test.
- Every doc that names a test path still points at a real file.
- The existing checks still pass where they passed before the move.

## Not doing

- Checks that need the robot, cameras, a NUC, a running policy server or a GPU checkpoint
  stay where they are (they are bring-up tools, not tests).
- No continuous integration on GitHub.
- No rewrite of what existing tests assert.
- Setting up the workstation venv itself (that is the "One-command workstation setup"
  part of the package).

## Constraints

- Must keep the hard rules in CLAUDE.md: parity tests stay pinned to sim values, the
  structural limit-layer test stays.
- Our own layout checker (`tests/check_layout.py`) and doc-reference checker must pass
  after the move.
