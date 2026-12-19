---
slug: test-suite-fixes
status: confirmed   # draft | confirmed
mode: thorough   # thorough | two-part | proof-of-concept
created: 2026-12-19
---

# Fix the failing checks and finish the test suite

## What we're building

`python tests/run_all.py` runs every no-robot check in the repo. On its first run on the
workstation, 3 checks failed and 1 was skipped. This work makes those pass, or skip for a
clear reason, and finishes the four follow-ups left over from the test-suite plan:
a strict mode, honest skip counts, more tests for each layer, and parallel runs.

## Why — the problem

- A suite that is red on day one gets ignored, so real regressions go unnoticed.
- The SpaceMouse tests disagree with `config/teleop.yaml` about how far full stick
  deflection moves the arm (0.03 m vs 0.05 m per step). Either the config drifted or the
  tests and docs are out of date.
- The end-to-end torque check reports a mismatch on every trial, so it cannot catch a
  real controller change.
- The LIBERO sim check fails because the workstation's LIBERO config still points to
  where `multi-fast` used to live, and the message does not say so.
- On the workstation nothing should skip, but today a skip is easy to miss. Some
  `test_osc_stack.py` tests that skip are even counted as passes.
- Several pure helpers in sysid, viz and policy have no test at all.
- A full run is slower than it needs to be because the checks run one after another.

## What good looks like

- On the workstation, `python tests/run_all.py` ends with no failures and no skips.
- `python tests/run_all.py --strict` exits non-zero whenever any check skips.
- A check whose setup is missing, such as a stale LIBERO path or a missing package,
  skips with a reason that says exactly what to fix.
- `test_osc_stack.py`'s skipped tests show as skips, both in its own output and in the
  suite totals.
- The SpaceMouse scale, its tests and CLAUDE.md all agree.
- The end-to-end torque check passes when the controller is unchanged, and fails if the
  controller changes.
- New tests cover the helpers listed in the test-suite plan's Deferred table.
- Independent checks run in parallel, so a full run is faster and gives the same
  results as one after another.

## Not doing

- No changes to how the controller behaves, apart from the SpaceMouse scale if you decide
  0.03 was drift.
- No hardware tests. Every check stays runnable with no arm, NUC or camera.
- No pytest migration and no CI setup.
- No fix to the workstation's own LIBERO config file from this repo. The check only
  detects the stale path and says how to fix it.

## Constraints

- Follow the project rules in CLAUDE.md. In particular, no constant is defined twice and
  every knob stays pinned in the parity harness.
- Checks must still skip, with a reason, on machines that lack heavy dependencies.
