---
slug: workstation-setup
status: confirmed  # draft | confirmed
mode: thorough   # thorough | two-part | proof-of-concept
created: 2026-12-19
---

# One-command workstation setup

## What we're building

One command that turns a fresh workstation checkout into a working Python environment
for the rig: it creates the venv with uv, installs the pinned packages, lerobot v0.5.1,
the six local packages and the robot extras (SpaceMouse, GELLO, cameras), and finishes
by checking that the central config loads.

## Why — the problem

Setup today is a list of commands in `operate/local_module_check.sh` that someone copies
and runs by hand, in the right order, with a hardcoded venv path. A missed step or a
different machine gives an environment that half works, and nobody can tell which step
was skipped. Where the venv lives is also not settled in one place.

## What good looks like

- On a fresh checkout, running the one command ends with a working venv and a clear
  "config loads" check at the end.
- If the FRAMOS camera library (`~/librealsense2`) is not built, the command says so
  plainly, skips that one piece and still finishes everything else.
- There is one agreed venv location, and the scripts and docs point at it.
- `local_module_check.sh`'s hand-run steps are no longer the way to set up.

## Not doing

- Building the FRAMOS librealsense2 SDK itself.
- Setting up the NUCs (their environment is deployed by `deploy_nuc_server.sh`).
- Changing which package versions are pinned, other than lerobot v0.5.1.

## Constraints

- Uses uv.
- Never commits data or environments into the repo.
