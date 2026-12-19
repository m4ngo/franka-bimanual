---
slug: workstation-setup
status: planning   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-19
---

# One-command workstation setup

**Idea:** `IDEA.md` — what this is for and why, in plain language. Read it first; it is
the north star this plan serves. Goal and Constraints live there, not here.

**Map:** `MAP.md` and `docs/maps/python-environments.md`.

## Open Questions

### Q1: Where does the workstation venv live?
- **Context:** Code (`policy/interpreters.py:30`, tillicum scripts) and most docs use `<repo>/.venv`; `CLAUDE.md:20`, `README.md:65`, `operate/bringup.sh:158` say `~/.venv` (MAP.md item 3).
- **Options:** `<repo>/.venv` (no code change, fix three doc hints); `~/.venv` (breaks `interpreters.py` and tillicum scripts unless changed).
- **Recommendation:** `<repo>/.venv`.

### Q2: Does the command also build the SAIL and B-Spline venvs?
- **Context:** `policy/setup_baseline_envs.sh` builds them (Python 3.11, cu128 torch, GPU check, submodules, pytorch3d build). Heavy and needs a GPU.
- **Options:** never (separate command, as today); opt-in flag that calls the existing script; always.
- **Recommendation:** opt-in flag.

## Watch List

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|

## Decision Log

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Plan mode is thorough. | Picked on the mode card. | user |
| 2 | Install order: `requirements.txt` into a Python 3.12 venv, then the robot extras, then FRAMOS pyrealsense2 (skip with warning if `~/librealsense2` is not built), then the six packages `--no-deps -e -C editable_mode=compat`, then the repo root `--no-deps -e` without compat, then the `franka_config` check. | Mirrors `local_module_check.sh` order; root deps would pull `openpi-client` from a missing `../openpi` (MAP.md item 2). | defaulted |
| 3 | The command is `operate/setup_workstation.sh`; `operate/local_module_check.sh` is removed and its uninstall and multi-fast `.pth` notes move into the new script's header comments. | `operate/` holds rig bring-up; one place for setup. | defaulted |
| 4 | Re-running is safe: an existing venv is reused, installs are repeated (uv makes them cheap). No `--force` rebuild flag beyond deleting the venv. | Simplest idempotent behaviour. | defaulted |
| 5 | System libraries (Aravis/GObject introspection, needed for PyGObject and the ARV camera) are checked and warned about, never installed (no sudo). | Script runs as the normal user. | defaulted |
| 7 | `.gitignore` gains `/.venv*/`; today neither `.venv` nor `.venv-sail`/`.venv-bspline` is ignored (`git check-ignore` finds nothing). | IDEA.md constraint: never commit environments. | defaulted |
| 6 | No overlap with other live threads: the test-suite and output-folder threads do not touch setup or the venv. | `session leads` look at PLAN.md creation. | defaulted |

## Spec

(Grows as decisions land.)

## Accepted Risks

| Risk | Why accepted | Round |
|------|--------------|-------|

## Review Rounds

## Implementation Tasks

| # | Objective | Ownership boundary | Lane | Session id | Validation | Status |
|---|-----------|--------------------|------|-----------|------------|--------|

## Log
