---
slug: workstation-setup
status: implementing
created: 2026-12-19
---

# One-command workstation setup

**Idea:** `IDEA.md` — what this is for and why, in plain language. Read it first; it is
the north star this plan serves. Goal and Constraints live there, not here.

**Map:** `MAP.md` and `docs/maps/python-environments.md`.

## Open Questions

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
| 8 | The workstation venv is `<repo>/.venv` (`~/franka_ws/.venv`). Doc hints saying `~/.venv` (`CLAUDE.md:20`, `README.md:65`, `operate/bringup.sh:158`) are corrected. | Code already uses it (`policy/interpreters.py:30`, tillicum scripts). | user |
| 6 | No overlap with other live threads: the test-suite and output-folder threads do not touch setup or the venv. | `session leads` look at PLAN.md creation. | defaulted |
| 9 | The command always builds the SAIL and B-Spline venvs too, after the workstation venv is built and checked, by calling `policy/setup_baseline_envs.sh all`. | User picked "Always" over an opt-in flag. | user |
| 10 | `--no-baselines` skips the baseline step (an escape hatch for a machine with no GPU or no network to GitHub); the default is to build them. Before building, the command initialises the `policy/sail` and `policy/bspline_policy` submodules if they are empty, since the baseline script needs them and does not fetch them. | Keeps "always" as the default without making setup unusable on a machine that cannot build them. | defaulted |
| 11 | A baseline failure does not undo the workstation venv: the command prints which step failed and exits non-zero, and the summary says the workstation venv is ready. | The rig venv is the one every script needs. | defaulted |
| 12 | `--dry-run` prints every step it would run, in order, and runs none; an offline test checks that output. | Lets the order and the FRAMOS skip be checked on any machine without multi-GB installs. | defaulted |

## Spec

```mermaid
flowchart TD
  A[preflight: uv, git] --> B[venv: reuse or create .venv, Python 3.12]
  B --> C[requirements.txt incl. lerobot v0.5.1]
  C --> D[extras: net_franky, pyspacemouse, dynamixel-sdk]
  D --> E{librealsense2 built?}
  E -- yes --> E1[install pyrealsense2]
  E -- no --> E2[WARNING, skip]
  E1 --> F[six packages + repo root, editable]
  E2 --> F
  F --> G[PyGObject + Aravis check, warn only]
  G --> H[franka_config check]
  H --> I{--no-baselines?}
  I -- no --> J[init submodules, build sail, build bspline]
  I -- yes --> K
  J --> K[summary, exit status]
```

The flow above repeats S1: fatal steps stop with the summary; FRAMOS, PyGObject/Aravis and
the baselines never stop the run.

### S1. `operate/setup_workstation.sh` (new, executable, bash, `set -euo pipefail`)

Usage: `operate/setup_workstation.sh [--no-baselines] [--dry-run] [--help]`. Unknown
argument: usage to stderr, exit 2. Runs from any folder; `REPO_ROOT` is resolved from the
script's own path (never `~/franka_ws` hardcoded). Uses only bash, coreutils, git and uv.

Steps, in this order. Each prints a `== <step>` header first.

1. **Preflight.** `uv` on PATH, else print the install link and exit 1. `git` on PATH.
2. **Venv.** `VENV="$REPO_ROOT/.venv"`. If `$VENV/bin/python` exists, reuse it (say so);
   if it exists but is not Python 3.12 (checked with
   `"$VENV/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'`),
   print that and the fix (`rm -rf $VENV`) and exit 1.
   Otherwise `uv venv --python 3.12 "$VENV"`. Every later install passes
   `--python "$VENV/bin/python"`; the script never relies on an activated venv.
3. **Pinned packages.** `uv pip install -r "$REPO_ROOT/requirements.txt"`. This is what
   installs lerobot v0.5.1 (`requirements.txt:57`). Never install the repo root with its
   dependencies (`pyproject.toml:185` points `openpi-client` at a missing `../openpi`).
4. **Robot extras.** `uv pip install net_franky pyspacemouse dynamixel-sdk`. PyGObject is
   installed separately in step 7, because it builds from source and fails without system
   libraries.
5. **FRAMOS pyrealsense2.** `LIBREALSENSE_DIR="${LIBREALSENSE_DIR:-$HOME/librealsense2}"`,
   used everywhere in this step. "Built" means `$LIBREALSENSE_DIR/wrappers/python/` exists
   **and** a compiled module for this Python exists anywhere under `$LIBREALSENSE_DIR`: a
   file named `pyrealsense2.cpython-312*.so` or `pyrealsense2.so`
   (`find "$LIBREALSENSE_DIR" \( -name 'pyrealsense2.cpython-312*.so' -o -name 'pyrealsense2.so' \) -print -quit`).
   A source tree with a `setup.py` but no such `.so` (or only another Python's) is not
   built. If built, run `uv pip install --no-build-isolation "$LIBREALSENSE_DIR/wrappers/python/"`,
   then `"$VENV/bin/python" -c 'import pyrealsense2'`; an import failure is a `WARNING:`
   only. If not built, print a `WARNING:` saying the FRAMOS cameras will not work until
   librealsense2 is built and this command is re-run, record the skip for the summary, and
   carry on. An install that is attempted and fails is a failure, not a skip.
6. **Local packages.** `uv pip install --no-deps -e <dir> -C editable_mode=compat` for, in
   order: `config/franka_config`, `robot/lerobot_camera_arv`, `robot/lerobot_camera_framos`,
   `robot/lerobot_robot_bimanual_franka`, `robot/lerobot_teleoperator_gello`,
   `robot/lerobot_teleoperator_spacemouse`. Then `uv pip install --no-deps -e "$REPO_ROOT"`
   **without** compat mode (keep the reason from `local_module_check.sh:17-20` as a comment).
7. **ARV camera libraries.** Non-fatal throughout. First `uv pip install "PyGObject<3.52"`;
   if it fails, print a `WARNING:` that PyGObject needs the system GObject introspection
   and cairo dev packages (name `libgirepository1.0-dev` and `libcairo2-dev`), record
   "skipped" for the summary and skip the Aravis check. If it installed, run
   `"$VENV/bin/python" -c "import gi; gi.require_version('Aravis', '0.8')"`; on failure print a
   `WARNING:` naming `gir1.2-aravis-0.8` and record "skipped". Nothing is ever installed with
   root. Either skip means the summary says the ARV cameras are unavailable.
8. **Config check.** `"$VENV/bin/python" -m franka_config get control.rates.control_fps`
   must succeed and print the rate; failure exits 1.
9. **Baselines** (skipped with `--no-baselines`). If `git -C "$REPO_ROOT" submodule status
   policy/sail policy/bspline_policy` shows either line starting with `-` (not initialised),
   run `git -C "$REPO_ROOT" submodule update --init policy/sail policy/bspline_policy`.
   Then `"$REPO_ROOT/policy/setup_baseline_envs.sh" sail` and, separately,
   `"$REPO_ROOT/policy/setup_baseline_envs.sh" bspline`, so one failing does not stop the other.
   A failure of either (or of the submodule init, which then skips both) is recorded per
   baseline, makes the final exit status 1, and does not remove or alter `.venv`. When a
   baseline fails, the summary adds one line: on a machine without a GPU, re-run with
   `--no-baselines`, or with `BASELINE_GPU_CHECK=0` to build them without the GPU check.
   `--help` mentions both too.
10. **Summary.** One line per step (and per baseline): done, skipped (with why) or failed.
    Ends with `Workstation venv ready: source <REPO_ROOT>/.venv/bin/activate` when steps 1-8
    passed, even if step 9 failed.

Failure handling: steps 1-3, 5 (an attempted install), 6 and 8 are fatal: the script
prints the summary so far, naming the failed step, and exits 1. Steps 7 and 9 never stop
the script. Each step's command is run under an explicit status check (`if ! cmd; then`),
so `set -e` never exits before the summary prints.

Re-running is safe: every step is repeated, an existing `.venv` is reused.

`--dry-run`: print each step's header and the exact commands it would run (including
which branch of step 5 and step 9 applies on this machine), run nothing that installs or
creates (checks such as "does the venv exist" and "does the FRAMOS folder exist" still run),
exit 0. In `--dry-run` a failed preflight (no `uv` or `git`) or a non-3.12 existing venv
prints a `WARNING:` and carries on instead of exiting, so the S5 test does not depend on
the developer's machine.

The header comment carries what `local_module_check.sh` held that is not a step: the
uninstall command list and the multi-fast 3.11 `.pth` recipe (`local_module_check.sh:23-29`).
The new script and its comments never name `local_module_check.sh`.

### S2. Remove `operate/local_module_check.sh`

`git rm` it. Update every live mention to `operate/setup_workstation.sh`: `CLAUDE.md:172`
(the "Setup commands live in" paragraph, rewritten to describe the new command in two or
three sentences), the `CLAUDE.md:497` table row, `README.md:193`, `config/README.md:27`.
Leave `docs/plans/**` and `docs/maps/**` (history).

### S3. One venv location in docs

`<repo>/.venv` everywhere: `CLAUDE.md:20` (`venv at ~/franka_ws/.venv`), `README.md:65`
(`source ~/franka_ws/.venv/bin/activate`), and the printed hint in `operate/bringup.sh:158`
(resolve the repo root from the script path rather than printing `~/.venv`). README's
"After updating deepblue" list: replace the `local_module_check.sh` and
`setup_baseline_envs.sh` lines with one line running `operate/setup_workstation.sh`.
Add `operate/setup_workstation.sh` to README's quick start as the first-time setup step.

### S4. `.gitignore`

Add `/.venv*/` (covers `.venv`, `.venv-sail`, `.venv-bspline`) with a one-line comment.

### S5. Offline test `tests/check_setup_workstation.py`

Stdlib only, no network. Runs the script with `--dry-run` with `HOME` and
`LIBREALSENSE_DIR` pointed at temp folders and checks:
- exit 0, steps appear in the S1 order;
- with no FRAMOS folder, and with a fake `wrappers/python/setup.py` but no `.so`: a
  `WARNING:` about FRAMOS and no pyrealsense2 install command; with that `setup.py` plus a
  fake `build/pyrealsense2.cpython-312-x86_64-linux-gnu.so`: the install command appears;
- with `--no-baselines`: no `setup_baseline_envs.sh` command; without it: both the `sail`
  and the `bspline` call appear, sail first;
- no install command installs the repo root without `--no-deps`;
- `--bogus` exits 2.
Prints each check and exits 1 on any failure.

### Non-goals

Building librealsense2, installing apt packages, setting up the NUCs, building
`sysid/multi-fast/.venv`, changing pins, changing `setup_baseline_envs.sh` or the Dockerfile.

### Validation

- `bash -n operate/setup_workstation.sh`
- `python3 tests/check_setup_workstation.py`
- `python3 tests/check_layout.py`
- `python3 tests/check_doc_refs.py`
- `operate/setup_workstation.sh --dry-run` and `--dry-run --no-baselines` read correctly.
- `git check-ignore .venv/x .venv-sail/x .venv-bspline/x` prints all three.
- `grep -rn "local_module_check\|~/\.venv" --exclude-dir=docs --exclude-dir=.git --exclude=RIGHT_ARM_RIG_HANDOFF.md .`
  finds nothing. (`RIGHT_ARM_RIG_HANDOFF.md:170-171` already says `~/.venv` is the wrong
  place, which agrees with this plan; leave it.)
- Where network and disk allow, a real `operate/setup_workstation.sh --no-baselines` in a
  throwaway checkout reaches step 8 and prints the control rate (a FRAMOS skip is expected
  on a machine without `~/librealsense2`).

## Accepted Risks

| Risk | Why accepted | Round |
|------|--------------|-------|

## Review Rounds

### Round 1 — 2026-12-19

**Lanes:** claude (both lenses, one reviewer); cross-family: no.

**Changed since Round N-1:** n/a (first round — whole Spec in scope)

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| both | major | FRAMOS "built" check passes on an unbuilt source tree (`setup.py` is checked in) | upheld | S1 step 5 now requires a `pyrealsense2*.so`; S5 tests the unbuilt case |
| both | major | `PyGObject<3.52` in step 4 aborts the run without system libs, before the warning step | upheld | PyGObject moved to non-fatal step 7 with the Aravis check |
| both | major | Validation grep matches `RIGHT_ARM_RIG_HANDOFF.md:171` | downgraded (minor) | That line already says `~/.venv` is wrong, so it agrees with the plan; a worker could only fail the grep, not build the wrong thing. Grep excludes it |
| both | minor | `set -e` would skip the summary on step 8/9 failure | upheld | Failure-handling paragraph added |
| both | minor | Python 3.12 check unnamed | upheld | Command named in step 2 |
| both | minor | `setup_baseline_envs.sh all` stops bspline when sail fails | upheld | Two separate calls, per-baseline summary |
| both | minor | `--dry-run` and S5 reach beyond IDEA.md | declined | Reviewer recommends keeping; they are the only offline check of the FRAMOS skip and step order (Decision 12) |
| both | minor | New script's header must not name the removed script | upheld | Stated in S1 |

### Round 2 — 2026-12-19 (clean)

**Lanes:** claude (both lenses, one reviewer); cross-family: no.

**Changed since Round 1:** S1 step 2 (named 3.12 check); step 4 (PyGObject removed); step 5 (built = `pyrealsense2*.so` present); step 7 (PyGObject install + Aravis check, both non-fatal); step 9 (sail and bspline as two calls); step 10 and the new failure-handling paragraph; header never names the removed script; S5 FRAMOS and baseline cases; validation grep excludes `RIGHT_ARM_RIG_HANDOFF.md`.

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| both | minor | S5 `--dry-run` depends on the developer's uv/git/venv | upheld | Dry-run turns those exits into warnings |
| both | minor | `.so` match could pick another Python's build | upheld | Match `cpython-312` or bare name; non-fatal import check |
| both | minor | `LIBREALSENSE_DIR` override only stated at the end | upheld | Defined at the top of step 5 |
| both | minor | "no files" in a submodule undefined | upheld | Uses `git submodule status` leading `-` |
| both | minor | No pointer to `BASELINE_GPU_CHECK` on a GPU-less machine | upheld | Summary and `--help` name it |

## Implementation Tasks

| # | Objective | Ownership boundary | Lane | Session id | Validation | Status |
|---|-----------|--------------------|------|-----------|------------|--------|
| T1 | Implement S1-S5 whole: setup script, test, .gitignore, doc edits, remove local_module_check.sh (tricky) | operate/setup_workstation.sh, operate/local_module_check.sh, operate/bringup.sh, tests/check_setup_workstation.py, .gitignore, CLAUDE.md, README.md, config/README.md | standard (claude sonnet) | wc-61c92d39f78a-worker | Spec Validation list | done |

## Log

- 2026-12-19: overlap look before review. "One test suite for every layer" (8d23c868b98b) regroups `tests/`; this plan only adds one new file there (`tests/check_setup_workstation.py`), so whichever merges second moves or keeps it. Told that lead; not an overlap for the user.
- 2026-12-19 — T1 accepted (band: bigger-scout): validation re-run by me; check_doc_refs.py fails with 34 problems on the base commit too (empty sysid/multi-fast submodule), unrelated.
- 2026-12-19 — Choice: T1, setup_workstation.sh: dry-run summary says "done" for printed steps, config check says "not run (dry run)".
- 2026-12-19 — Choice: T1, setup_workstation.sh: missing git outside dry run is fatal; steps 1-8 failures call fatal (summary then exit 1); `-h` accepted; unused `pipinstall` helper left in.
- 2026-12-19 — Choice: T1, bringup.sh: REPO_ROOT defined after config sourcing; CLAUDE.md setup paragraph before "Robot stack", unlinked.
