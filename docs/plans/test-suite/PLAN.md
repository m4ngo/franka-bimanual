---
slug: test-suite
status: verifying   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-19
---

# One test suite for every layer

**Idea:** `IDEA.md` — what this is for and why, in plain language. Read it first; it is
the north star this plan serves. Goal and Constraints live there, not here, so they don't
get buried as this file grows.

## Open Questions

Ordered by leverage; discussed one at a time. A settled question moves to the Decision
Log and is deleted from here.

## Watch List

Things noticed that need looking into — not yet decisions for the user. Written down the
moment they're spotted so they can't be forgotten, surfaced to the user one line at a
time as they appear, and emptied before Stage 1 exits.

Each item ends up settled by the agent (noted in the Log), promoted to an Open Question,
promoted to a Constraint or Accepted Risk, or waved off by the user.

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|

## Decision Log

Append-only. A reversal is a new entry superseding the old, never an edit.

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Plan mode is two-part | User picked it | user |
| 2 | Layer folders are named `<layer>_tests` (`control_tests`, `config_tests`, `calibration_tests`, `policy_tests`, `rollouts_tests`, `sysid_tests`, `viz_tests`); shared helpers (`_panda_plant.py`) stay where their users can import them | `check_layout.py` rejects any path part named `policy`, `rollouts`, `sysid`, `viz`, `calibration`; a suffix keeps the rule intact and the names plain | defaulted |
| 3 | The sysid `--selftest` functions get thin test files under `sysid_tests/` that call them; the `--selftest` flags stay | Keeps existing usage working, brings them into the suite | defaulted |
| 4 | Checks needing hardware, a running policy server or a GPU checkpoint (`calibration/check_camera_calibration.py`, `operate/check_*`, `rollouts/residual/check_ee_vel.py`, `policy/check_policy_server.py`, `policy/check_rtc_sampler.py`) stay where they are and are not in the suite | They are bring-up tools; IDEA.md Not doing | defaulted |
| 5 | This first part adds at least one small test per layer that has none (config, calibration, sysid, visualization; policy and rollouts get one each for pure functions if they have none); more per-layer coverage goes to Deferred | Two-part mode: the first part makes every layer covered, the follow-up deepens it | defaulted |
| 6 | The run-everything command is a small runner script, `python tests/run_all.py`, running each check as its own process and skipping with a reason when a need is missing; no pytest | User picked it over pytest (no new dependency, checks stay as they are) | user |
| 7 | Overlap with 61c92d39f78a: keep the plan as it is. That thread adds `tests/check_setup_workstation.py` and removes `operate/local_module_check.sh`; whichever pull request merges second places that file in the layout and registers it. That thread was doing the shared work (adding that one file) at the time (overlap card 6326a420-cc56-48c3-bfaa-23814e279324) | User picked it | user |
| 8 | `check_layout.py` and `check_doc_refs.py` go in `tests/repo_tests/` (a layer the user's list did not name: they check the repo itself) | They belong to no stack layer | defaulted |

## Spec

Read `IDEA.md` first, then `MAP.md` and `docs/maps/tests-and-checks.md` (inventory, needs and every path reference, with line numbers checked at `a31905e`).

```mermaid
flowchart TD
  A[python tests/run_all.py] --> B[Read registry: layer, file, args, needs]
  B --> C{Unregistered test_/check_ file<br/>in tests/*_tests/?}
  C -- yes --> F1[FAIL: not registered]
  B --> D[Probe needs in a child<br/>with the same PYTHONPATH]
  D --> E{All needs met?}
  E -- no --> S[SKIP with first missing need]
  E -- yes --> R[Run check as its own process]
  R --> X{Exit code 0<br/>within timeout?}
  X -- yes --> P[PASS]
  X -- no --> F2[FAIL + last 40 lines]
  P --> Z[Summary: passed / failed / skipped<br/>exit 1 on any FAIL]
  F1 --> Z
  F2 --> Z
  S --> Z
```

### S1. The layout

Every check that needs no arm, NUC, camera, HID device, running policy server or GPU checkpoint moves into one folder per layer under `tests/` with `git mv` (history kept). Content changes in moved files are limited to path fixes (S3).

| New path | From |
|---|---|
| `tests/control_tests/test_osc_stack.py`, `test_spacemouse_action.py`, `test_grippers.py`, `check_osc_parity.py`, `check_osc_e2e.py`, `_panda_plant.py` | `tests/` |
| `tests/rollouts_tests/check_reach_workspace.py`, `check_real_reach_offline.py`, `check_baseline_rollout_offline.py`, `check_residual_executor_offline.py`, `check_libero_sim_rollout.py` | `tests/` |
| `tests/viz_tests/check_reach_compare_offline.py` | `tests/` |
| `tests/repo_tests/check_layout.py`, `check_doc_refs.py` | `tests/` |
| `tests/config_tests/`, `tests/calibration_tests/`, `tests/policy_tests/`, `tests/sysid_tests/` | new (S4) |
| `tests/run_all.py`, `tests/README.md` | new (S2, S5) |

No `__init__.py` anywhere under `tests/` (it is not a package; `pyproject.toml` stays as is). The three files that import each other by bare name (`test_spacemouse_action` -> `test_osc_stack` -> `_panda_plant`) stay in one folder. Files left where they are, not in the suite: `calibration/check_camera_calibration.py`, `operate/check_*.py`, `rollouts/residual/check_ee_vel.py`, `policy/check_policy_server.py`, `policy/check_rtc_sampler.py`. The sysid `--selftest` flags stay working.

### S2. The runner, `python tests/run_all.py`

Stdlib only, runs on Python 3.10+, from any working directory.

- **Registry.** One list in `run_all.py`; each entry has: layer (folder name without `_tests`), file path, arguments, needs, timeout (default 600 s). Needs are any of: an importable module (checked with `importlib.util.find_spec`, never by importing), the `sysid/multi-fast` submodule checked out (`sysid/multi-fast/robosuite/robosuite/__init__.py` exists), another interpreter (an existing executable path; `check_libero_sim_rollout` uses `sysid/multi-fast/.venv/bin/python`), or a path under `$HOME` (`~/libero_data`, `~/franka_data/baseline_prep` for the libero check). Each entry lists every third-party module its imports pull in at module top, found by reading them (for example every check that imports `lerobot_robot_bimanual_franka` needs `lerobot`; anything importing `rollouts.libero_sim.sim_env` needs `cv2`). `repo_tests/check_doc_refs.py` needs the `sysid/multi-fast` submodule checked out (its default docs link into it).
- **Import path.** Every child process gets `PYTHONPATH` set to the repo root, `config/franka_config` and each `robot/*` package folder, followed by any `PYTHONPATH` already set, so checks import the repo's code whether or not the editable installs exist (on the workstation, where they do, this resolves to the same files). Module needs are checked by one probe child process (`<interpreter> -c` running `importlib.util.find_spec` for every module named by the entries using that interpreter) with that same `PYTHONPATH`, so a need is met exactly when the check itself could import it.
- **Running.** Entries run one at a time, in registry order (layers in the order repo, config, control, calibration, policy, rollouts, sysid, viz), each as its own process: `<interpreter> <file> <args>` with the repo root as working directory; interpreter is the runner's own `sys.executable` unless the entry names another. Exit code 0 is PASS, anything else FAIL, a timeout FAIL ("timed out after N s").
- **Skipping.** An entry with a missing need is not run and reports SKIP with the first missing need in plain words, e.g. `SKIP  control/test_osc_stack.py  (needs the sysid/multi-fast submodule checked out)`.
- **Chained check.** `viz/check_reach_compare_offline.py` takes a run folder: the runner gives `rollouts/check_real_reach_offline.py` `--out <temp dir>` (`-n 20`) and passes that folder to the compare check; if the first was skipped or failed, the compare check is SKIP ("needs check_real_reach_offline to pass first"). The temp dir is removed afterwards.
- **Registered sysid self-tests** run through the thin files in S4, not through the `--selftest` flags.
- **Unregistered files.** The runner lists `tests/*_tests/test_*.py` and `tests/*_tests/check_*.py`; any not in the registry is reported FAIL ("not registered in run_all.py"), so a new check cannot be silently left out.
- **Output.** One line per entry: status, layer/file, seconds. On FAIL, the last 40 lines of that check's combined output follow. Then a summary line `N passed, N failed, N skipped` and a list of the skip reasons grouped by reason. Exit 1 if anything failed (unregistered included), else 0.
- **Flags.** `--layer <name>` (repeatable) runs only those layers; `--list` prints the registry with each entry's needs and whether they are met, runs nothing; `-v` streams every check's output.

### S3. Path fixes from the move

- Depth-based paths go one level up: `test_osc_stack.py:39` (`parents[1]` -> `parents[2]`, used at `:1667`), `check_doc_refs.py:21`, `check_layout.py:38`.
- `check_layout.py`: the allowlist key `"tests/check_layout.py"` (`:142`) becomes its new path; the bare-sibling-import exemption (`:274`, `own_folder == "tests"`) becomes: the importing file's folder (`own_folder`) is under `tests/` and is itself one of the folders in `stems[first]` (exact folder match, not a prefix), so a file may import by bare name only a sibling in its own folder. Its other rules are unchanged. `CLASH_NAMES` is unchanged; the `*_tests` names do not clash.
- `check_real_reach_offline.py:232` records its own path in run metadata: update to the new path.
- Every reference to a moved path in the files listed under "Files that name these paths" in `docs/maps/tests-and-checks.md` (docs, docstrings, comments, `config/control.yaml:38`) is updated to the new path, and `check_doc_refs.py`'s `DEFAULT_DOCS` line links still resolve. `RIGHT_ARM_RIG_HANDOFF.md`'s old pass counts are historical notes: fix the paths, leave the counts.

### S4. New tests

Each new file is a plain script like the existing `test_*.py`: `def test_*()` functions, a `main()` that runs every `test_*` in `globals()`, prints `PASS`/`FAIL <name>: <reason>` per test and a count, exits 1 on any failure. Each test asserts a property the current code already has: if one turns out false, report it to the lead rather than changing code outside `tests/`. Each is registered in S2 with its needs.

- `tests/config_tests/test_config.py` (needs `yaml`, `numpy`, `scipy`; no lerobot): `quat_wxyz_to_xyzw` agrees with scipy on several rotations and `fc.quat_wxyz_to_xyzw` -> scipy -> back is the identity; `Pose` mapping follows `p_parent = R @ p_child + t` for `robot_base_in_world` (a point's world coordinates computed by hand match); every `config/*.yaml` loads through `franka_config` without error; every `config/home_poses/*.json` gives 7 joints inside the FR3 joint limits from config; `fc.control_fps() == 20`; every `rig.yaml` profile names arms and cameras that exist in `arms.yaml` and `cameras.yaml`.
- `tests/calibration_tests/test_camera_calibration_math.py` (needs `cv2`, `numpy`, `scipy`, `yaml`; the module reads `franka_config` at import): `rotmat_to_quaternion` / `quaternion_to_rotmat` round trip on random rotations; `average_rotations` of copies of one rotation returns it; `axis_remap_matrix` results are proper rotations (orthonormal, det +1).
- `tests/policy_tests/test_policy_helpers.py` (needs whatever those modules import, listed by the worker): `train_common.crop_size` on a few image sizes; `interpreters.python_for(<backend>)` with that backend's env var set (the first element of its `BACKENDS` entry, set for the test and restored after) returns `[<that value>]`, and an unknown backend raises `ValueError` (no other branch is tested: the others depend on what is installed); `diffusion_recipe.fingerprint()` returns the same dict on two calls and changes when one such constant is temporarily changed on the module (restored after).
- `tests/sysid_tests/test_identify_bias.py`, `test_identify_payload.py`, `test_excite_panda.py`: each imports the module's `selftest()` and exits 0 only if it reports success (needs: whatever the module imports; `identify_*` need `lerobot`).
- `tests/sysid_tests/test_panda_traj.py` (numpy): `build_chirp_trajectory` on a short time grid with small amplitudes returns `x_des`, `dx_des`, `quat_des` with one row per time step, all finite, unit-norm `quat_des`, and `x_des` at time 0 equal to `x_anchor` within 1e-9 if the code's envelope starts at zero offset (read the code; drop that one assertion if it does not); `ramp_out_envelope(t, r)` with `0 < r < t[-1]` is 1 at `t[0]` and 0 at `t[-1]` and never outside [0, 1], and with `r <= 0` is all ones.
- `tests/viz_tests/test_rollout_summary.py` (needs `numpy`, `cv2`, `yaml`, plus whatever else the imports pull in): `viz/rollout_summary.find_runs` finds run folders built in a temp directory and ignores ones that do not match.

### S5. Docs

- New `tests/README.md` (short, plain): the folder per layer, `python tests/run_all.py` and its flags, how skips work, and how to add a check (put it in a layer folder, register it with its needs).
- `CLAUDE.md` "Tests" section: replace the three `python tests/...` commands and "No pytest needed" with `python tests/run_all.py`, the per-layer folders, and which checks need the multi-fast submodule or lerobot; keep every hard rule it states (the structural limit-layer test, parity pinning, `_SIM_PARITY_KNOBS`). Update the tree comment and the script-table rows to the new paths.
- `ENTRYPOINTS.md` test rows: new paths, plus one row for `tests/run_all.py`.

### Non-goals

No pytest, no CI, no change to what existing checks assert, no change to code outside `tests/` except path text in docs, comments and `config/control.yaml:38`. No venv setup.

### Validation

Run from the worktree root. On a machine without the workstation venv, most entries will be SKIP; that is expected.

1. `python3 tests/repo_tests/check_layout.py` exits 0.
2. `python3 tests/run_all.py --list` lists every file under `tests/*_tests/` named `test_*` or `check_*`, each with its needs and whether met.
3. `python3 tests/run_all.py` exits 0 here; `config_tests`, `calibration_tests`, `viz_tests/test_rollout_summary.py`, `sysid_tests/test_panda_traj.py` and `repo_tests/check_layout.py` PASS; every other entry PASSes or SKIPs with a reason naming a missing need (no FAIL, no unregistered file).
4. `python3 tests/run_all.py --layer config` runs only the config layer.
5. Unregistered check: create `tests/config_tests/check_tmp_probe.py` (`print("x")`), run `python3 tests/run_all.py --layer config`: it reports that file FAIL "not registered" and exits 1; delete the file.
6. `python3 -m py_compile` on every `.py` under `tests/` succeeds.
7. `git grep -nE "tests/(test_osc_stack|test_spacemouse_action|test_grippers|check_osc_parity|check_osc_e2e|_panda_plant|check_reach_workspace|check_real_reach_offline|check_reach_compare_offline|check_baseline_rollout_offline|check_residual_executor_offline|check_libero_sim_rollout|check_layout|check_doc_refs)\.py" -- ':!docs/plans' ':!docs/maps'` returns nothing.
8. `git log --follow --oneline tests/control_tests/test_osc_stack.py | tail -1` shows history from before the move.
9. On the workstation (with `~/.venv` active and submodules checked out), `python tests/run_all.py` is the full check; if run, every entry that passed before the move still passes.

## Deferred

| # | Item | Why it can wait | Source | Notes for the follow-up |
|---|------|-----------------|--------|-------------------------|
| 1 | `--strict` flag: count skips as failures (for the workstation, where nothing should skip) | Normal use works without it | planning | Small runner flag |
| 2 | Tests in `test_osc_stack.py` that return a "skipped: ..." string count as passes in its own `main()`; report them as skips | Existing behaviour, not a regression | planning | `test_osc_stack.py:509,536` |
| 3 | Deeper per-layer coverage: `sysid/lerobot_to_hdf5.leading_trim`, `viz/sysid_plot_common` error math and a figure smoke test, `policy/common` helpers, `force_log`, `sail_schedule.ScheduledPlan` | First part gives every layer at least one test | planning | Candidates listed in docs/maps/tests-and-checks.md |
| 4 | Run independent checks in parallel | Speed only | planning | Watch the baseline check's fixed ports from 5701 |

## Accepted Risks

Real issues consciously not fixed, each with the reason. Part of the spec, not review
scaffolding — an implementer should read these, and later review rounds must not
re-raise them. Rare paths per `protocol/app/realism.md` land here in every mode, with round
`review-round-N`, `verification-N` or `lead-check`.

| Risk | Why accepted | Round |
|------|--------------|-------|

## Check Once Built

Review findings only the built code can settle, per `protocol/app/realism.md`. Verifiers
check each row against the build; a listed row is settled for later review rounds and
stays as review history.

| # | What to check | Round |
|---|---------------|-------|

## Review Rounds

### Round 1 — 2026-12-19

**Lanes:** claude (one reviewer, both lenses); cross-family: no.

**Changed since Round 0:** n/a (first round — whole Spec in scope)

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| reviewer | blocking | S4 `test_panda_traj` asserts joint limits `build_chirp_trajectory` does not take | upheld | S4 rewritten to shape/finite/unit-quat assertions (`sysid/panda_traj.py:147-208`) |
| reviewer | blocking | Children cannot import repo code here (no editable install); `find_spec` need and child `sys.path` disagree | upheld | S2: runner sets `PYTHONPATH` for children; need probe runs in a child with the same path |
| reviewer | major | `check_doc_refs` fails without the submodule, registered with no need | upheld | S2: needs the multi-fast submodule |
| reviewer | major | policy tests: `fingerprint()` takes no args; `python_for` branches depend on installs | upheld | S4: monkeypatch a constant; test env-var and `ValueError` branches only |
| reviewer | minor | `rollout_summary` needs `cv2` | upheld | S4 need list fixed; S2 rule says needs come from reading imports |
| reviewer | minor | `ramp_out_envelope` endpoints depend on `ramp_out_s` | upheld | S4 names the argument ranges |
| reviewer | minor | `camera_calibration` reads `franka_config` at import | upheld | S4 need list adds `yaml` |
| reviewer | minor | bare-import exemption should be exact folder match | upheld | S3 says exact match on `stems[first]` |
| reviewer | minor | sysid wrappers, `repo_tests`, unregistered-FAIL add structure | declined | Reviewer itself called them defensible notes; the unregistered rule is what keeps "one command runs everything" true |

### Round 2 — 2026-12-19

**Lanes:** claude (one reviewer, both lenses); cross-family: no.

**Changed since Round 1:** S2 import path (`PYTHONPATH` for children, need probe in a child); S2 needs rule (from imports; `check_doc_refs` needs the submodule); S3 bare-import exemption wording; S4 policy, sysid `test_panda_traj`, calibration and viz need lists and assertions.

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| reviewer | minor | `fingerprint()` "contains every constant" assertion cannot fail | upheld | Clause dropped from S4 |
| reviewer | minor | Validation 3 PASS depends on exact need lists | declined | Intended: an over-listed need turning PASS into SKIP is a bug validation 3 should catch |

## Prior Work

Parts of the Spec already built before this plan reached Stage 3 — adopted from outside
with work already done, or left behind by an implementation run that died partway.

Stage 3 does not re-implement `pre-existing` items and does not touch their code. Stage 4
verifies them exactly as rigorously as everything else: this code has never been through
the gate, so skipping it would leave the least-trustworthy part of the change as the only
part nobody checked.

Ambiguous evidence means **not done**. A wrong "done" is a silent hole; a wrong "not done"
costs a worker one look.

| Spec item | State | Evidence (file:line) | Confidence |
|-----------|-------|----------------------|------------|
|           | pre-existing / partial | | high / low |

`partial` items are implemented by Stage 3 — the brief names what exists so the worker
completes it instead of restarting it.

## Implementation Tasks

Filled by Stage 3. One row per worker brief.

| # | Objective | Ownership boundary | Lane | Session id | Validation | Status |
|---|-----------|--------------------|------|-----------|------------|--------|
| T1 | Move existing checks into layer folders; path fixes (S1, S3) | tests/ moves, path text in listed docs/comments, config/control.yaml:38 | standard (claude) | wc-8d23c868b98b-worker | check_layout, py_compile, Validation 7, 8 | done |
| T2 | New tests per layer (S4) | new files under tests/{config,calibration,policy,sysid}_tests, viz_tests/test_rollout_summary.py | standard (claude) | wc-8d23c868b98b-worker-2 | py_compile; run what imports here | done |
| T3 | Runner run_all.py, tests/README.md, CLAUDE.md Tests section, ENTRYPOINTS rows (S2, S5) | tests/run_all.py, tests/README.md, CLAUDE.md, ENTRYPOINTS.md | standard (claude) | wc-8d23c868b98b-worker-3 | Validation 2-6 | done |

Session id = the `thread_id` of a `codex exec` lane, so remediation can resume it.

## Log

Free-form running notes: deviations discovered mid-implementation, scope events,
anything a future session needs that fits nowhere above.

Build accepted: approval 9806074e-0850-4bda-b317-f1bd1b43bf75
- 2026-12-19 — T1 accepted (band: scout): 14 files moved by rename, path fixes per S3; check_layout ok, py_compile ok.
- 2026-12-19 — Choice: T1, check_layout.py: exemption is `own_folder.startswith("tests/") and own_folder in folders`.
- 2026-12-19 — Choice: T1, Validation 7: the Spec regex also matches the new paths (substring); verified with a left boundary `(^|[^_a-z/])tests/...` instead. Use that form in verification.
- 2026-12-19 — Choice: T1, docs: bare-name mentions (no `tests/` prefix) of moved checks left unchanged.
- 2026-12-19 — T2 accepted (band: bigger-scout): 8 new test files; 5 run and pass here (24 tests); 3 sysid selftest wrappers fail here only on missing lerobot/h5py. Scout corrected the need list: identify_bias/identify_payload also need rpyc (module-top via the robot package); rollout_summary does not need yaml.
- 2026-12-19 — Choice: T2, test_config.py: joint limits from control.franka.joint_position_{min,max}_rad; every *_q key of each home pose checked; extra true assertions (quat_wxyz_to_matrix, depth_center_arm, default_single_arm_profile).
- 2026-12-19 — Choice: T2, test_camera_calibration_math.py: axis_remap checked over all 216 specs (24 valid); extra xyzw-vs-scipy and BOARD_TO_WORLD_R checks.
- 2026-12-19 — Choice: T2, test_policy_helpers.py: python_for env-var test loops over every backend; fingerprint test perturbs SEED. Selftest wrappers: one test each, no argv handling. test_rollout_summary.py: also tests prefix argument.
- 2026-12-19 — T3 accepted (band: bigger-scout), after one send-back: check_layout failed on a layer-relative path literal in run_all.py, and the scout found a possible timeout hang, unscanned unknown test folders, a silent probe failure and incomplete libero needs; all fixed. Re-run here: check_layout ok, 6 passed 0 failed 15 skipped, unregistered probe FAILs.
- 2026-12-19 — Choice: T3, run_all.py: timeouts 1200 s (osc_stack, spacemouse, baseline) and 1800 s (libero), else 600 s; args from file docstrings (`check_reach_workspace --arm right -n 20000`, libero `--task 9`); `--layer viz` alone runs the real_reach prerequisite quietly; `--list` shows unregistered files too; `-v` does not repeat a failing tail.
- 2026-12-19 — Choice: T3, needs unverified here (submodule empty): h5py for real_reach/residual/compare checks; pyspacemouse for spacemouse test; torch, zmq, cv2, pandas, plotly, omegaconf, stable_baselines3 for residual executor; zmq, cv2, pandas for baseline check.
- 2026-12-19 — Choice: T3, CLAUDE.md: single-file commands kept as "each runs alone too"; needs summary in the Tests section; ENTRYPOINTS row at top of the offline-test table.
- 2026-12-19 — Verification 1 FAIL (1 gap: pyspacemouse need missing on two rollouts entries); lead said fix. R1 accepted (band: scout): pyspacemouse added; no other needs missing; dynamixel_sdk lazy in lerobot v0.5.1.
- 2026-12-19 — Choice: R1, run_all.py: try/except Exception import guards treated like ImportError guards; dynamixel_sdk not listed.
