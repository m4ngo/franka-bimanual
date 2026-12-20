---
slug: test-suite-fixes
status: done   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-19
---

# Fix the failing checks and finish the test suite

**Idea:** `IDEA.md`. **Map:** `MAP.md` (detail in `docs/maps/tests-and-checks.md`).

## Open Questions

None.

## Watch List

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|

## Decision Log

Append-only. A reversal is a new entry superseding the old, never an edit.

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Mode is thorough. | User picked it. | user |
| 2 | stable_baselines3 need becomes a path need into `sysid/multi-fast/stable-baselines3/`; nothing is pip-installed. | It is a submodule folder; upstream's pip package lacks `FAST` (`reach_residual.py:45`). | defaulted |
| 3 | `test_osc_stack.py` signals skipped tests with a dedicated exit code that `run_all.py` maps to SKIP (with the reasons); its own `main()` counts them as skips. | The runner reads only exit codes; parsing output is fragile. | defaulted |
| 4 | The LIBERO check gets a need that reads LIBERO's config (path from `LIBERO_CONFIG_PATH`, else `~/.libero/config.yaml`) by hand and skips naming the stale path and the fix when it points outside `sysid/multi-fast`. | Runner is stdlib only; fail early with a clear reason instead of late in `sim_env.py`. | defaulted |
| 5 | Coverage tests for `leading_trim` and `policy/common` are added with full-venv + submodule needs, so they skip elsewhere and run on the workstation. | They import the robot package and multi-fast at module top. | defaulted |
| 6 | Parallel runs keep the `after` ordering and one shared tmp dir; checks with fixed ports run one at a time. Default worker count is the CPU count; `--jobs 1` gives the old serial run. | Same results as serial; avoids the ZMQ port clash. | defaulted |
| 7 | Register `tests/check_setup_workstation.py` in `run_all.py`. | An unregistered check file is meant to fail the run. | defaulted |
| 8 | Keep the SpaceMouse at 0.03 m / 0.1 rad per step at full stick. Tests and docs read the scale from config and require it to be at most `torque.delta.pos_max_m` / `rot_max_rad`; the "equals one policy action" claim is reworded in teleop.yaml, CLAUDE.md and spacemouse.py. | User chose the slower teleop feel used since 6bc2186. | user |
| 9 | The build sets up this machine to run the checks: `operate/setup_workstation.sh --no-baselines` and `git submodule update --init sysid/multi-fast`; verification runs the suite here. | So the torque-check fix and the sim-dependent checks are confirmed by running, not by reading. | user |
| 10 | Overlap with a368325c7f97: keep the plan as it is. That thread (output folders) edits `check_libero_sim_rollout.py`, `sysid/lerobot_to_hdf5.py` and adds `tests/check_runs_offline.py`; whichever merges second reconciles (moves its new check into a `*_tests/` folder and registers it). Not asked: that thread is already finished. | moot: finished | defaulted |
| 11 | `--jobs` defaults to `min(cpu_count, 4)` with BLAS threads capped at 1 per check; the LIBERO need checks only the four keys the sim uses. | Same results as serial; no skip from an unused key. | review-round-1 |

## Spec

How one check is judged after this plan (S3, S4, S5, S7):

```mermaid
flowchart TD
  A[pick the next check whose prerequisites are done] --> B{everything it needs is present?<br/>modules, submodule, paths, LIBERO config}
  B -- no --> S[SKIP, with the reason]
  B -- yes --> C{runs alone?}
  C -- yes --> D[wait until nothing else is running, then run it]
  C -- no --> E[run it beside up to N-1 others]
  D --> F{exit code}
  E --> F
  F -- 0 --> P[PASS]
  F -- 77 --> S
  F -- other --> X[FAIL, last 40 lines shown]
  P --> Z[summary in layer order]
  S --> Z
  X --> Z
  Z --> G{any FAIL, or any SKIP with --strict?}
  G -- yes --> H[exit 1]
  G -- no --> I[exit 0]
```

Background for every item: `MAP.md` and `docs/maps/tests-and-checks.md` (line numbers there
are at `668501c`). No repo law file exists (`CONTRIBUTING.md` absent at all three paths).
CLAUDE.md's rules apply: no constant defined twice, no hardcoded environment constant,
every tuning knob pinned in the parity harness, no emojis, sparse docs. No controller,
safety or teleop *behaviour* changes in this plan.

### S0. Environment for running the checks (build prerequisite, Decision 9)

Not a repo change. Before any worker runs a check, the sub-lead sets up this machine once:
`git submodule update --init sysid/multi-fast` (recursive if the submodule has its own
submodules), then `operate/setup_workstation.sh --no-baselines`, which builds `<repo>/.venv`
(gitignored). Each worker copy also needs `sysid/multi-fast` checked out (submodule init in
that copy). Checks run with that venv's python; `run_all.py`'s child `PYTHONPATH` already
puts the running copy's packages first. The multi-fast venv, `~/libero_data` and
`~/franka_data/baseline_prep` are **not** set up here, so `check_libero_sim_rollout.py`
still skips on this machine; that is expected. If setup fails for a reason an agent cannot
fix (network, a missing system library), the sub-lead reports it to the lead rather than
skipping the validation.

### S1. SpaceMouse scale (Decision 8)

- `config/teleop.yaml` keeps `translation_scale: 0.03`, `rotation_scale: 0.1`. Rewrite the
  comment at `:19-22`: full deflection is one per-step delta of `translation_scale` /
  `rotation_scale`, which must not exceed osc_pose.json's `output_max`
  (`torque.delta.pos_max_m` / `rot_max_rad`); the rig runs below it for a gentler feel.
- `tests/control_tests/test_spacemouse_action.py`: the three failing tests
  (`test_full_deflection_equals_one_normalized_policy_action`,
  `test_absolute_mode_integrates_the_same_deltas`, last assert of
  `test_ee_pos_target_cannot_run_away_from_the_arm`) compute the expected step from the
  configured scales (the SpaceMouse config object's `translation_scale` / `rotation_scale`,
  read through the config, never a literal) and additionally assert
  `translation_scale <= DELTA_POS_MAX` and `rotation_scale <= DELTA_ROT_MAX`. Rename the
  first test so its name no longer claims equality. Other tests in the file are unchanged
  unless they fail at 0.03 / 0.1.
- Reword the equality claim in `CLAUDE.md` (SpaceMouse bullet "Full deflection is exactly a
  normalized ±1 policy action") and in `spacemouse.py`'s docstring (`:13-17`, defaults
  0.05 / 0.5) and comment (`:180`, "1.0 m/s at the defaults"; at 0.03 and 20 fps it is
  0.6 m/s; state it in terms of `translation_scale × fps`, not a number).
- Same rewording for the per-tick speed claims in `config/teleop.yaml:41-47` ("advances it
  0.05 m per tick at 20 Hz") and `CLAUDE.md`'s windup paragraph ("ran the goal away at
  1.0 m/s"): say `translation_scale` per tick, i.e. `translation_scale × fps`. The
  `max_lead` values themselves do not change. `CLAUDE.md`'s `torque.delta.*` line (±0.05 m /
  ±0.5 rad) is about the policy delta and stays.

### S2. End-to-end torque check (`tests/control_tests/check_osc_e2e.py`)

- Goal: on the default synthetic path (no `--live`), every trial prints `OK` and the file
  ends `END-TO-END EQUIVALENT`, exit 0, with the existing tolerance (`err/scale < 1e-6`)
  unchanged.
- Pin both sides the way `test_osc_stack.py` does: set the robosuite controller's
  `initial_joint` to the trial's `q` (as `test_osc_stack.py:420` does); construct our
  `OSCTorqueController` with `lambda_rcond=0.0`, and pass `uncouple_pos_ori` and
  `cross_coupling_compensation` explicitly to match the robosuite side (true / off), so
  a yaml edit cannot change what is compared.
- If a mismatch remains after those pins, the worker finds the cause by reading robosuite's
  source in `sysid/multi-fast` and fixes the harness. It must not change
  `osc_torque_controller.py`, `pylibfranka_control.py` or `config/control.yaml`; if the cause
  is a real controller divergence, it reports to the sub-lead, which tells the lead.
- Add a negative trial: after the equivalence trials, one fixed trial (its own
  `np.random.default_rng` seed for the state; `dpos_n = [0.5, -0.5, 0.5]`,
  `drot_n = [0.3, 0.3, -0.3]`, `a_kp = a_kd = 0`, so kp is 150, well under the clip) with
  our side's `kp` scaled by 1.01, via a new `our_pipeline(..., kp_scale=1.0)` parameter
  applied to `kp` after `resolve_gains`. It must report a mismatch; if it does not, the check
  fails ("check is insensitive"). This proves the check can fail when the controller changes.
- When the negative trial mismatches as required, print the line `NEGATIVE TRIAL DETECTED`;
  otherwise print `NEGATIVE TRIAL NOT DETECTED: check is insensitive` and fail. The
  negative trial is never added to the equivalence `fails` list.
- The exit code is non-zero on any equivalence mismatch or an undetected negative trial
  (verify the current behaviour; fix if not).

### S3. Honest skip counts (Decision 3)

- Convention, documented in `tests/README.md`: a check that skips exits with code **77**
  and prints one line per reason, each starting `SKIP: `. `run_all.py` maps exit 77 to SKIP
  (so `run_entry` returns a PASS/FAIL/SKIP outcome, not a bool) and uses those lines as the skip reason (first 3 lines, joined with `; `; if none, the
  reason is `the check reported a skip`). Any other non-zero code stays FAIL.
- `tests/control_tests/test_osc_stack.py` `main()`: a test returning a string starting
  `skipped:` is counted as skipped, not passed. The summary reads
  `<p>/<n> passed, <k> skipped` (or `<p>/<n> passed` when k is 0). If any test failed, exit 1
  as today; else if any skipped, print `SKIP: <k> of <n> tests skipped: <reason>` and exit 77;
  else exit 0. Apply the same rule to `test_spacemouse_action.py`'s `main()` if it shares the
  pattern (it prints returned notes; no `skipped:` strings today).
- A whole check counted SKIP because some of its tests skipped is intended: the reason
  says how many.

### S4. `--strict`

- `python tests/run_all.py --strict` exits 1 when any check FAILs **or** SKIPs (registry
  needs, a missing `after` prerequisite, or exit 77). Without the flag, behaviour is
  unchanged: exit 1 only on FAIL. The summary line ends with `(strict: skips count as
  failures)` when the flag is set and at least one check skipped. `--list` is unaffected.

### S5. Parallel runs (Decision 6)

- New `--jobs N` (default `min(os.cpu_count(), 4)`, minimum 1). When N > 1, `child_env()`
  sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 for each check
  unless already set in the caller's environment, so parallel numpy checks do not
  oversubscribe the CPU and hit timeouts a serial run would not. `--jobs 1` is the old serial run,
  in the same order.
- An entry runs only once every entry named in its `after` has finished; if a
  prerequisite did not PASS, the dependant SKIPs exactly as today.
- New `Entry` field `serial: bool = False`. Serial entries run one at a time, after all
  non-serial entries have finished, with nothing else running. Mark serial:
  `rollouts_tests/check_baseline_rollout_offline.py` (fixed ZMQ ports 5701+, timing),
  `rollouts_tests/check_residual_executor_offline.py` (`--rtc` timing). A worker that finds
  another check with a fixed port or wall-clock timing assert marks it serial too and lists
  it in its report.
- Shared state (`results`, `counts`, skip reasons) is only written from one thread, or
  under a lock. Each check's output is captured and printed whole when it finishes
  (`-v` prints the captured output then), so lines from two checks never interleave. The
  per-check result line is printed as each finishes; the final summary is in registry/layer
  order and identical in content to a serial run's.
- Timeouts and process-group kill on timeout work per check as today.
- `KeyboardInterrupt` kills every running check's process group before exiting.

### S6. stable_baselines3 need (Decision 2)

In `REGISTRY`, replace `("module", "stable_baselines3")` for
`check_residual_executor_offline.py` with a path need on
`sysid/multi-fast/stable-baselines3/stable_baselines3/__init__.py` (repo-relative; extend
the path need to accept repo-relative paths if it only handles `~/`). Its skip reason names
the submodule. Audit the check's other `add_to_path` imports for the same mistake and fix
any found the same way. Do not add stable_baselines3 to `requirements.txt` or the setup
script.

### S7. LIBERO config need (Decision 4)

- New need kind `("libero_config",)` added to `check_libero_sim_rollout.py`'s needs, after
  the existing ones. Implemented in `missing_need` and `describe_needs`, and in the need
  comment at `run_all.py:38`. Stdlib only.
- Config file: `$LIBERO_CONFIG_PATH/config.yaml` if that variable is set, else
  `~/.libero/config.yaml`. The worker confirms the exact lookup against LIBERO's source in
  `sysid/multi-fast/LIBERO` and matches it; if it differs from this, follow LIBERO's source
  and note it in the report.
- Missing file: skip, `LIBERO has no config at <path>; run LIBERO once in
  sysid/multi-fast/.venv to create it`.
- Parse it line by line as `key: value` (ignore blank lines and `#` comments; strip quotes).
  Check only the keys the sim check needs: `benchmark_root`, `bddl_files`, `init_states`,
  `assets` (confirm these names against LIBERO's source; other keys such as `datasets` are
  ignored, since a working install often lacks them). A required key that is absent, or
  whose path does not exist, skips with
  `LIBERO's config <file> has <key>: <path>, which does not exist; point it under
  <repo>/sysid/multi-fast/LIBERO/` (the first such key only). A file that cannot be parsed
  this way skips with a reason saying so, never a crash.
- The logic lives in one function, `libero_config_problem() -> str | None` (None when
  fine), which `missing_need` calls; Validation 6 calls it directly.
- This need does not edit the config file.

### S8. Register the setup check (Decision 7)

`git mv tests/check_setup_workstation.py tests/repo_tests/check_setup_workstation.py`,
update the paths it computes from its own location (`SCRIPT = parents[1]/operate/...` at
`:9` becomes `parents[2]`; recheck `root = SCRIPT.parents[1]` at `:57`), register it in
`REGISTRY` (layer `repo`, no needs), and list it in `tests/README.md`.

### S9. Deeper coverage (Decision 5)

New files, each a plain script with a `main()` that runs its `test_*` functions and exits
0 / 1 (77 if it skips internally), registered with the needs given. Expected values are
computed by hand in the test (known inputs with known answers), never by calling the
function under test a second way.

| File | Covers | Needs |
|---|---|---|
| `tests/rollouts_tests/test_force_log.py` | `rollouts/baselines/force_log.py` `force_stats`, `note`, `force_attrs` | numpy |
| `tests/rollouts_tests/test_sail_schedule.py` | `ScheduledPlan`: raises below 4 rows; `pose(t)` hits each row at its time; `velocity(t)` matches a finite difference of `pose`; `index_at(t)` and `entry` at and between rows | numpy, scipy |
| `tests/viz_tests/test_sysid_plot_common.py` | `compute_trajectory_errors` on two synthetic trajectories with a known position offset and a known rotation; `resolve_world_frame_offset`; a figure smoke test writing `save_comparison_html` into a temp dir and checking the file is non-empty HTML | numpy, scipy, plotly, yaml |
| `tests/sysid_tests/test_leading_trim.py` | `sysid/lerobot_to_hdf5.py` `leading_trim`, `steps_over_qvel_limit` (limit read from config, not a literal) | submodule + ROBOT_PKG + h5py |
| `tests/policy_tests/test_policy_common.py` | `policy/common.py` `canonical_rotvec` (sign/hemisphere rule), `pos_rotvec_gripper`, `parse_image_size` | submodule + ROBOT_PKG + h5py |

If a function's behaviour turns out ambiguous, the test pins what the code does today and
says so in a one-line comment; no production code changes in S9.

### S10. Docs

`tests/README.md`: `--strict`, `--jobs`, the exit-77 convention, the `serial` field, the
`libero_config` need, and the new tests. `CLAUDE.md` Tests section: the two new flags in
the flags list. `config/README.md` only if it repeats the SpaceMouse equality claim.

### Out of scope

The workstation's LIBERO config file itself (the user fixes it; S7 only reports it);
hardware tests; pytest; CI; any controller, safety or teleop behaviour change.

### Validation

Run on this machine with `.venv/bin/python` after S0:

1. `.venv/bin/python tests/control_tests/test_spacemouse_action.py` exits 0.
2. `.venv/bin/python tests/control_tests/check_osc_e2e.py` prints `END-TO-END EQUIVALENT`
   and `NEGATIVE TRIAL DETECTED`, exits 0.
3. `.venv/bin/python tests/control_tests/test_osc_stack.py` exits 0 with the multi-fast
   `cfg/` present. Then temporarily rename `sysid/multi-fast/cfg/fast_default.yaml` (robosuite
   stays present) so `_sim_controller_block` returns None: it reports the tests that return `skipped:` as skipped and exits 77,
   and
   `.venv/bin/python tests/run_all.py --layer control` reports it as SKIP with that reason.
   Restore the file afterwards.
4. `.venv/bin/python tests/run_all.py --jobs 1` and `.venv/bin/python tests/run_all.py`
   give the same PASS/FAIL/SKIP for every check; neither run has a FAIL. Expected SKIPs on
   this machine are only the LIBERO check (multi-fast venv and data absent) and anything
   whose need this machine genuinely lacks, each with a reason.
5. `.venv/bin/python tests/run_all.py --strict` exits 1 here (the LIBERO check skips);
   `.venv/bin/python tests/run_all.py --strict --layer config` exits 0.
6. LIBERO need, calling `libero_config_problem()` directly (import `tests/run_all.py`
   from a short script) with `LIBERO_CONFIG_PATH` pointed at a temp dir:
   (a) no `config.yaml` there: the reason names the missing file;
   (b) `config.yaml` whose `benchmark_root` is `/home/franka/franka_ws/multi-fast/LIBERO/libero/libero`:
   the reason names `benchmark_root` and that path;
   (c) all four required keys pointing at existing temp dirs and a `datasets` key pointing
   at a missing path: returns None.
7. `.venv/bin/python tests/run_all.py --list` shows `check_residual_executor_offline`'s
   stable_baselines3 need met when the submodule is checked out.
8. Each new S9 file exits 0 when run directly.
9. `.venv/bin/python tests/run_all.py --layer repo` passes (layout and doc refs, including
   the moved setup check).
10. `git diff --stat main -- robot/lerobot_robot_bimanual_franka config/control.yaml`
    shows no change to `osc_torque_controller.py`, `pylibfranka_control.py`, `safety.py`
    or `control.yaml`.

## Accepted Risks

| Risk | Why accepted | Round |
|------|--------------|-------|

## Review Rounds

### Round 1 — 2026-12-19

**Lanes:** claude / one reviewer, both lenses; cross-family: no.

**Changed since Round N-1:** n/a (first round — whole Spec in scope)

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| R | major | Validation 6 cannot reach the LIBERO reason via `--list` (earlier needs unmet here). | upheld | V6 calls `libero_config_problem()` directly for all three cases. |
| R | major | S7 would skip on an irrelevant missing key such as `datasets`. | upheld | S7 checks only `benchmark_root`, `bddl_files`, `init_states`, `assets`. |
| R | minor | Parallel BLAS checks can hit timeouts a serial run would not. | upheld | Default `--jobs` capped at 4; thread caps set to 1 per check when N > 1. |
| R | minor | `MULTIFAST_DIR` is not an env var; V3 route unclear. | upheld | V3 renames `cfg/fast_default.yaml` temporarily. |
| R | minor | Negative trial has no output line. | upheld | `NEGATIVE TRIAL DETECTED` / `... NOT DETECTED`; kept out of `fails`. |
| R | minor | S8 `bash` need kind does not exist; moved file's paths. | upheld | No needs; `parents[1]` -> `parents[2]` named. |
| R | minor | Stale 0.05 m/tick and 1.0 m/s claims in teleop.yaml:41-47 and CLAUDE.md. | upheld | Added to S1. |
| R | minor | docs/maps still say the setup check is unregistered. | declined | Maps record the commit they were checked against and are refreshed by the next mapper; not a Spec deliverable. |

### Round 2 — 2026-12-19

**Lanes:** claude / one reviewer, both lenses; cross-family: no.

**Changed since Round 1:** S1 (teleop.yaml:41-47 and CLAUDE.md windup wording), S2 (negative-trial output line), S5 (`--jobs` default and BLAS thread caps), S7 (only four keys; `libero_config_problem()`), S8 (no needs; path fix), Validation 2, 3 and 6.

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| R | minor | Negative trial does not name the trial or how the kp scale is injected. | upheld | Fixed trial with nonzero deltas and kp 150; `kp_scale` parameter on `our_pipeline`. |
| R | minor | Validation 3 fixes the skip count at 2. | upheld | Reworded to "the tests that return `skipped:`". |
| R | minor | `run_entry` needs a three-way outcome. | upheld | Stated in S3. |
| R | minor | A partial skip makes the whole of `test_osc_stack.py` one SKIP. | declined | Intended (S3, Decision 3); the reason gives the count. |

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
| T1 | SpaceMouse scale tests and docs (S1) | config/teleop.yaml comments, test_spacemouse_action.py, spacemouse.py comments, CLAUDE.md SpaceMouse text | standard / claude-sonnet-5-5 | | V1, V10 | done |
| T2 | e2e torque check pins and negative trial (S2) | tests/control_tests/check_osc_e2e.py | standard / claude-sonnet-5-5 | | V2 | done |
| T3 | tricky: runner: exit 77, --strict, --jobs, serial, stable_baselines3 need, libero_config need, move setup check, README/CLAUDE.md flags (S3 runner, S4-S8, S10) | tests/run_all.py, tests/README.md, tests/repo_tests/check_setup_workstation.py, CLAUDE.md Tests flags line | standard / claude-sonnet-5-5 | | V4-V7, V9 | done |
| T4 | test_osc_stack skip counting, exit 77 (S3) | tests/control_tests/test_osc_stack.py | standard / claude-sonnet-5-5 | | V3 | done |
| T5 | baseline rollout check without a GPU encoder (new, found in S0 baseline run) | tests/rollouts_tests/check_baseline_rollout_offline.py | standard / claude-sonnet-5-5 | | check exits 0 | done |
| T6 | New coverage tests (S9) and their registration and README listing; after T3 | five new test files, REGISTRY rows in tests/run_all.py, README listing | standard / claude-sonnet-5-5 | wc-43929e2cc02b-worker-6 | V8 | done |

Session id = the `thread_id` of a `codex exec` lane, so remediation can resume it.

## Log

Ready check 2026-12-19: hub and machine service answer (`session list`); Claude CLI 2.1.353 installed and running this lead; Codex not used; 930 GB free for the S0 venv and submodule. Ready.

Free-form running notes: deviations discovered mid-implementation, scope events,
anything a future session needs that fits nowhere above.

- 2026-12-19 - S0 done: submodules sysid/multi-fast (robosuite, stable-baselines3, LIBERO), policy/sail, policy/bspline_policy checked out; setup_workstation.sh --no-baselines ok (PyGObject skipped, system libs absent; FRAMOS and ARV skipped). plotly is in no requirements file and was missing, so the venv got `uv pip install plotly` (7.2.0); noted for the lead. Baseline run: 16 passed, 3 failed (spacemouse, e2e, check_baseline_rollout_offline), 2 skipped. The third failure is new: lerobot picks h264_nvenc with no libcuda here; added as T5. T6 added for S9.
- 2026-12-19 - T1 accepted (band: scout): scout read; I restored the axis/sign pin (dp[0]==ts, dr[0]==rs) the worker had loosened to norm/abs.
- 2026-12-19 - Choice: T1, test_full_deflection: worker used norm/abs instead of per-axis (reverted by me); run-away test asserts only the translation bound; reword uses 'one configured step'.
- 2026-12-19 - T5 accepted (band: scout, 10 lines).
- 2026-12-19 - Choice: T5, check_baseline_rollout_offline: also reads the dataset back with video_backend=pyav because torchcodec cannot load FFmpeg libs here.
- 2026-12-19 - T2 accepted (band: scout, 53 lines; I read the diff and re-ran the check after merge: EQUIVALENT, NEGATIVE TRIAL DETECTED, exit 0).
- 2026-12-19 - Choice: T2, check_osc_e2e: negative-trial label text is fixed 'kp x1.01'; tolerance unchanged (err divided by max(|tau|,1)); robosuite side factored into _robosuite_tau.
- 2026-12-19 - T4 accepted (band: scout, 23 lines).
- 2026-12-19 - Choice: T4, test_osc_stack main: SKIP line strips the 'skipped:' prefix and de-duplicates reasons; skipped tests print SKIP not PASS.
- 2026-12-19 - T3 accepted (band: self, 288 lines; I read tests/run_all.py in full; full suite after merge: 21 passed, 0 failed, 1 skipped (LIBERO), 1m25s).
- 2026-12-19 - Choice: T3, run_all: --jobs 1 runs serial entries last; -v prints output at finish; path need takes an optional custom reason; Ctrl-C exits 130; libero parser treats colon-less/indented lines as unparseable; an absent required key skips with 'has no <key> entry'.
- 2026-12-19 - T6 dispatched; worker queued by the hub until 2026-12-20T02:20Z (capacity). Lead said wait. Note for result: fresh setup lacks plotly, so plotly checks skip there (requirements.txt left alone by lead's decision).
- 2026-12-19 - T6 accepted (band: bigger-scout, 482 lines, scout read). Weak spots noted, not blocking: sysid_plot_common measured-offset test builds eef via franka_fk_chain (FK not hand-derived); index_at/entry(2.3) float-rounding dependent; no internal 77 path in the five files.
- 2026-12-19 - Choice: T6, extra coverage beyond S9 (start/end/clamps, axis_ref, truncation, saturation, short-path window), README gets a 'Unit coverage checks' section, parse_image_size pinned case-insensitive.

2026-12-20: verification skipped at the user's instruction (no verifier capacity until ~Dec 23; the app would not let them change the setting). Build's own run: 26 passed, 0 failed, 1 skipped (LIBERO). Plotly is in no requirements file; a fresh setup skips the plotly checks.
