# Map: the offline test suite, the runner, what each check needs

Checked against: `668501c` (origin/main, 2026-12-19, after the test-suite and workstation-setup merges). Covers: `tests/run_all.py`, `tests/*_tests/`, `tests/check_setup_workstation.py`, `tests/README.md`, `config/teleop.yaml`, the SpaceMouse package, `sysid/multifast.py`, and the pure modules named under "Coverage candidates". Replaces the pre-test-suite version (checked against `a31905e`, which listed `tests/*.py` at the top level and had no runner).

## What this machine could and could not run

This worktree machine cannot run the suite: system Python 3.10.12, no `~/.venv`, no repo `.venv`, no `~/franka_ws`, no `~/.libero`, empty submodules (`sysid/multi-fast` is empty). I ran nothing from `tests/`. Everything below about test behaviour comes from reading code and git history, and says so where it is a guess.

## How the runner works (`tests/run_all.py`, 330 lines)

```
parse args (--layer, --list, -v)            :239-250
  -> pick REGISTRY entries, sorted by LAYER_ORDER           :251-253
  -> probe modules: one child per interpreter, find_spec()  :124-161
  -> missing_need(entry): first unmet need -> SKIP (reason) :164-183
  -> no `after` prerequisite passed -> SKIP                 :276-281
  -> run entry as its own process, kill group on timeout    :207-236
       exit 0 = PASS, anything else = FAIL (+ last 40 lines)
  -> unregistered test_*/check_* in tests/*_tests/ = FAIL   :194-204, :314-316
  -> "N passed, M failed, K skipped", skips grouped by reason :319-325
  -> exit 1 if any FAIL, else 0 (skips never change it)     :326
```

- The needs registry is `REGISTRY` (`:71-103`), a list of `Entry(layer, file, needs, args, timeout, interpreter, after)` (`:52-60`). A need is `("module", name)`, `("submodule",)`, `("interpreter", path)` or `("path", "~/...")` (`:38`). `SUBMODULE` is true only if `sysid/multi-fast/robosuite/robosuite/__init__.py` exists (`:33`, `:175`). `ROBOT_PKG` is `numpy, scipy, yaml, lerobot, rpyc` (`:48`).
- A check passes if its process exits 0. The runner reads nothing from the check's output. Skips are counted separately and never fail the run. There is no `--strict`.
- Counting: `counts` has PASS/FAIL/SKIP (`:270`); a skip inside a child process is invisible to the runner (see "skipped: ..." below).
- `--strict` would need: a flag in `main()` (`:244`), and a change at `:326` to `return 1 if counts["FAIL"] or (a.strict and counts["SKIP"]) else 0`. `--list` (`:259-266`) prints state but never exits non-zero.
- Parallel runs would need: replace the serial loop at `:303-310` with a pool; `execute()` is recursive for `after` (`:276-281`) and writes shared dicts (`results`, `counts`, `skips`), so it needs a lock or a two-phase plan; output ordering and `-v` streaming (`:228-229`) interleave. `viz/check_reach_compare_offline` depends on `rollouts/check_real_reach_offline` via `after` (`:99-101`) and both share the one `{tmp}` dir (`:84`, `:100`), so that pair must stay ordered.
- Collisions for parallel runs (found by grep of `tests/*/*.py`):
  - `rollouts_tests/check_baseline_rollout_offline.py` binds fixed ZMQ ports: `--base-port` default 5701 (`:1309`), and the sub-checks use `base`, `base+10`, `base+20` (`:1338-1342`) plus offsets up to +4 inside each (`:925-1146`), so ports 5702-5704, 5711-5715, 5721-5723 get bound (`tcp://*:{port}`, `:175`). A second run_all, or another process on those ports, would fail to bind. Inside one run_all only this check uses them.
  - `control_tests/test_grippers.py:278` binds port 0 (an OS-picked free port): safe.
  - Temp dirs: baseline check uses `tempfile.mkdtemp` (`:394`, `:1320`); `check_residual_executor_offline`, `test_rollout_summary` use `TemporaryDirectory`: safe. Only the real_reach/compare pair shares `{tmp}`.
  - `rollouts_tests/check_libero_sim_rollout.py` reads `~/libero_data` and `~/franka_data/baseline_prep` (`:42-43`), read only.
  - Not checked: whether any check writes under `~/` or the repo (I did not read every check end to end).
- `tests/check_setup_workstation.py` is at `tests/` root, not in a `*_tests/` folder, and is **not in `REGISTRY`**, so `run_all.py` neither runs it nor flags it (`unregistered()` globs only `*_tests`, `:198`). `tests/README.md` also does not list it. It runs `operate/setup_workstation.sh --dry-run` and is stdlib only (`:1-12`).

## Registry today

| Layer | Check | Needs (as registered) |
|---|---|---|
| repo | `check_layout.py` | none |
| repo | `check_doc_refs.py` | submodule |
| config | `test_config.py` | yaml, numpy, scipy |
| control | `test_osc_stack.py`, `test_spacemouse_action.py` | submodule + ROBOT_PKG (+ pyspacemouse), timeout 1200 |
| control | `test_grippers.py` | ROBOT_PKG |
| control | `check_osc_parity.py`, `check_osc_e2e.py` | submodule + ROBOT_PKG |
| calibration | `test_camera_calibration_math.py` | cv2, numpy, scipy, yaml |
| policy | `test_policy_helpers.py` | none |
| rollouts | `check_reach_workspace.py` | ROBOT_PKG |
| rollouts | `check_real_reach_offline.py` | submodule + ROBOT_PKG + h5py |
| rollouts | `check_baseline_rollout_offline.py` | ROBOT_PKG + zmq, cv2, pandas, pyspacemouse |
| rollouts | `check_residual_executor_offline.py` | submodule + ROBOT_PKG + torch, zmq, cv2, pandas, plotly, omegaconf, **stable_baselines3**, h5py, pyspacemouse |
| rollouts | `check_libero_sim_rollout.py` | interpreter `sysid/multi-fast/.venv/bin/python`, `~/libero_data`, `~/franka_data/baseline_prep`, submodule, modules probed in that interpreter |
| sysid | `test_identify_bias.py`, `test_identify_payload.py` | ROBOT_PKG |
| sysid | `test_excite_panda.py` | submodule + numpy, yaml, cv2, h5py, tqdm, plotly, scipy |
| sysid | `test_panda_traj.py` | numpy |
| viz | `check_reach_compare_offline.py` | submodule + ROBOT_PKG + plotly, h5py; after real_reach |
| viz | `test_rollout_summary.py` | numpy, cv2 |

Hardware tools stay beside their code and are not in the suite: `operate/check_*`, `calibration/check_camera_calibration.py`, `rollouts/residual/check_ee_vel.py`, `policy/check_policy_server.py`, `policy/check_rtc_sampler.py` (`tests/README.md`).

## Problem 1: test_spacemouse_action fails because the scales were lowered

- `config/teleop.yaml:23-24` is `translation_scale: 0.03`, `rotation_scale: 0.1`. `config/control.yaml:208-209` is `torque.delta.pos_max_m: 0.05`, `rot_max_rad: 0.5`. The tests compare against the latter (`DELTA_POS_MAX`/`DELTA_ROT_MAX`, `osc_torque_controller.py:67-68`).
- **History:** commit `6bc2186` (2026-10-02, "Tillicum scripts...") changed `translation_scale` 0.05 -> 0.03 and `rotation_scale` 0.5 -> 0.1 in `teleop.yaml`. Nothing else was updated: the yaml comment at `:19-22` still says "These are robosuite osc_pose.json's output_max ... full deflection is exactly a normalized +/-1 policy action", the code and docs below still say it, and the tests still assert it. So the rig was retuned on purpose and the claim and tests were left behind. Rotation is off by 5x (0.1 vs 0.5), position by 1.67x.
- Tests that assert the equality (my reading; not run, no venv): `test_full_deflection_equals_one_normalized_policy_action` (`:65-73`, position and rotation), `test_absolute_mode_integrates_the_same_deltas` (`:320-340`, expected step is `DELTA_POS_MAX`/`DELTA_ROT_MAX`), `test_ee_pos_target_cannot_run_away_from_the_arm` (last assert `:387`, `step == DELTA_POS_MAX`; its lead-cap asserts at `:366-377` do not depend on it). These are the three the brief names. The other tests divide by `DELTA_*_MAX` on both sides (`:163`, `:199`, `:252`) or only assert `<=` (`:159-160`), so they hold at any scale <= max (inferred, not run). Fixing only translation to 0.05 would leave rotation failing; both must be settled.
- Every place that assumes scale == output_max:
  - `CLAUDE.md:399-401` ("Full deflection is exactly a normalized ±1 policy action (`translation_scale` / `rotation_scale` are osc_pose.json's `output_max`)"); `CLAUDE.md:523` ("advances its target `translation_scale` per tick") is about the integrator and is true at any value.
  - `config/teleop.yaml:19-22` (comment).
  - `robot/lerobot_teleoperator_spacemouse/.../spacemouse.py:13-17` (docstring says defaults are 0.05 m / 0.5 rad) and `:180` ("1.0 m/s at the defaults": at 0.03 and 20 fps it is 0.6 m/s).
  - `config_spacemouse.py:32-37` reads the yaml via `_sm(...)` with no default of its own, so the yaml is the only value.
  - `tests/control_tests/test_spacemouse_action.py:66,144,158,349-351`.
  - Code that uses the scale: only `spacemouse.py:312,316` (`delta_pos = lin_norm * translation_scale`). `clip_delta` (`osc_torque_controller.py:325-326`) clips at the control.yaml max, so a smaller scale just never reaches it.
- Decision for the lead, not mine: either restore 0.05/0.5 in the yaml (behaviour change on the rig), or keep 0.03/0.1 and make the tests and docs say "scale <= output_max" and compute the expected step from `cfg.translation_scale`. The yaml comment says raising past 0.05/0.5 "only saturates earlier", which fits the second.

## Problem 2: check_osc_e2e.py disagrees with robosuite on every trial

Both `check_osc_e2e.py` and `test_osc_stack.py` compare this stack's controller with robosuite's real `OperationalSpaceController`. They differ in how carefully each side is pinned. I could not run either (no submodule), so the cause below is ranked by reading, not measured.

| Pin | `test_osc_stack.py` | `check_osc_e2e.py` |
|---|---|---|
| rig tuning knobs (`kp/kd_*_scale`, fudges, noise) via `_SIM_PARITY_KNOBS` (`test_osc_stack.py:261-271`) | pinned at sim values | not used: `our_pipeline` (`:105-129`) builds `OSCTorqueController` directly, no robot config, so tuning (`friction_kc` etc.) cannot reach it. Not a cause. |
| `lambda_rcond` | pinned 0.0 (`make_session`, `:305-331`) | **not pinned**: `OSCTorqueController(num_joints=7, ee_force_max=inf, ee_moment_max=inf)` (`:121`) takes the default `LAMBDA_RCOND` = `control.yaml osc.lambda_rcond` = 0.005 (`:196`, `osc_torque_controller.py:79`) |
| `cross_coupling_compensation` | pinned off | not pinned: default from yaml (`control.yaml:176` is `false`, so equal today by luck of the yaml) |
| `uncouple_pos_ori` | passed explicitly | not pinned: default from yaml (`:136`, true), robosuite side is hard-coded true (`:176`) |
| nullspace reference | `ctrl.initial_joint = case["q"]` on the robosuite side (`:420`) | **robosuite side never sets `initial_joint`** (`RealStateOSC`, `:84-111`; `run` at `:164-181`); ours is given `state["q"]` as `initial_joint` (`:125`) |
| torque/Coriolis, M, J | same | same |

- Most likely cause (hypothesis): the nullspace term. `test_osc_stack` had to set `initial_joint` on the robosuite side explicitly; `check_osc_e2e` did not, and gives our side `q` as the reference. If robosuite's `initial_joint` is left as `None` or at a different value, the nullspace posture/damping torque differs by amounts of the order seen (0.3-12 Nm on random 7-joint states, mass matrix `A A^T + 1.5 I`). Cheapest check on the workstation: set `rs.initial_joint = state["q"]` after construction and rerun; if the error drops to ~1e-12 that is the whole story. I could not read robosuite's `osc.py`/`base_controller.py` (empty submodule), so what `initial_joint` defaults to there is unverified.
- Second candidate: `lambda_rcond` 0.005. CLAUDE.md says it only matters with `uncouple_pos_ori: false`, and e2e uses true, so this is unlikely to explain all 8 trials. Pin it to 0.0 anyway.
- The file was last changed only by layout moves (`git log`: `f38ce43`, `fc3f7a9`, `abfe381`); its logic predates the nullspace/conditioning/cross-coupling work that `test_osc_stack` tracked. So it likely went stale rather than regressed.
- `--live` (`:144-165`) reads a state off `192.168.3.10:18812`: hardware. Not to be run offline; the default `synthetic_state` path is offline.

## Problem 3: "skipped" tests count as passes

- `test_osc_stack.py:509` and `:536` (`test_gain_constants_match_the_sim_controller_config`, `test_default_kp_matches_the_sim_plant`) `return "skipped: multi-fast not checked out"` when `_sim_controller_block()` is None. `main()` (`:2387-2403`) prints any returned value as a note after `PASS` (`:2394`) and counts it as passed (`:2401`). So the file prints `62/62 passed` with two silent no-ops.
- `run_all` sees only the exit code (`:236`), so those skips are PASS in the runner too. The file as a whole is already skipped when the submodule is missing (`SUBMODULE` need), so the inner skip fires only if the submodule is present but its `cfg/` files are missing/unreadable (`_sim_controller_block` reads `cfg/fast_default.yaml` and `cfg/plant/*`, docstring at `:466-480`; not read in full).
- `test_spacemouse_action.py`'s `main()` (`:~440`) also prints returned notes; no "skipped" strings in it (grep: only `test_osc_stack.py` has them).
- To report them as skips: `main()` would count a return value starting `skipped:` as SKIP and print it; to show it through `run_all` it would need either a distinct exit code (e.g. 77) with `run_entry` (`:207-236`) mapping it to SKIP, or the runner parsing output. Neither exists.

## Problem 4: check_libero_sim_rollout and the LIBERO config

- The check runs in `sysid/multi-fast/.venv/bin/python` (`run_all.py:49`, `:93`). It imports `rollouts.libero_sim.sim_env`, which puts the LIBERO folder on the path (`sim_env.py:108-109`, `add_to_path("LIBERO")`) and calls `libero.libero.get_libero_path("bddl_files")` at `sim_env.py:188`.
- Where LIBERO's own config is found is **not in this repo**: nothing in the repo (excluding the empty submodule) mentions `~/.libero`, `LIBERO_CONFIG_PATH` or `benchmark_root` (grep). From my knowledge of upstream LIBERO (not verifiable here): it reads `~/.libero/config.yaml` (or `$LIBERO_CONFIG_PATH`) when `libero.libero` is imported and writes defaults if absent. That file holds absolute paths (`benchmark_root`, `bddl_files`, `init_states`, `datasets`, `assets`). A stale path, such as `/home/franka/franka_ws/multi-fast` (before the directory move to `sysid/multi-fast`), makes `get_libero_path(...)` return a folder that does not exist, and the failure appears only inside the check (at `:188` when it opens the bddl file), as a missing-file error far from the cause.
- What `run_all` verifies today for this check: the interpreter exists, `~/libero_data` and `~/franka_data/baseline_prep` exist, the submodule is checked out, and the modules h5py/numpy/cv2/scipy/zmq/yaml import in the multi-fast interpreter (`:91-93`). It does **not** check `libero`, the config file, or its paths.
- A new need kind would be added in three places in `run_all.py`: a branch in `missing_need` (`:164-183`), one in `describe_needs` (`:189`), and an update to the need-tuple comment (`:38`). It would read `${LIBERO_CONFIG_PATH:-~/.libero}/config.yaml` with `yaml` (stdlib has none: `run_all.py` is stdlib only, `:13`; so either parse the simple `key: path` lines by hand, or run a tiny probe in the multi-fast interpreter like `PROBE`, `:124`) and report the first listed path that is not a directory. Also the probe would not find `libero` via `find_spec` unless it is pip-installed in that venv; `add_to_path("LIBERO")` is what makes it importable at run time (unverified which is true on the workstation).

## Problem 5: stable_baselines3 can never be "found"

- `check_residual_executor_offline` is registered with `("module", "stable_baselines3")` (`run_all.py:88-89`). The probe is `importlib.util.find_spec` in a child with `PYTHONPATH` = repo root + `config/franka_config` + `robot/*` (`child_env`, `:106-113`; `PROBE`, `:124-134`).
- In this repo `stable_baselines3` is **not a pip dependency**: it is not in `requirements.txt` or `pyproject.toml` (grep for `stable`: no match), and `operate/setup_workstation.sh` installs only `requirements.txt`, the robot extras (`net_franky pyspacemouse dynamixel-sdk`, `:141`), FRAMOS, the six packages and the repo root. It is a folder inside the multi-fast submodule, `sysid/multi-fast/stable-baselines3/stable_baselines3/`, put on the path at run time by `add_to_path("stable-baselines3")` (`rollouts/residual/reach_residual.py:33`, `sysid/multifast.py:14-29`; the check itself calls `add_to_path` at `:26`).
- So on a workstation set up with `setup_workstation.sh`, the probe will report it missing and the check will always SKIP "needs the Python module 'stable_baselines3'", unless someone `pip install`ed it by hand. Not verified on the workstation (no venv here). The right need is a path into the submodule (`("path", "sysid/multi-fast/stable-baselines3/stable_baselines3/__init__.py")`), not a module and not a pip install. Adding it to `requirements.txt` would give a different copy than the submodule's `FAST` fork (`reach_residual.py:45` imports `FAST`, which upstream stable-baselines3 does not have), so that would be wrong.
- Same shape for the other submodule-provided modules the check imports through `add_to_path`: not audited here.

## Coverage candidates (all read, none run)

| Candidate | Where | Pure and testable? | Needs |
|---|---|---|---|
| `leading_trim`, `steps_over_qvel_limit` | `sysid/lerobot_to_hdf5.py:122,135` | Yes: numpy arrays in, int out; only config read is `fc.control("franka.max_joint_velocity_rad_s")` (`:118-119`) | The module imports the robot package and `utils.sysid.episode_hdf5` at top (`:79-103`, via `add_to_path`), so: submodule + ROBOT_PKG. `policy/common.py:24` imports `leading_trim` from it, so `policy.common` also needs those + h5py (`:9`). A test of `leading_trim` alone is not cheap to import. |
| `canonical_rotvec`, `pos_rotvec_gripper`, `parse_image_size` | `policy/common.py:62,87,100` | Yes, pure numpy/scipy | Same heavy import chain as above (module top). `parse_image_size` and `canonical_rotvec` are not importable without it |
| `compute_trajectory_errors`, `resolve_world_frame_offset`, `_delta_error_distribution` etc. | `viz/sysid_plot_common.py:36,146,369` | Yes: dict of numpy arrays (`qpos`, `eef_pos`, quats) in, dict out. Docstring promises no robot imports (`:4`) | numpy, scipy, plotly, franka_config (`:12-16`); a figure smoke test (`save_comparison_html`, `:701`) needs plotly and a temp dir |
| `force_stats`, `note`, `force_attrs` | `rollouts/baselines/force_log.py:22,37,44` | Yes, numpy only. `ForceLog`/`WrenchTrace`/`SaturationTrace` classes (`:51-151`) not read in detail | numpy; `rollouts/baselines/__init__.py` and `rollouts/__init__.py` did not print anything (empty or absent), so importing is light |
| `ScheduledPlan` | `rollouts/baselines/sail_schedule.py:50` | Yes: rows in, spline fit, `pose/velocity/entry/index_at(t)`; raises below 4 rows (`:61-62`, `_DEGREE + 1`) | numpy, scipy, `policy_math.slowdown_mode` (pure) |

Only `sail_schedule` and `force_log` also have the property that they import with numpy/scipy alone. `check_baseline_rollout_offline` already exercises `ScheduledPlan` (`:43`) but needs zmq and lerobot.

## Path and import facts for tests

- `tests/` is not a package (no `__init__.py`); each file runs as a script, so bare sibling imports work (`test_spacemouse_action.py:20`, `test_osc_stack.py:111`).
- multi-fast is reached through `sysid.multifast.add_to_path()` (`sysid/multifast.py:14-29`) or `MULTIFAST_DIR` (`check_osc_e2e.py:25`, `check_osc_parity.py`). `SUBMODULE` in the runner tests only the robosuite marker (`run_all.py:33`), not `LIBERO` or `stable-baselines3`.
- `check_layout.py` fails on `sys.path` edits outside `sysid/multifast.py` and on path literals in docs that do not exist; new test files that name `tests/...` paths in docs must exist.

## Not checked

- No test, runner or check was run (no venv, empty submodules, Python 3.10).
- robosuite's `osc.py`/`base_controller.py` (what `initial_joint` defaults to); LIBERO's own config loader; `stable-baselines3` fork contents.
- Whether the workstation `~/.venv` or `.venv` has `stable_baselines3`, `pytest`, or a stale `~/.libero/config.yaml`.
- `check_doc_refs.py` and `check_layout.py` current behaviour (not rerun after the test-suite changes); `test_config.py`, `test_camera_calibration_math.py`, `test_policy_helpers.py` bodies beyond the head of the last.
- The bodies of the other `check_*` files beyond the lines cited; `ForceLog`, `WrenchTrace`, `SaturationLog` internals; `sysid_plot_common` after line 400.
