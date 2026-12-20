---
slug: test-suite-fixes
date: 2026-12-19
implemented-by: standard tier, claude-sonnet-5-5 (six workers T1-T6); sub-lead claude-sonnet-5-5
verified-by: []
---

# Completion Report: Fix the failing checks and finish the test suite

## Spec coverage

| Spec item | Origin | Implemented at | Validated by |
|-----------|--------|----------------|--------------|
| S0 environment | this run | `.venv` built by `operate/setup_workstation.sh --no-baselines`; submodules sysid/multi-fast (robosuite, stable-baselines3, LIBERO), policy/sail, policy/bspline_policy checked out; plotly pip-installed by hand | `run_all.py` runs 26 passed |
| S1 SpaceMouse scale | this run | `config/teleop.yaml` comments (values still 0.03/0.1); `tests/control_tests/test_spacemouse_action.py:65-77` (config-read scales, `<= DELTA_*_MAX`, axis and sign pinned); `spacemouse.py` docstrings only; `CLAUDE.md` SpaceMouse bullet and windup paragraph | V1 |
| S2 e2e torque check | this run | `tests/control_tests/check_osc_e2e.py:104-125` (pins), `:171-186` (`_robosuite_tau`, `initial_joint`), `:215-232` (negative trial) | V2 |
| S3 honest skips | this run | `tests/control_tests/test_osc_stack.py:2417-2419` (exit 77); `tests/run_all.py:41,318` and `skip_reason` | V3 |
| S4 --strict | this run | `tests/run_all.py:331` and final return | V5 |
| S5 --jobs, serial | this run | `tests/run_all.py:43-44,75,105,109,136,406-408`; per-check output printed whole; Ctrl-C kills groups, exit 130 | V4 |
| S6 stable_baselines3 need | this run | `tests/run_all.py:62` (`SB3` path need), used in the residual executor row | V7 |
| S7 LIBERO config need | this run | `tests/run_all.py` `libero_config_problem()` (:189), `("libero_config",)` need | V6 |
| S8 setup check registered | this run | `tests/repo_tests/check_setup_workstation.py` (moved), `tests/run_all.py:89` | V9 |
| S9 coverage tests | this run | `tests/rollouts_tests/test_force_log.py`, `test_sail_schedule.py`; `tests/viz_tests/test_sysid_plot_common.py`; `tests/sysid_tests/test_leading_trim.py`; `tests/policy_tests/test_policy_common.py`; registered `tests/run_all.py:98-100,119,124` | V8 |
| S10 docs | this run | `tests/README.md`; `CLAUDE.md` Tests flags line | V9 |
| Extra: baseline rollout check without GPU (not in Spec) | this run | `tests/rollouts_tests/check_baseline_rollout_offline.py:1100,1147,1321` | check exits 0 |

## Deviations from plan

- T5 is new: the baseline rollout check failed here because lerobot picks `h264_nvenc` with no libcuda. Fixed inside the check only (hides hardware encoders, reads datasets with the pyav backend). Production keeps `vcodec="auto"`.
- plotly is in no requirements file; installed into the venv by hand. A fresh setup lacks it, so plotly checks skip there. `requirements.txt` left alone by the lead's decision.
- `--jobs 1` runs serial entries last, so check order differs from the old pure registry order; outcomes are identical.
- The S9 measured-offset test builds its expected eef through `franka_fk_chain` (hand FK is impractical); it pins the median/offset logic, not the FK.
- Validation 3's skip path was demonstrated by T4 and is re-run by the verifier.

## Routers

None. No ownership moved and no router named a file this change touched, other than CLAUDE.md edits listed above.

## Validation evidence

After all merges, `.venv/bin/python tests/run_all.py`: `26 passed, 0 failed, 1 skipped` (LIBERO: multi-fast interpreter absent, expected). `run_all.py --strict` exits 1; `--strict --layer config` exits 0. `check_osc_e2e.py` prints `END-TO-END EQUIVALENT`, `NEGATIVE TRIAL DETECTED` (max err 8.9e-1), exit 0; with `kp_scale=1.0` T2 saw `NOT DETECTED`, exit 1. `git diff --stat 5889d85 HEAD -- robot/lerobot_robot_bimanual_franka config/control.yaml` is empty. Worker reports: `docs/plans/test-suite-fixes/reports/T1.md` to `T6.md`.

## Known gaps / residual risks

- LIBERO check still skips here (its venv and data are not set up on this machine).
- `index_at/entry(2.3)` in `test_sail_schedule.py` depends on float rounding; none of the new files has an internal exit-77 path.
- T5's worker worktree could not be removed (holds submodules).

## Remediation rounds

None yet.
