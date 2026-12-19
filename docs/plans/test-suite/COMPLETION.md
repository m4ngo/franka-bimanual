---
slug: test-suite
date: 2026-12-19
implemented-by: "standard lane (claude sonnet-5-5) for T1, T2, T3; sub-lead claude sonnet-5-5"
verified-by:
  - round: 1
    lane: claude verifier (top tier)
    checks: claude standard (FAIL: 1 gap, fixed in Remediation 1)
  - round: 2
    lane: claude verifier (top tier)
    checks: claude standard (PASS at 1c8ab66)
---

# Completion Report — One test suite for every layer

Written for a hostile reviewer. Line numbers are from the final tree; run `grep -n` to confirm.
Validation 9 (workstation run) was not runnable here: this machine has no `~/.venv`, no lerobot, torch, zmq, h5py, plotly, rpyc, and the submodules are empty.

## Spec coverage

| Spec item | Origin | Implemented at | Validated by |
|---|---|---|---|
| S1 layout: 14 existing checks moved with `git mv` into `tests/{control,rollouts,viz,repo}_tests/`; no `__init__.py` | this run (T1) | `tests/control_tests/`, `tests/rollouts_tests/`, `tests/viz_tests/check_reach_compare_offline.py`, `tests/repo_tests/` | Validation 1, 6, 8 |
| S3 depth paths `parents[1]` -> `parents[2]` | this run (T1) | `tests/control_tests/test_osc_stack.py:39`, `tests/repo_tests/check_doc_refs.py:21`, `tests/repo_tests/check_layout.py:38` | check_layout ok |
| S3 check_layout allowlist key and bare-sibling exemption (exact folder match) | this run (T1) | `tests/repo_tests/check_layout.py` (`OLD_NAMES_FILE_OK` key; line near 274) | Validation 1 |
| S3 `check_real_reach_offline` own path, docs/comments/`config/control.yaml:38` path text | this run (T1) | `tests/rollouts_tests/check_real_reach_offline.py:232`, `config/control.yaml:38`, docs listed in the map | Validation 7 |
| S4 `test_config.py` | this run (T2) | `tests/config_tests/test_config.py` (9 tests) | passes here |
| S4 `test_camera_calibration_math.py` | this run (T2) | `tests/calibration_tests/test_camera_calibration_math.py` (5) | passes here |
| S4 `test_policy_helpers.py` | this run (T2) | `tests/policy_tests/test_policy_helpers.py` (4) | passes here |
| S4 sysid selftest wrappers | this run (T2) | `tests/sysid_tests/test_identify_bias.py`, `test_identify_payload.py`, `test_excite_panda.py` | SKIP here (lerobot, rpyc, h5py/submodule); not run |
| S4 `test_panda_traj.py` | this run (T2) | `tests/sysid_tests/test_panda_traj.py` (4) | passes here |
| S4 `test_rollout_summary.py` | this run (T2) | `tests/viz_tests/test_rollout_summary.py` (2) | passes here |
| S2 runner (registry, PYTHONPATH, probe, skip, chain, unregistered FAIL, output, flags) | this run (T3) | `tests/run_all.py` | Validation 2-5 |
| S5 docs: README, CLAUDE.md Tests section/tree/rows, ENTRYPOINTS row | this run (T3) | `tests/README.md`, `CLAUDE.md`, `ENTRYPOINTS.md` | check_layout ok |

## Deviations from plan

- Validation 7's regex also matches the new paths (`tests/control_tests/test_osc_stack.py` contains `tests/test_osc_stack.py`... as a substring after `control_`). Checked with a left boundary instead: `(^|[^_a-z/])tests/(...)\.py`, which returns nothing.
- Two needs lists differ from the draft Spec text, found by reading imports: identify_* also need `rpyc`; `test_rollout_summary` needs only numpy and cv2.
- Not run here: the chained real_reach -> reach_compare path, the timeout path, `-v`, and every SKIPped entry.

## Routers

None — no router named a moved file other than CLAUDE.md, whose paths were updated.

## Validation evidence

```
$ python3 tests/repo_tests/check_layout.py
check_layout: ok (309 tracked files)
$ python3 tests/run_all.py   (exit 0)
6 passed, 0 failed, 15 skipped
PASS: repo/check_layout, config/test_config, calibration/test_camera_calibration_math,
      policy/test_policy_helpers, sysid/test_panda_traj, viz/test_rollout_summary
Skipped: 9 need the sysid/multi-fast submodule; 5 need module 'lerobot'; 1 needs interpreter sysid/multi-fast/.venv/bin/python
$ python3 tests/run_all.py --list | wc -l   -> 21   (files under tests/*_tests named test_*/check_*: 21)
$ python3 tests/run_all.py --layer config   -> 1 passed, 0 failed, 0 skipped
$ with tests/config_tests/check_tmp_probe.py present, --layer config:
FAIL  config/check_tmp_probe.py  (not registered in run_all.py)    exit 1   (file removed)
$ find tests -name '*.py' | xargs python3 -m py_compile   -> ok
$ git grep (Validation 7, left-bounded)   -> no output
$ git log --follow tests/control_tests/test_osc_stack.py | tail -1  -> 4ff80d0 pause (pre-move history)
```

## Known gaps / residual risks

- Needs for entries that could not be inspected (submodule empty) are read from imports, not run: a missing need could show as FAIL instead of SKIP on a partial machine.
- Validation 9 not run (no workstation here).
- `check_osc_e2e.py --live` is not registered with `--live`, so it stays offline.
- `docs/maps/*.md` still describe the pre-move paths (maps are historical, outside the move's file list).

## Remediation rounds

### Remediation 1 (verification attempt 1 gap)
Gap: `pyspacemouse` missing from the needs of `check_baseline_rollout_offline` and `check_residual_executor_offline`. Fix: `tests/run_all.py:85-90` now lists it on both. Worker traced every entry's module-top imports; no other missing need; `dynamixel_sdk` is imported lazily in lerobot v0.5.1 (read from upstream source, lerobot not installed here), so not listed.
```
$ python3 tests/run_all.py   -> 6 passed, 0 failed, 15 skipped (exit 0)
$ python3 tests/repo_tests/check_layout.py -> check_layout: ok (309 tracked files)
```
