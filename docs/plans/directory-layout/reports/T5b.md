# T5b report: tests (finishing T5)

## Changed (tests/check_layout.py only)
- Old-name `baselines/` no longer fires after a top-level folder (`rollouts/baselines/`).
- Paths containing `...` (elided in prose) are skipped by check 5.
- Commented allowlist entries: README "remove the old empty folders" line; three CLAUDE.md tree-drawing lines (new parent shown); `robomimic/scripts/` and SAIL's `scripts/train.py:235` (upstream, inside the SAIL submodule); `sysid/panda_traj.py` citations of the external panda_control repo; the B-Spline submodule link in policy/BSPLINE_POLICY.md; `cd sysid/multi-fast && ./scripts/...` lines; example names never tracked before or after the move (`sysid/data.hdf5`, `policy/pipelines/example.yaml`, `pickup-bowl.yaml`; absent at d5321e9).
- Result: 325 -> 252 findings. Runs from any cwd (`cd / && python3 <abs path>/tests/check_layout.py` prints the same count; exit 1 while findings remain, 0 when none). No synthetic fixture (skipped, not cheap).

## Remaining findings (all real, in other areas' files; none loosened)
- T3b: rollouts/libero_sim/LIBERO_SIM.md (149: `../scripts/`, `../multi-fast/`, `baselines/...`, `python -m baselines...`), rollouts/baselines/ROLLOUT.md (24), rollouts/residual/* (6), rollouts/baselines/rollout_common.py, libero_sim/collect_pi05.py, teacher_tasks.txt.
- T1b: operate/* old `scripts/...` usage strings, `home_poses/` mentions, operate/filter_noop_actions.py:48 sys.path.insert, operate/lerobot_record_homed_single_arm.py:59 bare import, config/franka_config schema.py:180 docstring.
- T2b: Dockerfile, policy/tillicum/sync.sh (`$DEST/multi-fast/` may be the cluster-side layout; owner decides, I did not allowlist), policy/cluster/train_act_4gpu.slurm, eval_libero.slurm, dp_bridge/policy_server.py, docker_instruct.md, NEW_DIFFUSION_POLICY_ARCH.md (`scripts/cluster/...` lines look like the multi-fast repo's own scripts, but without a `cd sysid/multi-fast` they cannot be told apart from old ones).
- T6b: ENTRYPOINTS.md:42 (`python -m baselines.rollout_viz`), .vscode/settings.json:11 (`residual_wrapper`), CLAUDE.md:260/486/487/630 ok now except as listed in output, viz/*, sysid/SYSID.md.

## V5 `python3 tests/check_doc_refs.py`
`0 line-numbered reference(s) checked, 156 problem(s)`. Not all in submodules: they are links in rollouts/libero_sim/LIBERO_SIM.md (`libero_bridge/...`, `tillicum/...`, `../scripts/...`, `zmq_client.py`) and policy/README.md (`ROLLOUT.md`, `LIBERO_SIM.md`) that still use old relative paths, T3b/T2b. sysid/multi-fast is not checked out in this worktree. DEFAULT_DOCS already names rollouts/libero_sim/LIBERO_SIM.md, policy/README.md, ENTRYPOINTS.md. V5 NOT met until those docs are fixed.

## V6 (the three suites, new layout vs the base d5321e9 in a scratch worktree, now removed)
No lerobot/robosuite and the multi-fast submodule is empty here.
- test_osc_stack, test_spacemouse_action: new (PYTHONPATH=repo root) and old both exit 1 with `FileNotFoundError ... multi-fast/robosuite/robosuite/utils/numba.py` (new path `sysid/multi-fast/...`). Same failure, same reason. Without PYTHONPATH the new layout fails earlier with `No module named 'sysid'` (the root package is not installed; operate/local_module_check.sh installs it).
- test_grippers: both exit 1 with `ModuleNotFoundError: No module named 'lerobot'` (with the robot package on PYTHONPATH). Same.
- Logs were in the scratch dir (deleted with the session scratch).

## Choices
- check_layout.py: line-level allowlist (file + text fragment) added next to the existing allowlists; top-folder lookbehind generates from TOP_FOLDERS.
- Allowlisted never-tracked example paths (sysid/data.hdf5, policy/pipelines/example.yaml, pickup-bowl.yaml) rather than leaving them for the doc owners.
- Left policy/tillicum/sync.sh and NEW_DIFFUSION_POLICY_ARCH.md findings un-allowlisted (ambiguous; owners decide).
- Skipped the synthetic-fixture self test.
