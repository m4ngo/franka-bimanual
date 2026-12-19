# T3b report: rollouts docs and leftovers

## Changed
- rollouts/libero_sim/LIBERO_SIM.md: script paths, module names (`rollouts.libero_sim.*`, `policy.*_bridge`), `sysid/multi-fast/...` paths and venv, and all relative links retargeted from the new folder. Every link target outside sysid/multi-fast exists.
- rollouts/baselines/ROLLOUT.md: same treatment (scripts, launchers, `policy/interpreters.py`, links, `viz.rollout_viz`).
- rollouts/libero_sim/sim_env.py: `add_to_path("LIBERO")` (the old code put `multi-fast/LIBERO` on the path; the earlier comment was wrong).
- rollouts/residual/reach_residual.py: `add_to_path("stable-baselines3")` (needed for `from stable_baselines3 import FAST`).
- rollouts/libero_sim/teacher_tasks.txt, rollouts/residual/env_wrapper.py, rollouts/baselines/rollout_common.py: comments/help text name `config/home_poses` and `sysid/multi-fast`.
- Reviewed `Path(__file__).parents[n]` (run_record, evaluate, train: `parents[2]`, correct), shell `REPO_ROOT` (`../..`, correct), `_wait_policy_server.py` and bridge paths: already correct. No `sys.path` edits remain in rollouts.

## Validation
- `python3 tests/check_layout.py`, findings in rollouts/: all remaining are false positives: `rollouts/baselines/` paths and links `../baselines/...`; `scripts/serve_policy.py` is openpi's own script in another repo (openpi_policy_wrapper.py, run_residual_openpi.py); collect_pi05.py:59 says multi-fast and another repo each have a `scripts/` folder.
- V2 `python3 -m compileall -q -x '(policy/sail|policy/bspline_policy|sysid/multi-fast)/' operate calibration policy rollouts sysid viz tests robot config/franka_config`: exit 0.
- V3 `bash -n` over all tracked .sh: no output.

## Choices
- LIBERO_SIM.md/ROLLOUT.md: `#L` line anchors left as they were (not re-verified against the files).
- `baselines.exec`, `baselines.sail.*` and `baselines.bspline.*` config keys in docs left unchanged: they are real keys in config/policy.yaml.
- Treated `scripts/serve_policy.py` (openpi) as external, left unchanged.
- Python logger names (`baselines.libero...`) left unchanged (no behaviour change).
- Also fixed ROLLOUT.md (not named in the brief) because it is under rollouts/**.
