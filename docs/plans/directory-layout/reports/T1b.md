# T1b report

Changes: removed sys.path.insert from operate/teleop_single_arm.py and operate/filter_noop_actions.py (and their now-unused imports); `from operate.teleop_single_arm import` in operate/lerobot_record_homed_single_arm.py; usage/docstring/echo strings now name operate/ or calibration/ in operate/*.py, bringup.sh, deploy_nuc_server.sh, single_arm_*.sh, calibration/check_camera_calibration.py; home_poses references now config/home_poses; deploy_nuc_server.sh SRC now robot/lerobot_robot_bimanual_franka/...; .vscode/settings.json extraPaths per S3 (residual_wrapper dropped); schema.py docstring.

Validation: V2 compileall exit 0; V3 bash -n prints nothing; V4 printed `20 [0. -0.161 0. -2.4446 0. 2.2268 0.7854]` and `dump world` succeeded.
check_layout in my files: only config/policy.yaml:28 (rollouts/baselines false positive) and operate/home_pose.py NAME.json placeholders (false positive).
Shell scripts source _config.sh via dirname $0 (no depth issue); home_poses.dir=config/home_poses, calibration.root=calibration, cameras source: calibration/*.txt all resolve.

## Choices
- Removed unused `import sys`/`from pathlib import Path` left behind by the sys.path removal (teleop_single_arm.py, filter_noop_actions.py).
- operate/deploy_nuc_server.sh SRC path updated to robot/... (real stale path, not in the brief's list).
