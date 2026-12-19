#!/usr/bin/env bash

# Homed bimanual policy rollout.
# Each rollout episode starts with the follower arms driven to a saved
# home pose, giving the policy a consistent starting state.
#
# $1 repo_id          eval dataset (must start with eval_)
# $2 num_episodes     integer
# $3 policy_repo_id   HF model repo
# $4 home_pose_name   name of a saved pose in config/arms.yaml home_poses dir
# $5 control_mode     JOINT_POS | EE_POS | EE_DELTA   (optional, default EE_POS)
# $6 depth            true | false                     (optional, default true)
#
# The recording goes to <data root>/recordings/<repo_id>/<timestamp>-record/dataset.

set -euo pipefail
# The command the user typed, kept for `python -m runs rerun`.
FRANKA_RUN_ENTRY="$(printf '%q ' "$0" "$@")"
FRANKA_RUN_ENTRY="${FRANKA_RUN_ENTRY% }"
export FRANKA_RUN_ENTRY
export FRANKA_RUN_ENTRY_PID=$$
source "$(dirname "$0")/_config.sh"

if [ -z "${1:-}" ] || [ -z "${2:-}" ] || [ -z "${3:-}" ] || [ -z "${4:-}" ]; then
    echo "Usage: $0 <repo_id> <num_episodes> <policy_repo_id> <home_pose_name> [JOINT_POS|EE_POS|EE_DELTA] [true|false]"
    exit 1
fi

CONTROL_MODE="${5:-EE_POS}"
DEPTH="${6:-true}"

python "$(dirname "$0")/lerobot_record_homed_single_arm.py" \
    --fps "$CONTROL_FPS" \
    --repo-id "$1" \
    --num-episodes "$2" \
    --task "Evaluating policy $3 on dataset $1" \
    --policy "$3" \
    --home-pose-name "$4" \
    --control-mode "$CONTROL_MODE" \
    --depth "$DEPTH" \
    --teleop-mode "gello_ee" \
    --reset-time-s 5 \
    --teleop-id "gello_ee_single_arm_teleop"