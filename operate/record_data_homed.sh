#!/usr/bin/env bash

# Homed bimanual GELLO EE teleop recording.
# Each episode starts with the follower arms driven to a saved home pose.
# Operator should park the GELLO leaders at the matching pose during the
# reset window to avoid a follower jerk at episode start.
#
# $1 repo_id          HuggingFace dataset to write
# $2 num_episodes     integer
# $3 task             single_task description
# $4 resume           true|false (continues the newest recording of the repo_id)
# $5 home_pose_name   name of a saved pose in config/arms.yaml home_poses dir
#
# The recording goes to <data root>/recordings/<repo_id>/<timestamp>-record/dataset.

set -euo pipefail
# The command the user typed, kept for `python -m runs rerun`.
FRANKA_RUN_ENTRY="$(printf '%q ' "$0" "$@")"
FRANKA_RUN_ENTRY="${FRANKA_RUN_ENTRY% }"
export FRANKA_RUN_ENTRY
export FRANKA_RUN_ENTRY_PID=$$
# Where a rerun turns resume off: argument 4, counting the script as 0.
export FRANKA_RUN_RESUME_ARG=4=false
source "$(dirname "$0")/_config.sh"

if [ -z "${1:-}" ] || [ -z "${2:-}" ] || [ -z "${3:-}" ] || [ -z "${4:-}" ] || [ -z "${5:-}" ]; then
    echo "Usage: $0 <repo_id> <num_episodes> <task> <resume> <home_pose_name>"
    exit 1
fi

python "$(dirname "$0")/lerobot_record_homed.py" \
    --fps "$CONTROL_FPS" \
    --repo-id "$1" \
    --num-episodes "$2" \
    --task "$3" \
    --resume "$4" \
    --home-pose-name "$5" \
    --control-mode EE_POS \
    --teleop-mode gello_ee \
    --teleop-id gello_ee_teleop
