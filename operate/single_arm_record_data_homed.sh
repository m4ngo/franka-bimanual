#!/usr/bin/env bash

# Homed single-arm Franka recording.
# Each episode starts with the arm driven to a saved home pose.
#
# $1 repo_id          HuggingFace dataset to write
# $2 num_episodes     integer
# $3 task             single_task description
# $4 resume           true|false (continues the newest recording of the repo_id)
# $5 home_pose_name   name of a saved pose in the home_poses dir
# $6 mode             spacemouse_delta | spacemouse_ee | gello_ee | gello
#                     (optional, default gello_ee)
# $7 depth            true | false                    (optional, default true)
# $8 rig              single_arm_franka | single_arm_right
#                     (optional, default rig.yaml's default_single_arm_profile --
#                     which PHYSICAL arm each drives is in config/rig.yaml, NOT
#                     the key prefix)
#
# The control mode is NOT passed here: it follows from the leader, and the one
# table that pairs them lives in operate/teleop_single_arm.py. A copy of that
# mapping used to sit in this file, which is how a leader could be recorded
# against a control mode it does not speak.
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
    echo "Usage: $0 <repo_id> <num_episodes> <task> <resume> <home_pose_name>" \
         "[spacemouse_delta|spacemouse_ee|gello_ee|gello] [true|false]" \
         "[single_arm_franka|single_arm_right]"
    exit 1
fi

MODE="${6:-gello_ee}"
DEPTH="${7:-true}"
RIG="${8:-$(cfg rig.default_single_arm_profile)}"

python "$(dirname "$0")/lerobot_record_homed_single_arm.py" \
    --fps "$CONTROL_FPS" \
    --repo-id "$1" \
    --num-episodes "$2" \
    --task "$3" \
    --resume "$4" \
    --home-pose-name "$5" \
    --depth "$DEPTH" \
    --rig "$RIG" \
    --teleop-mode "$MODE" \
    --teleop-id "${MODE}_single_arm_teleop" \
    --noise True
