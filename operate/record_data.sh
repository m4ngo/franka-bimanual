#!/usr/bin/env bash

# Bimanual GELLO joint-mode recording.
# $1 repo_id  $2 num_episodes  $3 task  $4 resume (true|false)
#
# The recording goes to <data root>/recordings/<repo_id>/<timestamp>-record/dataset;
# resume continues the newest recording of that repo_id.
#
# Display: run a local Rerun viewer on the workstation and forward its ports
# over SSH to view remotely.
#
# If recording hangs after "Recording episode 0", try:
#   --dataset.vcodec=libsvtav1   (avoid six parallel NVENC sessions)
#   --dataset.streaming_encoding=false

set -euo pipefail
# The command the user typed, kept for `python -m runs rerun`.
FRANKA_RUN_ENTRY="$(printf '%q ' "$0" "$@")"
FRANKA_RUN_ENTRY="${FRANKA_RUN_ENTRY% }"
export FRANKA_RUN_ENTRY
export FRANKA_RUN_ENTRY_PID=$$
# Where a rerun turns resume off: argument 4, counting the script as 0.
export FRANKA_RUN_RESUME_ARG=4=false
source "$(dirname "$0")/_config.sh"

if [ -z "${1:-}" ] || [ -z "${2:-}" ] || [ -z "${3:-}" ] || [ -z "${4:-}" ]; then
    echo "Usage: $0 <repo_id> <number_of_episodes> <task_name> <resume>"
    exit 1
fi

resume_flag=()
if [ "$4" = "true" ]; then resume_flag=(--resume); fi
run_dir=$(python -m runs begin --kind recordings --dataset "$1" --label record --moves-arm ${resume_flag[@]+"${resume_flag[@]}"})
if [ -z "$run_dir" ]; then
    echo "runs begin returned no run folder" >&2
    exit 1
fi
trap 'python -m runs end "$run_dir" --status-from-exit $?' EXIT

lerobot-record \
    --resume="$4" \
    --robot.type=bimanual_franka \
    --robot.control_mode=JOINT_POS \
    --robot.noise_joint_scale="$(cfg control.noise.joint_scale_rad)" \
    --teleop.type=bimanual_gello \
    --teleop.id=gello_teleop \
    --dataset.repo_id="$1" \
    --dataset.num_episodes="$2" \
    --dataset.single_task="$3" \
    --dataset.root="$run_dir/dataset" \
    --dataset.streaming_encoding=true \
    --dataset.vcodec=auto \
    --dataset.fps="$CONTROL_FPS" \
    --display_data=false \
    --display_compressed_images=true
