#!/usr/bin/env bash

# Roll out a trained policy on the bimanual rig.
# $1 repo_id  $2 num_episodes  $3 policy_repo_id
#
# The recording goes to <data root>/recordings/<repo_id>/<timestamp>-record/dataset.
#
# Display: run a local Rerun viewer on the workstation and forward its ports
# over SSH to view remotely.

set -euo pipefail
# The command the user typed, kept for `python -m runs rerun`.
FRANKA_RUN_ENTRY="$(printf '%q ' "$0" "$@")"
FRANKA_RUN_ENTRY="${FRANKA_RUN_ENTRY% }"
export FRANKA_RUN_ENTRY
export FRANKA_RUN_ENTRY_PID=$$
source "$(dirname "$0")/_config.sh"

if [ -z "${1:-}" ] || [ -z "${2:-}" ] || [ -z "${3:-}" ]; then
    echo "Usage: $0 <repo_id> <number_of_episodes> <policy_repo_id>"
    exit 1
fi

run_dir=$(python -m runs begin --kind recordings --dataset "$1" --label record --moves-arm)
if [ -z "$run_dir" ]; then
    echo "runs begin returned no run folder" >&2
    exit 1
fi
trap 'python -m runs end "$run_dir" --status-from-exit $?' EXIT

lerobot-record \
    --policy.path="$3" \
    --policy.noise_scheduler_type="DDIM" \
    --policy.num_inference_steps=10 \
    --robot.type=bimanual_franka \
    --robot.control_mode=EE_POS \
    --dataset.repo_id="$1" \
    --dataset.num_episodes="$2" \
    --dataset.root="$run_dir/dataset" \
    --dataset.single_task="Evaluating policy $3 on dataset $1" \
    --dataset.streaming_encoding=true \
    --dataset.vcodec=auto \
    --dataset.fps="$CONTROL_FPS" \
    --display_data=true
