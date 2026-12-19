#!/usr/bin/env bash

# Roll a trained SAIL policy out on the arm.
#
# Two processes: the policy lives in its own venv (.venv-sail, made by
# policy/setup_baseline_envs.sh) which cannot coexist with this workspace's,
# so it runs behind ZMQ. With --start-server this script launches it; otherwise
# start it yourself and point --port at it. $SAIL_PYTHON overrides which
# interpreter runs the server (policy/interpreters.py).
#
# --speed N runs SAIL's fast steps at N times the demonstrations' rate; precision
# steps stay at 1x. See rollouts/baselines/ROLLOUT.md.
#
#   ./rollouts/baselines/sail_rollout.sh --start-server --ckpt <checkpoint>.pth \
#       --rig=single_arm_right --speed 2 --num-episodes 10
#
# Everything not consumed below is passed through to the python entrypoint.

set -euo pipefail
# Job control: each background job gets its own process group whose PGID
# is $!, which is what cleanup() below kills. Without it the server's
# python child survives the trap.
set -m
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$REPO_ROOT/operate/_config.sh"

PORT="$(cfg policy.baselines.zmq.sail_port)"

START_SERVER=0
CKPT=""
# SAIL's guidance config as its README evaluates; --guide-config "" runs unguided.
GUIDE="$REPO_ROOT/policy/sail/robomimic/SAIL/guide_template/base_cfg_weight_1.json"
RIG=single_arm_franka
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --start-server) START_SERVER=1; shift ;;
        --ckpt)         CKPT="$2"; ARGS+=("$1" "$2"); shift 2 ;;
        --ckpt=*)       CKPT="${1#--ckpt=}"; ARGS+=("$1"); shift ;;
        # Consumed by the server, not the client.
        --guide-config) GUIDE="$2"; shift 2 ;;
        --guide-config=*) GUIDE="${1#--guide-config=}"; shift ;;
        --port)         PORT="$2"; shift 2 ;;
        --port=*)       PORT="${1#--port=}"; shift ;;
        --rig)          RIG="$2"; ARGS+=("$1" "$2"); shift 2 ;;
        --rig=*)        RIG="${1#--rig=}"; ARGS+=("$1"); shift ;;
        *)              ARGS+=("$1"); shift ;;
    esac
done

SERVER_PGID=""
cleanup() {
    # Kill the GROUP, not the pid: a `conda run` interpreter spawns python as a
    # child, and killing the parent alone orphans the server holding the port.
    [[ -n "$SERVER_PGID" ]] || return 0
    kill -TERM -"$SERVER_PGID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        kill -0 -"$SERVER_PGID" 2>/dev/null || return 0
        sleep 0.5
    done
    kill -KILL -"$SERVER_PGID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [[ "$START_SERVER" == 1 ]]; then
    [[ -n "$CKPT" ]] || { echo "--start-server needs --ckpt" >&2; exit 1; }
    SRV=("$REPO_ROOT/policy/sail_bridge/policy_server.py"
         --ckpt-path "$CKPT" --port "$PORT")
    [[ -n "$GUIDE" ]] && SRV+=(--guide-config "$GUIDE")
    mapfile -t SAIL_PY < <(python -m policy.interpreters sail)
    echo "starting the SAIL policy server with '${SAIL_PY[*]}' on port ${PORT}"
    "${SAIL_PY[@]}" "${SRV[@]}" &
    SERVER_PGID=$!
    # Wait on the handshake rather than a fixed sleep: loading a diffusion
    # checkpoint onto the GPU takes tens of seconds and varies.
    python "$REPO_ROOT/policy/_wait_policy_server.py" sail "$PORT"
fi

echo "sail rollout on ${RIG}"
cd "$REPO_ROOT"
# The run manifest records the command the user typed (runs/README.md).
export FRANKA_RUN_ENTRY="$(printf '%q ' "$0" "$@")"
export FRANKA_RUN_ENTRY_PID=$$
STATUS=0
python -m rollouts.baselines.sail_rollout --port "$PORT" "${ARGS[@]}" || STATUS=$?
# Not `exec`: that would replace this shell and discard the EXIT trap,
# orphaning the policy server started above. A stale server keeps the
# port, so the next run would handshake with it and silently evaluate
# the PREVIOUS checkpoint under the new one's recorded sha256.
exit "$STATUS"
