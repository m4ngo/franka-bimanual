#!/usr/bin/env bash
# Move code, data and results between the workstation and Tillicum. Run on the
# workstation from anywhere:
#
#   bash policy/tillicum/sync.sh code                       # these scripts + the diffusion wrapper's and dp server's source
#   bash policy/tillicum/sync.sh real filter-10-6-bowl-plate  # the newest training/<dataset>/<ts>-prep for that recording (or a path to one): sail.hdf5, bspline.hdf5, B-Spline's caches
#   bash policy/tillicum/sync.sh lerobot HuskyMango/filter-10-6-bowl-plate   # the LeRobot recording, for our policy
#   bash policy/tillicum/sync.sh fetch HuskyMango/filter-10-6-bowl-plate     # trained policies and logs back, into a new training/<dataset>/<ts>-tillicum run
#   bash policy/tillicum/sync.sh sim ~/franka_data/training/libero_90/<ts>-prep/task_9   # a LIBERO task's sail.hdf5, bspline.hdf5
#   bash policy/tillicum/sync.sh multifast                  # multi-fast's code and cfg (base stats included), for the ZAP jobs
#   bash policy/tillicum/sync.sh student 1a2b3c4d           # a trained ZAP student back, into sysid/multi-fast/logs/distill/
#
# send_datasets.sh and fetch_policies.sh run these for one task. Every transfer
# resumes where it stopped when run again (--partial). TILLICUM_USER is the
# account (default atsai06); TILLICUM_DEST overrides the whole remote root, e.g.
# a local directory to try it out.

set -euo pipefail

TILLICUM_USER="${TILLICUM_USER:-atsai06}"
DEST="${TILLICUM_DEST:-$TILLICUM_USER@tillicum.hyak.uw.edu:/gpfs/scrubbed/$TILLICUM_USER}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RSYNC=(rsync -a --mkpath --partial --info=progress2)
if [[ "$DEST" == *:* ]]; then
    # One login (password + Duo) serves every rsync here and in later runs until
    # it sits idle 30 min; Tillicum drops new logins that arrive right after one another.
    mkdir -p "$HOME/.ssh"
    RSYNC+=(-e "ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%C -o ControlPersist=30m")
fi
usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[ $# -ge 1 ] || usage

# The data root, and the recording id a prep folder's HDF5s were converted from.
DATA_ROOT="${FRANKA_DATA_ROOT:-$(python -m franka_config get paths.data_root)}"
DATA_ROOT="${DATA_ROOT/#\~/$HOME}"
prep_repo_id() {
    "$REPO/.venv/bin/python" -c "import h5py, sys; print(h5py.File(sys.argv[1] + '/sail.hdf5', 'r').attrs['source_repo_id'])" "$1"
}

case "$1" in
    code)
        "${RSYNC[@]}" "$REPO/policy/tillicum/" "$DEST/tillicum/"
        # What lerobot_train_recipe.py and the dp policy server import, laid out the
        # way they import it; the diffusion job binds this tree into the stock LeRobot
        # SIF, dp_server.sh into Dockerfile.dp's.
        stage=$(mktemp -d)
        trap 'rm -rf "$stage"' EXIT
        (cd "$REPO" && cp -p --parents \
            policy/__init__.py policy/diffusion_recipe.py policy/train_common.py runs/*.py \
            rollouts/__init__.py rollouts/baselines/__init__.py rollouts/baselines/run_record.py \
            policy/bspline_policy/diffusion_policy/diffusion_policy/model/diffusion/ema_model.py \
            policy/training/lerobot_train_recipe.py config/*.yaml \
            policy/lerobot_inference.py policy/dp_bridge/__init__.py \
            policy/dp_bridge/policy_server.py rollouts/libero_sim/__init__.py \
            rollouts/libero_sim/sim_env.py policy/_wait_policy_server.py \
            sysid/__init__.py sysid/multifast.py "$stage/")
        # The EE-state step and what it imports, under an empty package: the real
        # __init__ loads the robot driver, which needs rpyc, and the image has none.
        mkdir -p "$stage/lerobot_robot_bimanual_franka" "$stage/franka_config"
        cp -p "$REPO"/robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/{ee_state,ee_kinematics,franka_fk,lerobot_source}.py \
            "$stage/lerobot_robot_bimanual_franka/"
        echo '"""ee_state and the modules it imports, without the robot driver."""' \
            > "$stage/lerobot_robot_bimanual_franka/__init__.py"
        cp -p "$REPO"/config/franka_config/franka_config/*.py "$stage/franka_config/"
        "${RSYNC[@]}" "$stage/" "$DEST/franka_src/"
        ;;
    real)
        [ $# -eq 2 ] || usage
        case "$2" in
            */*) src=$(cd "$2" && pwd) ;;
            *)   src=$(ls -d "$DATA_ROOT"/training/*"${2#task_}"/*-prep 2>/dev/null | sort | tail -1)
                 [ -n "$src" ] || { echo "no training/*${2#task_}/*-prep folder under $DATA_ROOT" >&2; exit 1; } ;;
        esac
        [ -f "$src/sail.hdf5" ] && [ -f "$src/bspline.hdf5" ] || { echo "no sail.hdf5/bspline.hdf5 in $src" >&2; exit 1; }
        # The cluster-side name (submit_libero_train.sh puts task_ in front of every --tasks entry).
        id=$(prep_repo_id "$src")
        task="task_${id##*/}"
        # -a keeps mtimes, which B-Spline's cache name is keyed on.
        "${RSYNC[@]}" --exclude='*.lock' "$src/" \
            "$DEST/franka_home/franka_data/baseline_prep/real/$task/"
        ;;
    lerobot)
        [ $# -eq 2 ] || usage
        # Under the data root or the HF cache, wherever the recorder or the Hub put it.
        src=$("$REPO/.venv/bin/python" -c "from lerobot_robot_bimanual_franka.lerobot_source import resolve_root; print(resolve_root('$2'))")
        # images/ is the recorder's scratch; training reads videos/.
        "${RSYNC[@]}" --exclude images/ "$src/" "$DEST/franka_home/.cache/huggingface/lerobot/$2/"
        ;;
    fetch)
        [ $# -eq 2 ] || usage
        # A new run folder with a manifest; the cluster-side paths are unchanged.
        export FRANKA_RUN_ENTRY="$(printf '%q ' "$0" "$@")"
        export FRANKA_RUN_ENTRY_PID=$$
        run_dir=$(python -m runs begin --kind training --dataset "$2" --label tillicum)
        [ -n "$run_dir" ] || { echo "runs begin returned no folder" >&2; exit 1; }
        trap 'python -m runs end "$run_dir" --status-from-exit $?' EXIT
        [ -z "${TILLICUM_FETCH_OUT:-}" ] || echo "$run_dir" > "$TILLICUM_FETCH_OUT"
        python - "$run_dir" "$DEST/franka_home/franka_data/policies/$2/" <<'PY'
import sys

import runs

runs.Run.open(sys.argv[1]).update(origin="tillicum", cluster_path=sys.argv[2])
PY
        # B-Spline's top-k epoch=*.ckpt are ~1.5 GB each; rollout reads latest.ckpt.
        # training_state/ is our policy's optimizer and live weights, which only a
        # resume on the cluster reads.
        "${RSYNC[@]}" --exclude='epoch=*.ckpt' --exclude='training_state/' \
            "$DEST/franka_home/franka_data/policies/$2/" "$run_dir/"
        # A LIBERO task's id is <suite>_<plant>/task_<i>, its cluster prep folder baseline_prep/<suite>_<plant>/.
        prep=real
        case "$2" in libero_*/task_*) prep=${2%%/*} ;; esac
        "${RSYNC[@]}" --include='train_logs/***' --include='slurm_logs/***' --exclude='*' \
            "$DEST/franka_home/franka_data/baseline_prep/$prep/" "$run_dir/cluster_logs/"
        echo "fetched into $run_dir"
        ;;
    sim)
        [ $# -eq 2 ] || usage
        src=$(cd "$2" && pwd)
        # <suite>/task_<i>, from what the converter stamped on the file.
        id=$(prep_repo_id "$src")
        suite=${id%%/*}
        task=${id##*/}
        [ "${task#task_}" != "$task" ] || { echo "$src: expected a LIBERO task folder stamped <suite>/task_<i>, got $id" >&2; exit 1; }
        [ -f "$src/sail.hdf5" ] && [ -f "$src/bspline.hdf5" ] || { echo "no sail.hdf5/bspline.hdf5 in $src" >&2; exit 1; }
        "${RSYNC[@]}" --exclude='*.lock' "$src/" \
            "$DEST/franka_home/franka_data/baseline_prep/$suite/$task/"
        ;;
    multifast)
        # What multi-fast's jobs bind into multi-fast.sif: code, cfg and submodule sources.
        "${RSYNC[@]}" --exclude=.venv --exclude=.git --exclude='**/.git' --exclude=data \
            --exclude=logs --exclude=hydra_logs --exclude=wandb --exclude='**/__pycache__' \
            --exclude='*.pyc' --exclude='*.sif' --exclude='*.egg-info' \
            --exclude='scripts/cluster/*_tillicum.slurm' \
            "$REPO/sysid/multi-fast/" "$DEST/multi-fast/"
        # The job scripts once only: each account repoints their paths there (scripts/cluster/README.md).
        "${RSYNC[@]}" --ignore-existing --include='*_tillicum.slurm' --exclude='*' \
            "$REPO/sysid/multi-fast/scripts/cluster/" "$DEST/multi-fast/scripts/cluster/"
        ;;
    student)
        [ $# -eq 2 ] || usage
        "${RSYNC[@]}" --exclude=videos/ --exclude=pcd_videos/ --exclude='epoch_*.pt' \
            "$DEST/multi-fast/logs/distill/$2/" "$REPO/sysid/multi-fast/logs/distill/$2/"
        ;;
    *) usage ;;
esac
