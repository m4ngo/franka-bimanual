#!/usr/bin/env bash
# One-command workstation setup: builds <repo>/.venv (Python 3.12, uv) with the pinned
# packages (lerobot v0.5.1 comes from requirements.txt), plotly and open3d, the robot
# extras, FRAMOS pyrealsense2 (skipped with a warning if ~/librealsense2 is not built),
# the six local packages, the repo root and openpi-client (skipped with a warning if
# ../openpi is not checked out), checks that config/ loads, then builds the SAIL and
# B-Spline baseline venvs.
#
#   operate/setup_workstation.sh [--no-baselines] [--dry-run] [--help]
#
# Safe to re-run: an existing .venv is reused and every install is repeated.
# Nothing is installed with root; missing system libraries are warned about only.
#
# Editable installs: the six packages use compat mode so editable installs play nice
# with namespace dirs. franka_config goes first: every other package reads config/*.yaml
# through it. The workspace itself (operate, calibration, policy, rollouts, sysid, viz)
# is installed WITHOUT compat mode: the default editable install exposes only those
# packages, while compat mode would put the whole repo root on sys.path (tests, robot,
# config as namespace packages). The repo root is never installed with its dependencies:
# pyproject.toml points openpi-client at ../openpi, which may be missing. The packages
# pyproject.toml lists beyond requirements.txt are installed by name instead (step 3,
# and openpi-client at the end of step 6).
#
# Uninstall:
#   uv pip uninstall franka-ws franka_config lerobot_camera_arv lerobot_camera_framos \
#                    lerobot_robot_bimanual_franka \
#                    lerobot_teleoperator_gello lerobot_teleoperator_spacemouse \
#                    openpi-client
#
# multi-fast's interpreter is Python 3.11 and cannot install the workspace (it needs
# 3.12). Give it the same two paths an editable install would, in a .pth file:
#   py=~/franka_ws/sysid/multi-fast/.venv/bin/python
#   site="$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
#   printf '%s\n' "$HOME/franka_ws" "$HOME/franka_ws/config/franka_config" > "$site/franka_ws.pth"
#
# On a machine without a GPU, run with --no-baselines, or set BASELINE_GPU_CHECK=0 to
# build the baselines without the GPU check. LIBREALSENSE_DIR overrides ~/librealsense2.

set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: operate/setup_workstation.sh [--no-baselines] [--dry-run] [--help]

  --no-baselines  skip building the SAIL and B-Spline venvs (no GPU, or no network
                  to GitHub). BASELINE_GPU_CHECK=0 builds them without the GPU check.
  --dry-run       print every step and command, run none of the installs
  --help          show this text

Builds <repo>/.venv. LIBREALSENSE_DIR overrides ~/librealsense2.
USAGE
}

DRY=0
BASELINES=1
for arg in "$@"; do
    case "$arg" in
        --no-baselines) BASELINES=0 ;;
        --dry-run) DRY=1 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; usage >&2; exit 2 ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO_ROOT/.venv"
PY="$VENV/bin/python"
LIBREALSENSE_DIR="${LIBREALSENSE_DIR:-$HOME/librealsense2}"
OPENPI_CLIENT_DIR="$REPO_ROOT/../openpi/packages/openpi-client"

SUMMARY=()
note() { SUMMARY+=("$1"); }
header() { printf '\n== %s\n' "$1"; }
warn() { printf 'WARNING: %s\n' "$1"; }

# Run a command, or only print it under --dry-run. Returns the command's status.
run() {
    if ((DRY)); then
        printf '+ %s\n' "$*"
        return 0
    fi
    printf '+ %s\n' "$*"
    "$@"
}

summary() {
    printf '\n== summary\n'
    local line
    for line in "${SUMMARY[@]}"; do printf '  %s\n' "$line"; done
}

fatal() {   # <step> <message>
    printf 'ERROR: %s\n' "$2" >&2
    note "failed: $1"
    summary
    exit 1
}

pipinstall() { uv pip install --python "$PY" "$@"; }

# 1. Preflight
header preflight
if command -v uv >/dev/null 2>&1; then
    note "preflight: done"
elif ((DRY)); then
    warn "uv is not on PATH (https://docs.astral.sh/uv/getting-started/installation/)"
    note "preflight: uv missing (dry run)"
else
    echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
    fatal preflight "uv not found"
fi
if ! command -v git >/dev/null 2>&1; then
    if ((DRY)); then warn "git is not on PATH"; else fatal preflight "git not found"; fi
fi

# 2. Venv
header venv
if [[ -x "$PY" ]]; then
    echo "reusing existing venv: $VENV"
    if ! "$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
        if ((DRY)); then
            warn "$VENV is not Python 3.12; fix: rm -rf $VENV"
        else
            fatal venv "$VENV is not Python 3.12; fix: rm -rf $VENV and re-run"
        fi
    fi
    note "venv: reused $VENV"
else
    if run uv venv --python 3.12 "$VENV"; then
        note "venv: created $VENV"
    else
        fatal venv "could not create $VENV"
    fi
fi

# 3. Pinned packages (lerobot v0.5.1 is pinned in requirements.txt)
header "pinned packages"
if run uv pip install --python "$PY" -r "$REPO_ROOT/requirements.txt"; then
    note "pinned packages: done"
else
    fatal "pinned packages" "installing requirements.txt failed"
fi
# In pyproject.toml but not requirements.txt; same version bounds.
if run uv pip install --python "$PY" "plotly>=6.9.0" "open3d>=0.19.0"; then
    note "plotly, open3d: done"
else
    fatal "pinned packages" "installing plotly, open3d failed"
fi

# 4. Robot extras (PyGObject is step 7: it builds from source)
header "robot extras"
if run uv pip install --python "$PY" net_franky pyspacemouse dynamixel-sdk; then
    note "robot extras: done"
else
    fatal "robot extras" "installing net_franky, pyspacemouse, dynamixel-sdk failed"
fi

# 5. FRAMOS pyrealsense2
header "FRAMOS pyrealsense2"
built=0
if [[ -d "$LIBREALSENSE_DIR/wrappers/python" ]] && \
   [[ -n "$(find "$LIBREALSENSE_DIR" \( -name 'pyrealsense2.cpython-312*.so' -o -name 'pyrealsense2.so' \) -print -quit 2>/dev/null)" ]]; then
    built=1
fi
if ((built)); then
    if run uv pip install --python "$PY" --no-build-isolation "$LIBREALSENSE_DIR/wrappers/python/"; then
        if ((DRY)); then
            echo "+ $PY -c 'import pyrealsense2'"
        elif ! "$PY" -c 'import pyrealsense2'; then
            warn "pyrealsense2 installed but does not import"
        fi
        note "FRAMOS pyrealsense2: done"
    else
        fatal "FRAMOS pyrealsense2" "installing pyrealsense2 from $LIBREALSENSE_DIR failed"
    fi
else
    warn "librealsense2 is not built at $LIBREALSENSE_DIR; the FRAMOS cameras will not work until it is built and this command is re-run"
    note "FRAMOS pyrealsense2: skipped (librealsense2 not built)"
fi

# 6. Local packages
header "local packages"
for pkg in config/franka_config robot/lerobot_camera_arv robot/lerobot_camera_framos \
           robot/lerobot_robot_bimanual_franka robot/lerobot_teleoperator_gello \
           robot/lerobot_teleoperator_spacemouse; do
    if ! run uv pip install --python "$PY" --no-deps -e "$REPO_ROOT/$pkg" -C editable_mode=compat; then
        fatal "local packages" "editable install of $pkg failed"
    fi
done
if run uv pip install --python "$PY" --no-deps -e "$REPO_ROOT"; then
    note "local packages: done"
else
    fatal "local packages" "editable install of the repo root failed"
fi
# Only rollouts/openpi_client_franka.py uses it; never fatal.
if [[ -f "$OPENPI_CLIENT_DIR/pyproject.toml" ]]; then
    if run uv pip install --python "$PY" -e "$OPENPI_CLIENT_DIR"; then
        note "openpi-client: done"
    else
        warn "installing openpi-client from $OPENPI_CLIENT_DIR failed"
        note "openpi-client: failed (only rollouts/openpi_client_franka.py needs it)"
    fi
else
    warn "openpi-client not found at $OPENPI_CLIENT_DIR; rollouts/openpi_client_franka.py will not run until ../openpi is checked out and this command is re-run"
    note "openpi-client: skipped (../openpi not checked out)"
fi

# 7. ARV camera libraries (never fatal)
header "ARV camera libraries"
arv_ok=0
if run uv pip install --python "$PY" "PyGObject<3.52"; then
    if ((DRY)); then
        echo "+ $PY -c \"import gi; gi.require_version('Aravis', '0.8')\""
        arv_ok=1
    elif "$PY" -c "import gi; gi.require_version('Aravis', '0.8')"; then
        arv_ok=1
    else
        warn "Aravis typelib not found; install the system package gir1.2-aravis-0.8"
    fi
else
    warn "PyGObject did not build; it needs the system packages libgirepository1.0-dev and libcairo2-dev"
fi
if ((arv_ok)); then
    note "ARV camera libraries: done"
else
    note "ARV camera libraries: skipped (the ARV cameras are unavailable)"
fi

# 8. Config check
header "config check"
if ((DRY)); then
    echo "+ $PY -m franka_config get control.rates.control_fps"
    note "config check: not run (dry run)"
elif rate="$("$PY" -m franka_config get control.rates.control_fps)"; then
    echo "control_fps = $rate"
    note "config check: done (control_fps = $rate)"
else
    fatal "config check" "franka_config did not load"
fi

# 9. Baselines
header baselines
baseline_failed=0
if ((BASELINES == 0)); then
    echo "skipped (--no-baselines)"
    note "baselines: skipped (--no-baselines)"
else
    sub_ok=1
    if git -C "$REPO_ROOT" submodule status policy/sail policy/bspline_policy 2>/dev/null | grep -q '^-'; then
        if ! run git -C "$REPO_ROOT" submodule update --init policy/sail policy/bspline_policy; then
            sub_ok=0
            baseline_failed=1
            note "baseline sail: failed (submodule init)"
            note "baseline bspline: failed (submodule init)"
        fi
    fi
    if ((sub_ok)); then
        for b in sail bspline; do
            if run "$REPO_ROOT/policy/setup_baseline_envs.sh" "$b"; then
                note "baseline $b: done"
            else
                baseline_failed=1
                note "baseline $b: failed"
            fi
        done
    fi
    if ((baseline_failed)); then
        note "baselines: on a machine without a GPU, re-run with --no-baselines, or with BASELINE_GPU_CHECK=0 to build them without the GPU check"
    fi
fi

# 10. Summary
summary
printf '\nWorkstation venv ready: source %s/.venv/bin/activate\n' "$REPO_ROOT"
exit "$baseline_failed"
