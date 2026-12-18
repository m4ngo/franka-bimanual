# source /home/franka/.venv/bin/activate

# FRAMOS pyrealsense2 — NOT on PyPI; must be installed from the local FRAMOS SDK build.
uv pip install --no-build-isolation ~/librealsense2/wrappers/python/

# Extra deps not pulled in by lerobot[all]
uv pip install net_franky "PyGObject<3.52" pyspacemouse dynamixel-sdk

# Install (editable). The packages use compat mode so editable installs play nice with namespace dirs.
# franka_config first: every other package reads config/*.yaml through it.
uv pip install --no-deps -e ~/franka_ws/config/franka_config                          -C editable_mode=compat
uv pip install --no-deps -e ~/franka_ws/robot/lerobot_camera_arv                      -C editable_mode=compat
uv pip install --no-deps -e ~/franka_ws/robot/lerobot_camera_framos                   -C editable_mode=compat
uv pip install --no-deps -e ~/franka_ws/robot/lerobot_robot_bimanual_franka           -C editable_mode=compat
uv pip install --no-deps -e ~/franka_ws/robot/lerobot_teleoperator_gello              -C editable_mode=compat
uv pip install --no-deps -e ~/franka_ws/robot/lerobot_teleoperator_spacemouse         -C editable_mode=compat
# The workspace itself (operate, calibration, policy, rollouts, sysid, viz), WITHOUT
# compat mode: the default editable install exposes only those six packages, while
# compat mode would put the whole repo root on sys.path (tests, robot, config as
# namespace packages).
uv pip install --no-deps -e ~/franka_ws

# Uninstall
# uv pip uninstall franka-ws franka_config lerobot_camera_arv lerobot_camera_framos \
#                  lerobot_robot_bimanual_franka \
#                  lerobot_teleoperator_gello lerobot_teleoperator_spacemouse

# multi-fast's interpreter is Python 3.11 and cannot install the workspace (it needs
# 3.12). Give it the same two paths an editable install would, in a .pth file.
# py=~/franka_ws/sysid/multi-fast/.venv/bin/python
# site="$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
# printf '%s\n' "$HOME/franka_ws" "$HOME/franka_ws/config/franka_config" > "$site/franka_ws.pth"

# Verify everything resolves to the uv venv
which python                  # should be /home/franka/.venv/bin/python
which lerobot-teleoperate     # should be /home/franka/.venv/bin/lerobot-teleoperate

# Verify the central config resolves (prints the control rate)
python -m franka_config get control.rates.control_fps
