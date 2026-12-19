# tests

Every check that needs no arm, NUC, camera, HID device, running policy server or
GPU checkpoint lives here, one folder per layer:

| folder | covers |
|---|---|
| `repo_tests/` | the repo's own layout and the doc links |
| `config_tests/` | `franka_config` and `config/*.yaml` |
| `control_tests/` | the OSC controller, robot stack and grippers against robosuite |
| `calibration_tests/` | camera calibration math |
| `policy_tests/` | shared policy helpers |
| `rollouts_tests/` | rollout loops against fake arms and servers |
| `sysid_tests/` | identification and excitation code |
| `viz_tests/` | plots and rollout summaries |
| `runs_tests/` | the `runs` package: dated run folders, manifests, `python -m runs` |

Hardware bring-up tools (`operate/check_*`, `calibration/check_camera_calibration.py`,
`rollouts/residual/check_ee_vel.py`, `policy/check_policy_server.py`,
`policy/check_rtc_sampler.py`) stay next to their code and are not part of the suite.

## Run

    python tests/run_all.py                  # everything, from any directory
    python tests/run_all.py --layer config   # one layer; repeat --layer for more
    python tests/run_all.py --list           # each check's needs and whether they are met
    python tests/run_all.py -v               # stream every check's output

Each check runs as its own process; exit code 0 is a pass. The run ends with
`N passed, N failed, N skipped` and the skipped checks grouped by reason, and
exits 1 if anything failed. Children get `PYTHONPATH` set to the repo root,
`config/franka_config` and each `robot/*` folder, so checks import the repo's code
with or without the editable installs.

## Skips

A check lists what it needs: Python modules, the `sysid/multi-fast` submodule, another
interpreter, or a path under `$HOME`. If any is missing the check is skipped and
the first missing need is printed. Skipped is never counted as passed. On the
workstation (venv active, submodules checked out) nothing should skip.

## Add a check

1. Put `test_<name>.py` (functions named `test_*`, a `main()` that exits 1 on failure) or
   `check_<name>.py` in the layer's folder. Do not add `__init__.py` files or edit `sys.path`.
2. Register it in `REGISTRY` in `run_all.py` with its layer, arguments and needs. Read the
   file's module-top imports through the repo modules it pulls in to list every third-party
   module; importing `lerobot_robot_bimanual_franka` needs `lerobot` and `rpyc`.
3. Run `python tests/run_all.py --list`. A `test_*` or `check_*` file that is not registered
   fails the run.
