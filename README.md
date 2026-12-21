# Bimanual Franka FR3 at TRI

Real-world control stack for two Franka FR3 arms: LeRobot plugin packages plus
scripts that run the usual `lerobot-teleoperate`, `lerobot-record`,
`lerobot-replay` and `lerobot-train` commands on this hardware. This file is the
way in: power up the rig and run the main scripts.

## Documents

- [CLAUDE.md](CLAUDE.md): orientation and hard rules for agents working in this repo.
- [docs/ENTRYPOINTS.md](docs/ENTRYPOINTS.md): every record, replay, rollout and compare script, grouped by purpose.
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md): errors on the arms, NUCs, grippers and cameras, and what to check.
- [docs/EPISODE_HDF5.md](docs/EPISODE_HDF5.md): the `episodes.hdf5` file format.
- [docs/TRAIN_AND_EVAL.md](docs/TRAIN_AND_EVAL.md): record, train on Tillicum, evaluate on the arm.
- [docs/TRAIN_AND_EVAL_SIM.md](docs/TRAIN_AND_EVAL_SIM.md): the same loop in simulation.
- [config/README.md](config/README.md): the `config/*.yaml` files, the single source of every environment constant.
- [runs/README.md](runs/README.md): dated run folders.
- [tests/README.md](tests/README.md): the offline checks.
- [robot/README.md](robot/README.md): the five robot packages and how they fit.
- [robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md](robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md): the path from an action to joint torque.
- [robot/lerobot_robot_bimanual_franka/README.md](robot/lerobot_robot_bimanual_franka/README.md): the follower package.
- [robot/lerobot_teleoperator_gello/README.md](robot/lerobot_teleoperator_gello/README.md): GELLO leaders.
- [robot/lerobot_teleoperator_spacemouse/README.md](robot/lerobot_teleoperator_spacemouse/README.md): SpaceMouse leaders.
- [policy/README.md](policy/README.md): converting, training and comparing SAIL, B-Spline and the diffusion base policy, including `train_pipeline.py`.
- [policy/SAIL.md](policy/SAIL.md): the SAIL baseline.
- [policy/BSPLINE_POLICY.md](policy/BSPLINE_POLICY.md): the B-Spline baseline.
- [policy/cluster/README.md](policy/cluster/README.md): the training container and Tillicum job.
- [rollouts/baselines/ROLLOUT.md](rollouts/baselines/ROLLOUT.md): rolling out SAIL and B-Spline on the arm.
- [rollouts/libero_sim/LIBERO_SIM.md](rollouts/libero_sim/LIBERO_SIM.md): rollouts in the LIBERO simulation.
- [rollouts/residual/STUDENT_INPUT_PARITY.md](rollouts/residual/STUDENT_INPUT_PARITY.md): what the student policy sees, sim against real.
- [rollouts/REACH.md](rollouts/REACH.md): the real reach task.
- [sysid/SYSID.md](sysid/SYSID.md): gain and friction identification.

## Machines

- **deepblue**: the workstation (`franka@deepblue`, on Tailscale). Run every script here.
  The workspace is `~/franka_ws` and its venv is `~/franka_ws/.venv`.
- **mario**: NUC for the right arm, `mario@192.168.3.10`.
- **luigi**: NUC for the left arm, `luigi@192.168.3.11`.

Ask the lab for the logins. Do not write them in this repo.

Arm addresses, grippers, cameras and USB devices must match `config/`; check there, not here:
[arms.yaml](config/arms.yaml) (arms, grippers), [cameras.yaml](config/cameras.yaml) (seven cameras),
[teleop.yaml](config/teleop.yaml) (GELLO ports, SpaceMouse), [rig.yaml](config/rig.yaml) (which arms and
cameras each profile uses). `python -m franka_config arm right` prints what the stack will use.
If the hardware differs, change `config/`, not the scripts.

## Setup before running

Do this before any teleop, recording or rollout. On the workstation, first run
`source ~/franka_ws/.venv/bin/activate` (build it with `operate/setup_workstation.sh`
on a fresh checkout); `deploy_nuc_server.sh` and `open_fci.sh` read `config/` through it.

Enable the Franka control interface (FCI):
- Turn on both control boxes (under each arm) and wait for the arms to start.
- Open Desk for each arm. Run `operate/open_fci.sh <mario|luigi|left|right>`
  (it only forwards local port 443 to that arm over ssh, with `sudo`, using
  `~/.ssh/id_ed25519` or the key in `SSH_KEY`; leave it running), then open the arm's address
  from `config/arms.yaml` in Chrome on the workstation. Chrome may call the site unsafe; continue anyway.
- Unlock each arm, set Execution mode, then choose "Enable FCI" in the top right dropdown. Green lights mean ready.

Start the NUC servers from the workstation: `operate/deploy_nuc_server.sh mario` (right arm)
and `operate/deploy_nuc_server.sh luigi` (left arm).

This copies the server code and the `torque:` config to the NUC and starts the
server. The log is `~/pylibfranka_server.log` on the NUC. Stop it with
`operate/kill_nuc_server.sh mario|luigi`. A gain change reaches the arm only after a new deploy.

Do not use `operate/bringup.sh` to start the servers: it still launches the
older `start_control.sh`, which this stack cannot use.

Data lives in `~/franka_data`, never in the repo. Each run is a dated folder
`~/franka_data/<kind>/<dataset>/<timestamp>-<label>/` with a `manifest.json`;
`python -m runs list` shows them.

## Quick start

Run the commands below from `~/franka_ws` with the venv active (see Setup).
`operate/setup_workstation.sh` also builds the baseline venvs.

### Teleop (bimanual, GELLO)

1. Calibrate the GELLOs if they were turned off or unplugged since last time:
   `lerobot-calibrate --teleop.type=bimanual_gello --teleop.id=gello_teleop`.
   The home position has every joint straight except the 90 degree elbow, and
   the gripper fully open:
   <img width="1344" height="1008" alt="GELLO home position" src="https://github.com/user-attachments/assets/156e1dd7-5d33-4302-948f-51686f9cdebe" />
2. Keep the two GELLOs from colliding; propping them on a box in their default position helps.
3. Run `operate/teleop.sh`. Teleop starts on its own. End it with `ctrl+C`.

### Record

`operate/record_data.sh <repo_id> <number_of_episodes> <task_name> <resume>`
- `repo_id` is the Hugging Face dataset to write, for example `HuskyMango/test`. Run `hf login` first.
- `resume` is `true` to add to the newest earlier recording of that `repo_id`, `false` for a new one.
- It is filed under `~/franka_data/recordings/<repo_id with / as __>/<timestamp>-record/dataset/`.
- The script runs with `--display_data=false`, so no viewer opens. To watch, run a local Rerun
  viewer on the workstation and forward its ports over ssh (see the script's header).
  The right arrow ends an episode.
  The dataset is uploaded when all episodes are done.

### Replay and roll out

`operate/replay.sh <repo_id> <episode_number>` replays one episode.

`operate/rollout_policy.sh <repo_id> <number_of_episodes> <policy_repo_id>` rolls out a
Hugging Face policy on both arms, filing the trajectories like a recording under `repo_id`. For the SAIL, B-Spline and diffusion methods use the commands in
[policy/README.md](policy/README.md) and
[rollouts/baselines/ROLLOUT.md](rollouts/baselines/ROLLOUT.md).

### Train

For one policy, run
`policy/training/train_diffusion.sh <repo_id> <policy_repo_id> <batch_size> <steps> <resume>`.
`policy_repo_id` is a Hugging Face model repo you can write to. For the whole comparison (diffusion base policy, SAIL and B-Spline) from one yaml:

```bash
cp policy/pipelines/libero-90-9.yaml policy/pipelines/<name>.yaml   # set dataset, name, steps
python policy/train_pipeline.py start policy/pipelines/<name>.yaml
python policy/train_pipeline.py status
```

[policy/README.md](policy/README.md) covers `status`, `retry`, `stop`, resuming and the run
folder. The full loop on Tillicum is [docs/TRAIN_AND_EVAL.md](docs/TRAIN_AND_EVAL.md).

## Single-arm

The single-arm scripts take a rig profile from `config/rig.yaml`. With no `--rig`, they use
`default_single_arm_profile`, which is `single_arm_right`: the right arm on mario, with the
right-hand leader. Its cameras, depth camera, leader device and control mode come from that
profile, not from this file. `single_arm_franka` drives the left arm under the same `r_` key
prefix, so the key prefix is not the physical arm; always look at the profile.
For the right arm you need only its control box on, FCI enabled and the server on mario.

- Teleop: `operate/single_arm_teleop.sh <mode>`, with `--rig=<profile>` to pick another
  rig. Modes: `spacemouse_delta` (default, EE_DELTA), `spacemouse_ee` (EE_POS, seeded from the
  arm's pose), `gello_ee` (EE_POS through forward kinematics) and `gello` (JOINT_POS). The
  control mode follows from the mode. End with `ctrl+C`.
- Homed recording: `operate/single_arm_record_data_homed.sh <repo_id> <num_episodes> <task> <resume> <home_pose_name> [mode] [depth] [rig]`.
  Each episode starts by driving the arm to `config/home_poses/<home_pose_name>.json`
  (for example `home_pose`). `mode` is the teleop mode above (default `gello_ee`), `depth` is
  `true` (default) or `false`, and `rig` is `single_arm_right` or `single_arm_franka`
  (default from `config/rig.yaml`). Example:
  `operate/single_arm_record_data_homed.sh HuskyMango/test_single 10 pick_block false home_pose gello_ee true`.
  Right arrow ends an episode, left arrow re-records it, Escape stops the session. Press
  Enter in the terminal between episodes when prompted.
- Homed rollout: `operate/single_arm_rollout_policy_homed.sh <repo_id> <num_episodes> <policy_repo_id> <home_pose_name> [control_mode] [depth]`.
  `repo_id` should start with `eval_`. `control_mode` is `JOINT_POS`, `EE_POS` (default) or
  `EE_DELTA` and must match how the policy was trained. The script has no rig argument: it
  always runs the default rig from `config/rig.yaml`.

## Common errors

- Teleop dies with "UDP timeout": read `~/pylibfranka_server.log` on the NUC for the real error.
- Teleop dies after a rough collision, or an arm will not move: check that the NUC server is still running (deploy again if not) and that Desk shows no fault.
- An arm ends in a bad pose: with the arm unlocked, switch it from Execution to Program in Desk,
  squeeze the two black buttons on the end effector and guide it back by hand.
- Grippers, Desk modes, FCI, cameras: see [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## After updating deepblue

After pulling a change that moves folders or submodules:
- `git submodule sync && git submodule update --init`. The submodules are `policy/sail`,
  `policy/bspline_policy` and `sysid/multi-fast`.
- Rebuild the environments with `operate/setup_workstation.sh`. It also rebuilds `.venv-sail` and `.venv-bspline`.
- Rebuild `sysid/multi-fast/.venv` the way multi-fast documents it.
- Re-run `operate/deploy_nuc_server.sh mario` and `operate/deploy_nuc_server.sh luigi`: the NUCs run their own copy of the server code.
