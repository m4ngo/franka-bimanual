Details procedures, common errors, and codebase structure for working with the TRI setup.
To record a task, train SAIL, B-Spline and ZAP on Tillicum, and evaluate them on the arm, follow [TRAIN_AND_EVAL.md](TRAIN_AND_EVAL.md).
## Machines
workstation: franka@deepblue (on tailscale)
- username: franka
- password: weirdl@123

NUC (right arm controller)
- username: mario
- password: weirdl@123
- can be SSH from workstation through mario@192.168.3.10

NUC (left arm controller)
- username: luigi
- password: weirdl@123
- can be SSH from workstation through luigi@192.168.3.11

right franka
- controller IP at 192.168.201.10
- SCHUNK gripper IP at 192.168.2.20

left franka
- controller IP at 192.168.200.2
- SCHUNK gripper IP at 192.168.2.21

camera IPs
- "192.168.0.142": "BFS_23595723"
- "192.168.0.116": "FRAMOS_D71"
- "192.168.1.138": "BFS_23595719"
- "192.168.1.139": "BFS_23595720"
- "192.168.1.143": "BFS_23595724"
- "192.168.1.102": "FRAMOS_D63",

## Setup steps
These are steps that should be taken before running any teleop, recording, etc. Required for working with the arms

Enable Franka control interface (FCI)
- Turn on both Franka control boxes (black box beneath each arm)
- wait for frankas to start up
- From the workstation, open chrome and enter both franka IPs
- chrome may say it's 'unsafe' website, just ignore and continue
- unlock both Franka arms and make sure they are in 'execution' mode
- After arms are unlocked, go to the dropdown in the top right, click 'enable FCI'
- Once both frankas have the FCI enabled, they will have green lights indicated ready to run

Start controllers
- SSH into luigi and mario
- ensure mario can ping 192.168.201.10 and luigi can ping 192.168.200.2
- run `./start_control.sh`

If the arms ever error out, make sure to check
- That the control scripts on Mario and Luigi didn't crash. If they did, just re-run the scripts
- That the Franka UI didn't reach some 'unrecoverable' fault (very rare)

Once both loops are running and both arms are unlocked with FCI enabled, setup is ready to run

## Files/folders to note
Important folders on the workstation
- `~/franka_data` is where we store all the data from rollouts, datasets, etc. Please don't store those things in the git repo since they are big files. Every run gets its own dated folder `~/franka_data/<kind>/<dataset>/<timestamp>-<label>/` with a `manifest.json` (see `runs/README.md`; `python -m runs list` shows them)
- `~/franka_ws` is the actual workspace where you run all the scripts you want
	- all the things titled `lerobot_*` (under `robot/`) are the lerobot packages/wrappers used to interface between the various teleops/robots/cameras and the lerobot scripts
	- `~/franka_ws/operate` contains the scripts used to record, teleop, replay, bring up the rig and deploy the NUC servers; `rollouts/`, `policy/` and `viz/` hold the rollout, training and plotting scripts

## Quick start with scripts
First time on a fresh checkout: run `operate/setup_workstation.sh`. It builds `~/franka_ws/.venv` and the baseline venvs.

Before running any scripts, ensure you have the right environment activated: `source ~/franka_ws/.venv/bin/activate`

Teleop
- Before even running teleop, if its the first time running teleop after turning on the robots, you may need to calibrate the GELLOs
	- Sometimes the calibration is saved, but if the GELLOs got turned off last time or disconnected, they may become uncalibrated
	- Calibrate with `lerobot-calibrate --teleop.type=bimanual_gello --teleop.id=gello_teleop`, plus the same `--teleop.*` port flags `operate/teleop.sh` passes
    - The GELLOs home position looks like this: (note that the joints are all straight except the 90 degree angle in the elbow and the gripper is fully open) <img width="1344" height="1008" alt="IMG_7486" src="https://github.com/user-attachments/assets/156e1dd7-5d33-4302-948f-51686f9cdebe" />

- Ensure setup is ready. MAKE SURE THE GELLOs AREN'T COLLIDING. It can be helpful to prop them on a box in their 'default position' to ensure nothing goes wrong when teleop starts
- Run `./~/franka_ws/operate/teleop.sh`
- Teleop should start automatically, control using the GELLOs
- end teleop with `ctrl+C` on the script

recording
- Run `./~/franka_ws/operate/record_data.sh <repo_id> <number_of_episodes> <task_name> <resume>`
- `repo_id` is the huggingface dataset you're recording to. For example, I used `HuskyMango/test` when I was testing. This should be a repo that you have write access to
	- Also make sure you are logged into the right hugging face account using `hf login`
	- or logout if there is another huggingface user already logged in
- The recording is filed for you under `~/franka_data/recordings/<repo_id with / as __>/<timestamp>-record/dataset/`; there is no output folder argument
- `resume` is `true` to add episodes to the newest earlier recording of that `repo_id`, `false` for a new one
- The recording uses the GELLOs to teleop
- Once recording starts, Rerun Viewer will also open. Pressing the right arrow key while focused on Rerun Viewer ends an episode, and pressing it again starts the next episode
- Once all episodes are done, recording will automatically complete and uploaded to the given repository on HuggingFace

replay
- for replaying a specific episode from a huggingface dataset
- Run `./~/franka_ws/operate/replay.sh <repo_id> <episode_number>

train (one policy)
- for training the diffusion base policy alone on a specific huggingface dataset
- run `./policy/training/train_diffusion.sh <repo_id> <policy_repo_id> <batch_size> <steps> <resume>`
- You'll need a hugging face model which the trained model will be uploaded to. For example, I used `HuskyMango/test_act` when I was training a test ACT model
- once the script runs you sorta just let it rip

train (the whole comparison: diffusion base policy + SAIL + B-Spline)
- one yaml describes the run: the recording, a run name, wandb, and each trainer's knobs. Copy the template and edit it:
  - `cp policy/pipelines/libero-90-9.yaml policy/pipelines/<name>.yaml`
  - set `dataset` (the LeRobot repo id, found under `~/franka_data` or the HF cache), `name`, the epochs/steps, and `diffusion.policy_repo_id` (the Hub model the base policy is pushed to, or `null` to skip the push)
  - a misspelt key is an error, not a silent default
- start it: `python policy/train_pipeline.py start policy/pipelines/<name>.yaml`
  - converts the recording into the sysid / SAIL / B-Spline HDF5s in the foreground (`policy/prepare_baseline_datasets.py`), then launches all three trainings detached, so you can close the terminal
  - `parallel: false` in the yaml runs them one after another instead of all at once (three at once takes ~31 GB of the 32 GB GPU at the defaults, and the last one to reach the GPU can run out of memory -- see `retry` below)
  - nothing trains from scratch while an earlier run holds its work: for each stage, if an earlier run of the same recording under the same root ran the same training (`STAGE_IDENTITY` in the script lists the settings that count -- the `diffusion` knobs for the base policy; the `convert` section plus the stage's own knobs for SAIL and B-Spline -- and the run must carry the current `policy/diffusion_recipe.py` fingerprint), a finished one is linked in instead of trained again (`<stage>/` and `logs/<stage>.log` point at the earlier run; `status` shows `reused` with a `from` line), and otherwise the newest checkpoint of a stopped or failed one is copied in and the training resumes from it (`status` shows the `from` line and `resuming`). Diffusion resumes exactly (lerobot restores step, optimizer and schedule, and `policy/training/lerobot_train_recipe.py` the live weights and EMA; it carries on the earlier wandb run, or runs without wandb if that run was deleted, since lerobot can only resume into the run it started). B-Spline resumes exactly (model, EMA, optimizer, epoch, step; `policy/bspline_bridge/bspline_train.py` keeps the epoch budget and learning-rate schedule right). SAIL resumes the model, EMA and learning-rate schedule at the epoch count; robomimic saves no optimizer state, so AdamW's moments restart. `start --retrain <stage>` (repeatable, or `all`) trains from scratch regardless
  - `start --dry-run` prints the exact commands without running anything; `start --no-train` only converts
- watch it: `python policy/train_pipeline.py status` (the newest run under `~/franka_data/training`, or pass a run directory)
  - per stage: state, pid, elapsed, progress (`step 54800/200000 loss 0.012`, `epoch 31/501`, SAIL's precise fraction), newest checkpoint, wandb link, log path
  - a failed stage also shows its `error` (the last exception line of its log, e.g. `torch.OutOfMemoryError: CUDA out of memory ...`) and the `retry` command for it
  - `python policy/train_pipeline.py summary` writes `summary.png` (the three loss curves over the same table) at any time; the runner writes it itself when the last training ends
  - `python policy/train_pipeline.py stop` kills the runner and every training it started
- if a stage fails: `python policy/train_pipeline.py retry <stage>` (newest run, or pass the run directory)
  - the stage's log moves to `logs/<stage>.attempt<N>.log` and it is launched again from the last checkpoint it left under the run (diffusion's `checkpoints/last`, B-Spline's `checkpoints/latest.ckpt`, SAIL's newest `model_epoch_N.pth`; SAIL's labelling of the HDF5 is kept too)
  - while other stages are still training the retry waits for them to end, since the three share the GPU; `--now` launches at once
  - a stage that ran out of GPU memory while the others were training is requeued this way once on its own, so a `parallel: true` run with one OOM finishes by itself
  - the runner takes the request within a few seconds; if it has exited (or predates `retry`), a new one is started and takes over once the old one is gone
- everything for one run lives in one directory:
  ```
  ~/franka_data/training/<dataset>/<timestamp>-<name>/
    manifest.json  config.yaml  pipeline.json  links.md  summary.png
    datasets/{sysid,sail,bspline}.hdf5
    diffusion/checkpoints/last/pretrained_model     run_residual.py --base-policy
    bspline/<ts>/checkpoints/latest.ckpt            bspline_rollout.sh --ckpt
    sail/<ts>/models/model_epoch_N.pth              sail_rollout.sh --ckpt
    logs/{convert,diffusion,bspline,sail,pipeline}.log
  ```
- notes
  - every run converts its own copy of the HDF5s (~2.2 GB at 224x224) on purpose: SAIL's labelling writes into the file in place, so two runs with different `err_threshold`s must not share one
  - checkpoints are large (about 1 GB each); keep `save_freq` / `checkpoint_every` / `save_every` at the template's values unless you want dozens of them
  - wandb: `wandb.enable: false` turns it off for all three; the SAIL trainer needs a wandb entity and takes your `wandb login` default unless `wandb.entity` is set
  - rolling the results out is described under `rollouts/baselines/ROLLOUT.md`; the short version is below

roll out (the three methods)
- SAIL: `./rollouts/baselines/sail_rollout.sh --start-server --ckpt <run>/sail/<ts>/models/model_epoch_N.pth --guide-config policy/sail/robomimic/SAIL/guide_template/base_cfg_weight_1.json --rig=single_arm_right --num-episodes 10`
- B-Spline: `./rollouts/baselines/bspline_rollout.sh --start-server --ckpt <run>/bspline/<ts>/checkpoints/latest.ckpt --rig=single_arm_right --speed-up-times 1.0 --num-episodes 10`
- ours: `python rollouts/residual/run_residual.py --base-policy <run>/diffusion/checkpoints/last/pretrained_model --residual-policy best.pt --num-episodes 10` (`--no-residual` runs the base policy alone)
- before the first rollout of a new baseline checkpoint, start its server on its own and run `python policy/check_policy_server.py sail|bspline` (a handshake plus one synthetic inference, no arm)
- each run files itself under `~/franka_data/rollouts/<train-dataset>/<timestamp>-<method>/`; `python viz/rollout_summary.py <train-dataset>` prints every method's success rate and time side by side

roll out
- for rolling out a policy on a specific huggingface model
- run `./~/franka_ws/operate/rollout_policy.sh <repo_id> <number_of_episodes> <policy_repo_id>`
- In this case, `<repo_id>` is the repo you want the trajectory to be uploaded to, which can be helpful for debugging or evaluating the policy
- The trajectories are filed under `~/franka_data/recordings/<repo_id with / as __>/<timestamp>-record/dataset/`; there is no output folder argument

### Single-arm (right arm only)

These scripts control only the right Franka arm (mario NUC, `192.168.201.10`). For single-arm work you only need the right control box powered, FCI enabled, and `./start_control.sh` running on mario — the left arm and luigi NUC can stay off.

Hardware used by the single-arm wrapper:
- Right GELLO: `/dev/ttyUSB0`
- Right SpaceMouse: `/dev/hidraw3`
- Cameras: right wrist (`cam_3_wrist`, `cam_4_wrist`) and workspace scene (`cam_2_scene`)

teleop
- One script, four leader/mode pairings: `~/franka_ws/operate/single_arm_teleop.sh <mode>`
  - `spacemouse_delta` (default) — SpaceMouse, EE_DELTA
  - `spacemouse_ee` — SpaceMouse, EE_POS (target seeded from the arm's real pose on start)
  - `gello_ee` — GELLO, EE_POS via FR3 forward kinematics
  - `gello` — GELLO, JOINT_POS
- The control mode follows from the mode; there is no separate flag for it.
- End teleop with `ctrl+C`

recording (homed)
- Each episode starts by driving the arm to a saved home pose in `~/franka_ws/config/home_poses/`. Pose files are JSON with `r_q` (7 joint angles) and `gripper` (0=closed, 1=open); see `config/home_poses/home_pose.json` for the default.
- Homed recording, same four modes as teleop:
  - `~/franka_ws/operate/single_arm_record_data_homed.sh <repo_id> <num_episodes> <task> <resume> <home_pose_name> [spacemouse_delta|spacemouse_ee|gello_ee|gello] [depth]`
  - Example: `~/franka_ws/operate/single_arm_record_data_homed.sh HuskyMango/test_single 10 pick_block false home_pose gello_ee true`
- `home_pose_name` is the filename stem (e.g. `home_pose` loads `config/home_poses/home_pose.json`)
- The dataset lands in `~/franka_data/recordings/HuskyMango__test_single/<timestamp>-record/dataset/`
- `resume` is `true` to append to the newest earlier recording of that `repo_id`, `false` for a fresh run
- `depth` is `true` (default) to include depth point-cloud observations, or `false` for RGB-only
- During recording, right arrow ends the current episode early, left arrow re-records it, and Escape stops the session. Press Enter in the terminal between episodes when prompted.

rollout (homed)
- Rolls out a pretrained policy on the right arm; each episode homes the arm first.
- `~/franka_ws/operate/single_arm_rollout_policy_homed.sh <repo_id> <num_episodes> <policy_repo_id> <home_pose_name> [control_mode] [depth]`
- Example: `~/franka_ws/operate/single_arm_rollout_policy_homed.sh eval_test 5 HuskyMango/test_act home_pose EE_POS true`
- `<repo_id>` should start with `eval_` (LeRobot dataset naming convention for eval rollouts)
- `control_mode` is `JOINT_POS`, `EE_POS` (default), or `EE_DELTA` and must match how the policy was trained

## Common errors
teleop
- Sometimes, teleop will die on its own because of 'UDP timeout'. This usually indicates an error that happened with the arms but wasn't sent to the teleop. Check the SSH for Mario and Luigi, where there is likely to be a more descriptive error mode
- teleop will also die if a rough collision occurs. This is less common, since the force and torque tolerances for the TRI setup have been set relatively high. If this occurs, check the Franka UI for instructions. If there is no issues, teleop can be run again as normal. If there are issues, Franka UI may require a manual recalibration
- If the teleop ends in a poor position, such as the arms being in a dangerous pose to each other (like wrapped around each other) you can manually move the arms back to a safe position using the Franka UI. With the arms unlocked, set them from 'Execution' mode to 'Program'. Then, you can lightly squeeze the black buttons on the end effector together and slowly guide the arm back to position
- gripper issues: still working on it. The grippers are very unresponsive at the moment...

## After updating deepblue
The repo layout changed (folders `robot/`, `operate/`, `policy/`, `rollouts/`, `viz/`, `calibration/`, `sysid/multi-fast`). After pulling it on deepblue:
- `git submodule sync && git submodule update --init` (the submodules now live at `policy/sail`, `policy/bspline_policy` and `sysid/multi-fast`)
- remove the old empty `multi-fast/` and `baselines/` folders if git left them behind
- rebuild the environments: `operate/setup_workstation.sh` (also rebuilds `.venv-sail` and `.venv-bspline`)
- rebuild `sysid/multi-fast/.venv` the way multi-fast builds it (see its own README)
- re-run `operate/deploy_nuc_server.sh mario` and `operate/deploy_nuc_server.sh luigi`, since the NUCs run their own copy of the server code
