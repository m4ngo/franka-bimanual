# SAIL, B-Spline and ZAP on LIBERO

The sim half of the comparison we run on the FR3. Same env, same init states,
same clock for every method:

- **SAIL**, **B-Spline** -- trained here from LIBERO demos.
- **dp** -- our diffusion base, trained on the same demos by the same recipe
  (`policy/diffusion_recipe.py`), alone and under the ZAP residual
  ([The matched comparison](#the-matched-comparison)).
- **pi05** -- multi-fast's base policy, pretrained.

Every rollout runs on the plant the policy's demos were recorded on: robosuite's
stock plant for LIBERO's own demos, the fitted `sysid_2026_09_16` plant for
demos re-recorded there ([The environment](#the-environment)), or
`default_uncouple_false` for pi0.5 rollouts recorded there
([pi0.5 rollouts as demos](#pi05-rollouts-as-demos)).
`policy/README.md` is the hardware side; `rollouts/baselines/ROLLOUT.md` covers run
directories.

**To train and evaluate all four on libero_10, libero_goal and libero_spatial,
follow [NEW_DIFFUSION_POLICY_ARCH.md](../../NEW_DIFFUSION_POLICY_ARCH.md).** It is
the copy-paste runbook, from converting the demos to the report's charts, on the
stock plant. This file explains how each step works.

## Setup, once

```bash
source ~/franka_ws/.venv/bin/activate
./policy/setup_baseline_envs.sh          # builds .venv-sail, .venv-bspline
```

Idempotent. `sysid/multi-fast/.venv` must already exist -- it is the only interpreter
with robosuite, libero and openpi.

## The matched comparison

SAIL, B-Spline, base dp and base dp + ZAP on one dataset, one recipe and one
plant, as on the arm: only what each policy reads and predicts differs. Piloted
on libero_90 task 9 (bowl on plate, the sim twin of the real task).

### 1. Re-record the demos on the comparison plant (workstation)

```bash
cd ~/franka_ws/sysid/multi-fast
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv/bin/python sysid/multi-fast/scripts/libero/regenerate_on_plant.py \
    ~/libero_data/libero_90/KITCHEN_SCENE1_put_the_black_bowl_on_the_plate_demo.hdf5 \
    --out-dir ~/libero_data_sysid/libero_90
```

Prints one line per demo and `kept 40 of 45 on sysid_2026_09_16`. Each step
commands the stock run's recorded OSC goal through `target_slot_to_delta`
against the pose measured on the fitted plant
([`replay`](../../sysid/multi-fast/scripts/libero/regenerate_on_plant.py#L66)), so the
arm follows the demonstrated path while friction slows it: on task 9 it trails
the stock path by 6 cm (median of the per-demo maximum) in the fast approach and
catches up to under 1 cm in the slow phases, and about 20 steps per demo hit
LIBERO's 5 cm step limit, so their stored goal is the clipped one the controller
ran. Holding the last goal 40 more steps keeps the same 40: the 5 failures are
not lag at the end. Fields come from
[`DemoRecorder`](../../sysid/multi-fast/scripts/libero/regenerate_libero_dataset.py#L102),
which `regenerate_libero_dataset.py` records with too. `--stock` replays on the
stock plant instead; on its own source it reproduces the goals to 2e-6 rad and
the reached path to 1.4e-5 m, which is the check that the replay is right.

### 2. Three training sets from that one file

```bash
cd ~/franka_ws && source .venv/bin/activate
python -m rollouts.libero_sim.dataset \
    ~/libero_data_sysid/libero_90/KITCHEN_SCENE1_put_the_black_bowl_on_the_plate_demo.hdf5 \
    --out-dir ~/franka_data/training/libero_90_sysid_2026_09_16/<ts>-prep/task_9
```

29 s. Writes `sail.hdf5` and `bspline.hdf5` there and the dp's LeRobot dataset at
`~/.cache/huggingface/lerobot/libero_90_sysid_2026_09_16/task_9`
([`convert_lerobot`](dataset.py#L210)), all from the same demos
and 84x84 frames. The id is `<suite>_<plant>/task_<i>`
([`default_repo_id`](dataset.py#L195)), so nothing re-recorded is
filed beside the stock-plant `libero_90/...` runs. The dp reads B-Spline's exact
input (`robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`, 9 wide) and
predicts B-Spline's commanded pose as `[x, y, z, qx, qy, qz, qw, gripper]`, the
real base's `EE_POS` without kp/kd ([`lerobot_episode`](dataset.py#L159)).
Images are the `image` dtype (lossless PNG), not video, so the dp trains on the
baselines' pixels: on task 9 all three files agree bit for bit on images and
state, and the dp's quaternion matches B-Spline's rotation vector to 5e-8 rad.

### 3. Train all three on Tillicum, one 100k-step budget

From the workstation (password + Duo once; the connection is reused 30 min):

```bash
cd ~/franka_ws
CLUSTER_DATA=/gpfs/scrubbed/atsai06/franka_home/franka_data   # Tillicum keeps its own baseline_prep/, policies/ and outputs/ layout
bash policy/tillicum/sync.sh code
bash policy/tillicum/sync.sh lerobot libero_90_sysid_2026_09_16/task_9
rsync -a --mkpath --partial --info=progress2 --include='task_*/' --include='*.hdf5' --exclude='*' \
    ~/franka_data/training/libero_90_sysid_2026_09_16/<ts>-prep/ \
    atsai06@tillicum.hyak.uw.edu:$CLUSTER_DATA/baseline_prep/libero_90_sysid_2026_09_16/
```

On the Tillicum login node:

```bash
bash /gpfs/scrubbed/$USER/tillicum/submit_libero_train.sh libero_90_sysid_2026_09_16 --tasks 9 --steps 100000 --apply
bash /gpfs/scrubbed/$USER/tillicum/submit_diffusion_train.sh libero_90_sysid_2026_09_16/task_9 \
    --steps 100000 --name recipe-100k --apply -- --ee-state=as-recorded
```

`--ee-state=as-recorded` tells `lerobot_train_recipe.py` the state is already the
end-effector pose ([`pop_ee_state`](../../policy/training/lerobot_train_recipe.py#L106));
without it the run stops at `expected [7 joints, gripper] states, got width 9`.
Everything else -- widths, AdamW, EMA, batch 64, the 76 crop of 84 -- is the
recipe's, logged as `crop (76, 76) of (84, 84) images`. A local 1000-step run
went at 12 steps/s on the 5090. Then back on the workstation:

```bash
bash policy/tillicum/sync.sh fetch libero_90_sysid_2026_09_16/task_9
```

### 4. The dp policy server

The dp checkpoint is lerobot 0.5.1's and `sysid/multi-fast/.venv` pins lerobot 0.1.0
for openpi, so the base runs in the workspace venv behind ZMQ
([`DPPolicyServer`](../../policy/dp_bridge/policy_server.py#L63)) and both rollout harnesses
ask it for chunks. It plans with [`ChunkPolicy`](../../policy/lerobot_inference.py#L50), the
code `run_residual.py`'s `BasePolicy` plans with on the arm, and it is stateless:
each request carries its own two consecutive control-step frames. 33 ms per
window on the 5090. For the steps below, in its own terminal:

```bash
cd ~/franka_ws
.venv/bin/python policy/dp_bridge/policy_server.py --port 5557 --ckpt-path \
    ~/franka_data/training/libero_90_sysid_2026_09_16__task_9/<ts>-tillicum/diffusion/recipe-100k/checkpoints/last/pretrained_model
```

### 5. ZAP on the dp base (multi-fast)

The `_dp` task suffix swaps pi0.5 for this base
([`dp_base_overrides`](../../sysid/multi-fast/scripts/task_config.sh#L88)): target mode,
chunk-relative, the 256-rendered 84x84 frames and the comparison gripper. The
`lerobot_dp` base ([`LeRobotDPBaseWrapper`](../../sysid/multi-fast/utils/base_policy_utils.py#L1036))
turns the server's absolute poses into the chunk-relative OSC units the residual
composes in, as `env_wrapper.chunk_to_relative` does on the arm, and refuses a
server, frame size or environment that is not the one the base was trained for
([`_load_lerobot_dp_policy`](../../sysid/multi-fast/utils/base_policy_utils.py#L1118)). The
previous frame travels in the observation as `<key>_prev`
([`_with_prev`](../../sysid/multi-fast/utils/envs/wrappers.py#L511)): FAST draws the base
twice per state, so a history kept by the base would queue one frame twice. The
replay buffer leaves those keys out
([FAST's buffer](../../sysid/multi-fast/stable-baselines3/stable_baselines3/fast/fast.py#L375)).

Base stats and references, on the workstation, with the server up:

```bash
cd ~/franka_ws/sysid/multi-fast
export DP_BASE_CKPT=~/franka_data/training/libero_90_sysid_2026_09_16__task_9/<ts>-tillicum/diffusion/recipe-100k/checkpoints/last/pretrained_model
UV_NO_SYNC=1 ARM_FILTER=dp_recipe TASKS=libero_90_9 EXTRA_OVERRIDES="plant=sysid_2026_09_16" \
    OUT_DIR=logs/action_space_sweep/dp_recipe_l90_9_p0916 bash sysid/multi-fast/scripts/libero/eval_action_space_sweep.sh "" 50 10
.venv/bin/python sysid/multi-fast/scripts/libero/sweep_to_base_stats.py logs/action_space_sweep/dp_recipe_l90_9_p0916
UV_NO_SYNC=1 bash sysid/multi-fast/scripts/utils/precompute_references.sh libero_90_dp libero.task_id=9 plant=sysid_2026_09_16
```

The stats land at `cfg/base_stats/libero/dp_recipe/sysid_2026_09_16/libero_90/task_9.yaml`.
Base success there decides whether a teacher is worth training: libero_goal 0/3/6
were dropped for pi0.5 at 0.08 to 0.60.

The teacher, collection and student use `77bb0d2a`'s settings (the pi0.5 task-9
teacher, from its `.hydra/overrides.yaml` on Tillicum) with only the task name
changed to `libero_90_9_dp`. The teacher sees the comparison gripper too: this
base learned its grasp timing at gripper speed 0.05, and on the stock 0.01 it
would close five times too slowly. In a Slurm job,
[`start_dp_server`](../../sysid/multi-fast/scripts/task_config.sh#L122) starts the server
for each run when the job exports `DP_SERVER_SH` (this repo's
`policy/tillicum/dp_server.sh`) and `DP_BASE_CKPT` as the server sees it
(a path under the job's `$FRANKA_POLICIES_ROOT`, the cluster's own `policies/` tree); its image is `Dockerfile.dp`.

### 6. Evaluate all four in the one environment (workstation)

SAIL and B-Spline, 50 episodes = the suite's 50 start states:

```bash
cd ~/franka_ws && source .venv/bin/activate
python -m rollouts.libero_sim.evaluate ~/franka_data/training/libero_90_sysid_2026_09_16/<ts>-prep \
    --tasks 9 --backend sail bspline --num-episodes 50
```

The base alone through the same loop, as a cross-check on the harness below:

```bash
./rollouts/libero_sim/libero_rollout.sh --backend dp --start-server --suite libero_90 --task 9 --num-episodes 50 --ckpt \
    ~/franka_data/training/libero_90_sysid_2026_09_16__task_9/<ts>-tillicum/diffusion/recipe-100k/checkpoints/last/pretrained_model
```

Base dp + ZAP, and the base alone in the same process, with the server up:

```bash
cd ~/franka_ws/sysid/multi-fast
export DP_BASE_CKPT=~/franka_data/training/libero_90_sysid_2026_09_16__task_9/<ts>-tillicum/diffusion/recipe-100k/checkpoints/last/pretrained_model
for base in False True; do
  UV_NO_SYNC=1 bash sysid/multi-fast/scripts/distill/eval.sh libero_90_dp libero.task_id=9 plant=sysid_2026_09_16 \
      libero.comparison_env=true n_eval=50 env.n_envs=10 eval_base=$base \
      student.log_dir=$HOME/checkpoints student.id=<the new student> student.checkpoint=best
done
cd ~/franka_ws
python -m rollouts.libero_sim.import_eval_distill \
    ~/checkpoints/<the new student>/libero_90_9/comparison.json --sweep-id zap
python -m rollouts.libero_sim.import_eval_distill \
    ~/checkpoints/<the new student>/libero_90_9/comparison_base.json --sweep-id dp
python viz/rollout_summary.py libero_90_sysid_2026_09_16/task_9
```

`libero.comparison_env=true` puts eval_distill in the environment the other three
run in ([`_comparison_setup`](../../sysid/multi-fast/eval_distill.py#L875)): worker *i*
starts at states *i*, *i* + n_envs, ..., each scored once
([quota](../../sysid/multi-fast/eval_distill.py#L608)) -- without it the first `n_eval`
episodes to finish count, which favours quick successes -- and the settle
commands the gripper open, as the demos were regenerated, instead of holding it
at 0 ([the settle action](../../sysid/multi-fast/utils/envs/wrappers.py#L362)).
[`import_eval_distill`](import_eval_distill.py) files both runs as
`multifast` and `dp`, under LIBERO's own task name so the report lines them up
with the other methods' rows, and with each episode's wrist force when the
`comparison.json` has it (eval_distill writes it since 2026-10-29).
`--sweep-id` tags them for `rollout_report.py` ([Read results](#read-results)),
which draws nothing without one. `rollout_summary.py` tags each run with its
environment and prints `NOT COMPARABLE` when a table mixes two.

Checked on task 9 before any training, with a 1000-step dp:

| check | result |
|---|---|
| the 40 re-recorded labels through `SimTask` + `Stepper` | 40/40 succeed; reached path 1e-7 m from the recording (worst demo 0.4 mm) |
| the same labels through `lerobot_dp`'s conversion and ZAP's executor, zero residual | 6/6 succeed; 2.3 mm worst, the one-substep lag of the observed pose behind the latched anchor |
| multi-fast's observation vs `SimTask.observe`, same start state, one env per process | bit-identical, images and `<key>_prev` included, with or without point-cloud rendering |
| the server's input path vs LeRobot's training loader, same noise | bit-identical chunks |
| `debug_run.sh libero_90_9_dp` | trains and evaluates against the server |

Two envs in one process do not render identically -- 9% of pixels differed by up
to 195 levels on identical sim states -- so compare harnesses across processes.

| symptom | cause |
|---|---|
| `lerobot_dp base: the base's demos were recorded in a different environment` | `plant=` missing, or the gripper is not `cfg/distill/eval.yaml`'s |
| `lerobot_dp base: the server holds ..., not base_policy.checkpoint=...` | a stale server, or `DP_BASE_CKPT` names another run |
| `no reply from the dp policy server` | it is not running, or not on `DP_SERVER_PORT` (5557) |
| `libero_90_dp names no task id to find its dp checkpoint by` | the distill launchers need `DP_BASE_CKPT` |
| `libero.comparison_env=True, but this eval runs {...}` | `settle_steps` or a gripper override differs from the comparison's |
| `n_eval=... must be a multiple of env.n_envs` | so that every start state is scored exactly once |
| `No base stats at cfg/base_stats/libero/dp_recipe/...` | step 5's sweep has not been run for this plant |
| `traj_deviation_lambda > 0 requires ... references` | step 5's `precompute_references.sh` |
| `the policy's demos were recorded in ..., but this rollout runs in ...` | a policy trained on another plant's demos |

## Run everything

The commands below are the stock-demo pipeline. Rollouts now run in the
comparison environment, so a new run takes its source from
`~/libero_data_sysid/<suite>` ([above](#the-matched-comparison)).

```bash
# 1. LIBERO demos -> sail.hdf5 + bspline.hdf5 per task  (pi05 needs none of this)
python -m rollouts.libero_sim.dataset ~/libero_data/libero_90 \
    --out-dir ~/franka_data/training/libero_90/<ts>-prep

# 2. one policy per task per baseline
python -m rollouts.libero_sim.train ~/franka_data/training/libero_90/<ts>-prep \
    --tasks-file rollouts/libero_sim/teacher_tasks.txt --steps 100000

# 3. roll all three out; prints a pooled table at the end
python -m rollouts.libero_sim.evaluate ~/franka_data/training/libero_90/<ts>-prep \
    --tasks-file rollouts/libero_sim/teacher_tasks.txt --num-episodes 20 \
    --save-video
```

On one 5090: conversion ~15 s/task. Training dominates -- SAIL 107-252 min/task
(median ~190), B-Spline 92-100 min. Rollout is cheap, median 1.4 min per
(task, method) for 20 episodes, so the full three-way sweep is ~35 min.

## Tasks are numbered

A task is named by its index in its suite, in LIBERO's own order
([`task_names`](sim_env.py#L120)): task 2 of libero_10 is
`task_2`. That names its prep directory (`baseline_prep/libero_10/task_2/`), the
id stamped on its files (`libero_10/task_2`), and so where its policies and
rollouts go. Every task flag takes the index, the tag or the full LIBERO name:
`--tasks 0 2 9`, `--task task_2`.

The converter reads the suite from the source path -- the nearest directory named
after one, so `libero_10/libero_10_relabeled/` is libero_10 -- or from `--suite`.
An index means a different task in every suite, so it refuses to write over a
`task_<i>/` stamped with another suite, and `evaluate` takes the suite from the
prep directory's files rather than a default.

libero_90 was converted before this, so its directories, policies and rollouts
keep the full task names. Indices find them too
([`task_dirs`](train.py#L139)); `teacher_tasks.txt` is indices.

## One task

`evaluate` is a loop over `rollouts/libero_sim/libero_rollout.sh`. Call that directly for a
single run; [`checkpoint_for`](train.py#L60) finds the checkpoint.

```bash
PREP=~/franka_data/training/libero_90/<ts>-prep
TASK=44                                     # KITCHEN_SCENE9_turn_on_the_stove
CKPT=$(python -c "
from pathlib import Path
from rollouts.libero_sim.train import checkpoint_for, task_dirs
d, = task_dirs(Path('$PREP'), ['$TASK'])
print(checkpoint_for(d / 'bspline.hdf5', 'bspline'))")

./rollouts/libero_sim/libero_rollout.sh --backend bspline --start-server \
    --ckpt "$CKPT" --task "$TASK" --num-episodes 20 --save-video

./rollouts/libero_sim/libero_rollout.sh --backend pi05 --task "$TASK" --num-episodes 20
```

`--suite` defaults to libero_90; pass it for any other suite. `pi05` takes no
`--ckpt` and no `--start-server`, and files under `<suite>/task_<i>`; for
libero_90's name-tagged tasks add `--train-dataset libero_90/<name>` to land
beside the baselines (`evaluate` does this itself). On disk the checkpoints are
`<task>/bspline/<run>/checkpoints/latest.ckpt` and
`<task>/sail/<run>/models/model_epoch_N.pth` under
`<data root>/training/<suite>__task_<i>/<ts>-<backend>/` on the workstation (`$FRANKA_POLICIES_ROOT/<suite>/` on the cluster).

Unconsumed flags pass through to `rollouts.libero_sim.rollout`. For its
`--help`, run it under `sysid/multi-fast/.venv/bin/python` -- nothing else can import
it.

## A ZAP student from multi-fast

The checkpoints under `~/checkpoints/<id>/` are multi-fast distillation
students: a point-cloud residual on top of pi0.5. `40cdf603` is the residual
the real ZAP rollouts load. They do not go through `libero_rollout.sh`;
multi-fast's own [`eval_distill.py`](../../sysid/multi-fast/eval_distill.py) rolls them
out, and runs the pi0.5 base in the same process.

### Quickstart: 40cdf603 on libero_90 task 9

Task 9 of libero_90 is `KITCHEN_SCENE1_put_the_black_bowl_on_the_plate`, the
sim version of the real bowl-plate task, and one of the tasks this student was
trained on.

Once, copy the base policy down from Tillicum (password + Duo). The student
was trained on top of the chunk-relative pi0.5 arm, and that checkpoint is not
on the workstation:

```bash
rsync -a --mkpath --info=progress2 \
    atsai06@tillicum.hyak.uw.edu:/gpfs/scrubbed/ecai0608/openpi_checkpoints/pi05_libero90_chunkrel/pi05_libero90_chunkrel_264702_seed1/29999/ \
    ~/openpi_checkpoints/pi05_libero90_chunkrel/pi05_libero90_chunkrel_264702_seed1/29999/
```

Then, for every run:

```bash
nvidia-smi --query-gpu=memory.used,memory.total --format=csv   # pi0.5 needs the card mostly free
cd ~/franka_ws/sysid/multi-fast
UV_NO_SYNC=1 bash sysid/multi-fast/scripts/distill/eval.sh libero_90_target libero.task_id=9 \
    plant=sysid_2026_09_16 \
    student.log_dir=$HOME/checkpoints student.id=40cdf603 student.checkpoint=best \
    n_eval=20 env.n_envs=4 save_video=True
```

The success rate prints at the end:

```
[libero_90_9] n_rollouts: 20
  Subgoal success rate / avg success time: <rate> / <time>
```

The time is averaged over the successful episodes only, in chunks: one chunk is
5 env steps, 0.25 s of sim time. With no successes it reads 80, the 400-step
episode limit.

Videos land beside the checkpoint, under `~/checkpoints/40cdf603/libero_90_9/`
([`video_dir`](../../sysid/multi-fast/eval_distill.py#L1164)):

| file | what |
|---|---|
| `videos/rollout_<env>_<success\|fail>.mp4` | the first episode of each env, so `env.n_envs` videos. Agent view, 256x256, 2x real time |
| `videos/rollout_<env>_<success\|fail>_metrics.mp4` | the first success and the first failure, with the commanded delta, damping, stiffness and EE force plotted under the video |
| `pcd_videos/rollout_<env>_<success\|fail>_pcd.html` | the same two episodes as the student saw them: its point cloud each step, with the base plan, the student's plan and the path the EE actually took. Open in a browser. About 60 MB for a 400-step episode; `pcd_viz.frame_stride=N` keeps every Nth step |

A second run overwrites these. Pass `artifact_tag=<name>` to write
`videos_<name>/` instead and keep both.

### What each argument does

| argument | why |
|---|---|
| `libero_90_target` | the libero_90 config plus the chunk-relative pi0.5 base ([`task_to_base_overrides`](../../sysid/multi-fast/scripts/task_config.sh#L135)). The plain `libero_90` uses the delta base, and the student refuses it ([check](../../sysid/multi-fast/eval_distill.py#L1079)) |
| `libero.task_id=9` | the task's index in the suite |
| `plant=sysid_2026_09_16` | the plant the student's data was collected on. Without it the eval runs on `default` and refuses ([check](../../sysid/multi-fast/eval_distill.py#L1087)) |
| `student.log_dir`, `student.id` | the eval loads `<log_dir>/<id>/checkpoint/<checkpoint>.pt` ([`student_run_dir`](../../sysid/multi-fast/eval_distill.py#L966)). `log_dir` defaults to `sysid/multi-fast/logs/distill`, which is empty here |
| `student.checkpoint` | `best` (lowest validation loss), `latest`, or a snapshot such as `epoch_0500` |
| `n_eval`, `env.n_envs` | episodes in total, and how many run in parallel. Keep `n_eval` a multiple of `env.n_envs`; extra episodes are discarded |
| `save_video=True` | the videos and HTML above. Off by default |
| `UV_NO_SYNC=1` | `eval.sh` calls `uv run`, which first re-syncs the venv and fails building `egl-probe` on this machine. The venv is already complete, so skip the sync |

Optional:

| argument | what |
|---|---|
| `eval_base=True` | the pi0.5 base alone, same env and init states, for the with/without-residual comparison. Writes `videos_base/` |
| `pcd_viz.counterfactual_base=True` | a second HTML, `..._pcd_cf.html`, adding what the base chunk alone would have reached from each state. Costs extra physics per chunk |
| `zero_residual=True` | keep the student's gains, drop its pose residual |

### Other checkpoints and tasks

Read a student's stamp before choosing the task name and plant:

```bash
~/franka_ws/sysid/multi-fast/.venv/bin/python -c "
import sys, torch
d = torch.load(sys.argv[1], map_location='cpu', weights_only=False)['data_kwargs']
print(d['teacher']); print(*d['paths'], sep='\n')" ~/checkpoints/40cdf603/checkpoint/best.pt
```

`chunk_relative: True` means a `_target` task name, and `plant` is what to pass
as `plant=`. `paths` lists the training tasks; for 40cdf603 they are libero_90
task 9, libero_goal 1, 2, 4, 5, 7, 8, 9, and reach. Any other task is held out.
That is a fair test, but say so when reporting it.

For libero_goal, the task name is `libero_goal_target` and the base is
`pi05_libero4_chunkrel`. It is also only on Tillicum, beside the libero90 one.

These numbers do not pool with the SAIL / B-Spline / pi05 table above. That
table runs stock robosuite. This runs the sysid plant, variable impedance,
multi-fast's gripper settings and 10 settle steps after each reset
([eval.yaml](../../sysid/multi-fast/cfg/distill/eval.yaml)).

| symptom | cause |
|---|---|
| `No checkpoint for pi05_libero90_chunkrel under $HOME/openpi_checkpoints/...` | the rsync step |
| `Student run dir ./logs/distill/40cdf603 does not exist` | `student.log_dir` missing |
| `The student was trained on base_policy.chunk_relative=True data, but this eval composed False` | the plain task name; add `_target` |
| `The student's data was collected on plant ['sysid_2026_09_16'], but this eval runs on 'default'` | `plant=` missing |
| `Failed to build egl-probe` | `UV_NO_SYNC=1` missing |
| `RESOURCE_EXHAUSTED: Out of memory` right after `Loading pi0.5` | something else holds the GPU. On 2026-10-22 two openpi policy servers held 23.7 of 32.6 GB and pi0.5 could not load |

## Training on Tillicum

Locally the sweep trains one policy at a time: ~6 h per libero_10 task at 200k
steps. On Tillicum every task and backend is its own Slurm job on its own GPU,
all running at once, so a sweep takes about as long as its slowest training.
The trainers are the same; only the launch differs. The files are in
`policy/tillicum/` ([Files](#files)).

Once per image. On the workstation (~15 min cold, 5 GB pushed):

```bash
cd ~/franka_ws
TAG=$(git describe --always --dirty)
docker build -f policy/tillicum/Dockerfile -t atsai06/franka-baselines:$TAG .
docker tag atsai06/franka-baselines:$TAG atsai06/franka-baselines:latest
docker push atsai06/franka-baselines:$TAG && docker push atsai06/franka-baselines:latest
rsync -a --mkpath policy/tillicum/ atsai06@tillicum.hyak.uw.edu:/gpfs/scrubbed/atsai06/tillicum/
```

Then on Tillicum, on a compute node (not the login node):

```bash
ssh atsai06@tillicum.hyak.uw.edu
salloc --qos=debug --gpus=1 --cpus-per-task=8 --mem=64G --time=00:30:00
# layer cache and build scratch off the small home quota; the image unpacks to 15 GB
export APPTAINER_CACHEDIR=/gpfs/scrubbed/$USER/apptainer_cache APPTAINER_TMPDIR=/gpfs/scrubbed/$USER/tmp
mkdir -p /gpfs/scrubbed/$USER/containers $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
apptainer pull --force /gpfs/scrubbed/$USER/containers/franka-baselines.sif docker://atsai06/franka-baselines:latest
exit
```

Once per sweep. Send the converted tasks up (HDF5s only, 8.2 GB for libero_10).
`--info=progress2` shows overall progress; without it a large rsync prints
nothing until it is done. `--partial` keeps a half-sent file, so running the
same command again picks up where it stopped:

```bash
rsync -a --mkpath --partial --info=progress2 --include='task_*/' --include='*.hdf5' --exclude='*' \
    ~/franka_data/training/libero_10/<ts>-prep/ \
    atsai06@tillicum.hyak.uw.edu:$CLUSTER_DATA/baseline_prep/libero_10/
```

On the Tillicum login node, dry run, then submit. `3:bspline` is one backend of
a task; task_3's SAIL finished locally.

```bash
bash /gpfs/scrubbed/$USER/tillicum/submit_libero_train.sh libero_10 --tasks "3:bspline 4 5 6 7 8 9" --steps 200000
bash /gpfs/scrubbed/$USER/tillicum/submit_libero_train.sh libero_10 --tasks "3:bspline 4 5 6 7 8 9" --steps 200000 --apply

squeue -u $USER                                          # R running, PD waiting for a GPU
bash /gpfs/scrubbed/$USER/tillicum/progress.sh libero_10  # epoch, rate and time left per unit
sacct -X --name=libero_10 -S now-2days --format=JobID%18,State,Elapsed,NodeList
CLUSTER_DATA=/gpfs/scrubbed/$USER/franka_home/franka_data
tail -f $CLUSTER_DATA/baseline_prep/libero_10/train_logs/task_4.sail.log
```

Back on the workstation, fetch the results, then [evaluate](#run-everything) as usual:

```bash
for I in 3 4 5 6 7 8 9; do bash policy/tillicum/sync.sh fetch libero_10/task_$I; done
rsync -a --include='task_*/' --include='sail.hdf5' --include='train_logs/***' --include='slurm_logs/***' \
    --exclude='*' \
    atsai06@tillicum.hyak.uw.edu:$CLUSTER_DATA/baseline_prep/libero_10/ \
    ~/franka_data/training/libero_10/<ts>-prep/
```

The fetch (one new `training/libero_10__task_<i>/<ts>-tillicum/` run per task, logs in `cluster_logs/`) leaves out B-Spline's top-k `epoch=*.ckpt` (~14 of its 17 GB per
task); rollout reads `latest.ckpt`. The second brings back the logs and
`sail.hdf5`, which SAIL's AWE pass labelled on the cluster.

Resubmitting the same command skips finished units and resumes unfinished ones.
`-- --retrain` retrains; anything after `--` goes to train.py.

Before a first real sweep, run a smoke run into a throwaway home: 1000 steps
per backend, both at once, ~3 min. It checks the image, the mounts and GPU
access on Tillicum without touching the real data:

```bash
rm -rf /gpfs/scrubbed/$USER/franka_smoke
CLUSTER_DATA=/gpfs/scrubbed/$USER/franka_home/franka_data
CLUSTER_DATA_SMOKE=/gpfs/scrubbed/$USER/franka_smoke/franka_data
mkdir -p $CLUSTER_DATA_SMOKE/baseline_prep/libero_10
cp -r $CLUSTER_DATA/baseline_prep/libero_10/task_3 \
    $CLUSTER_DATA_SMOKE/baseline_prep/libero_10/
CLUSTER_HOME=/gpfs/scrubbed/$USER/franka_smoke SBATCH_TIMELIMIT=00:10:00 \
    bash /gpfs/scrubbed/$USER/tillicum/submit_libero_train.sh libero_10 --tasks 3 --steps 1000 --apply
```

It passes when both `slurm_logs/libero_10_*.out` end in `trained 1`, and the
last `it/s` in `train_logs/task_3.sail.log` is ~18. Three things keep it short:

- task_3's `sail.hdf5` was labelled on the workstation, so SAIL skips its AWE
  pass, which takes ~27 min on Tillicum for an unlabelled task.
- B-Spline stops within one epoch of 1000 steps; it saves after its last epoch
  whatever `checkpoint_every` is.
- The normal queue runs both units at once; the debug queue ran them one after
  the other.

How it works:

- **One unit per array element.**
  [train_libero.slurm](../../policy/tillicum/train_libero.slurm#L59) runs the unchanged
  `rollouts.libero_sim.train --tasks <i> --backend <b> --resume` inside the image, so
  skipping, markers and per-unit logs are the local ones. There is one training
  per GPU because Tillicum allows at most 8 CPUs per GPU and B-Spline's
  dataloader alone uses 8 workers.
- **The container sees the cluster data at the workstation's path.**
  `--home $CLUSTER_HOME:/home/franka`
  ([`WORKSTATION_HOME`](../../policy/tillicum/submit_libero_train.sh#L24)) puts
  `/gpfs/scrubbed/$USER/franka_home/franka_data` at `~/franka_data`. SAIL's
  config, B-Spline's task yaml and `.trained.json` record absolute paths, and
  the policy servers read the training HDF5's stamp through them. So what the
  cluster records is valid here once synced back, and rollouts file under the
  right task.
- **SAIL reads from RAM.** robomimic reads image windows out of the HDF5 for
  every sample, and GPFS is slow at small random reads. The job copies
  `sail.hdf5` to `/dev/shm`, bind-mounts it over its own path, and copies it
  back on exit if AWE labelled it
  ([cleanup](../../policy/tillicum/train_libero.slurm#L41)). B-Spline trains from an
  in-memory copy it builds itself.
- **`--resume`** continues a unit that has checkpoints but no `.trained.json`
  ([`_RESUME_FROM`](train.py#L49)). SAIL starts a new run dir from
  the newest `model_epoch_N.pth`, with a fresh optimizer. B-Spline continues its
  own run dir, optimizer included, to the epoch count it started with. A
  preempted job requeues (`--requeue`) and loses at most one checkpoint
  interval: 100 epochs for both.
- **Same environments as here.** The Dockerfile runs `setup_baseline_envs.sh`,
  pinned by `UV_CONSTRAINT` to versions frozen from `.venv-sail` /
  `.venv-bspline`, so the checkpoints load in the workstation's venvs. B-Spline
  checkpoints are dill pickles, which break across version changes. The
  Dockerfile's header has the command that regenerates the constraint files.

Measured locally, running the real `train_libero.slurm` against the image
through docker as a non-root user on a read-only root filesystem:

- libero_10 task_4, 1000 steps per backend.
- SAIL: 18.4 it/s from `/dev/shm`, against 16.6 in the local sweep. Its AWE pass
  took 14.8 min with B-Spline sharing the CPU.
- Each backend was killed after its first checkpoint, resumed, and finished.
- Both checkpoints then loaded in the workstation venvs and filed their rollouts
  under `libero_10/task_4`.
- The smoke run above, on one 5090 shared by both units: 138 s.

Measured on Tillicum, one H200 per unit:

- SAIL trains at ~17.7 it/s, the same as the 5090. Data loading is 7% of an
  epoch, so staging in `/dev/shm` keeps it GPU-bound.
- AWE labelling of an unlabelled task took ~27 min on the job's 8 CPUs. The
  real sweep pays that once per SAIL unit, well inside the 12 h limit.

| symptom | cause |
|---|---|
| `no .../franka-baselines.sif; apptainer pull it first` | the pull step, or `SIF=` points elsewhere |
| `missing .../task_<i>/<backend>.hdf5` | the rsync up has not run, or `--tasks` names a task not converted |
| libero_90: `nothing to train`, or `missing .../task_9/sail.hdf5` | its prep dirs carry task names, not `task_<i>`; the cluster path needs indexed dirs, so reconvert |
| units sit in `PD` with `QOSMaxGRESPerUser` | the per-user GPU cap; the rest start as GPUs free up |
| a unit log says `already trained to N steps` | its `.trained.json` exists on the cluster; `-- --retrain` |
| `training did not produce a checkpoint (exit 0, failed=False)` | SAIL's budget ended between checkpoints, which an image from before the last-epoch save could not handle; pull the image again |
| `getpwuid(): uid not found` | the image run under docker `--user` with no passwd entry; apptainer adds one |

### A real recording: all three methods on the shared recipe

SAIL and B-Spline train a hardware recording through the same sweep scripts, under
the suite name `real`. Its converted directory must be named `task_<dataset>`,
because `submit_libero_train.sh` puts `task_` in front of every `--tasks` entry.
Our diffusion base policy (what `run_residual.py --base-policy` takes) has its own
pair, [submit_diffusion_train.sh](../../policy/tillicum/submit_diffusion_train.sh) and
[train_diffusion.slurm](../../policy/tillicum/train_diffusion.slurm). That job runs
`policy/training/lerobot_train_recipe.py` inside the stock LeRobot image
(`atsai06/lerobot-act-train:v0.5.1`, the same lerobot as here). All three train on
`policy/diffusion_recipe.py` ([README, Train](../../policy/README.md#2-train)): batch 64,
AdamW, a cosine schedule, B-Spline's EMA, and a 203 px crop of 224 that is random
in training and centered at inference.

**Quickstart for HuskyMango/10-6-bowl-plate**, the unfiltered recording at
`~/franka_data/10-6-bowl-plate` (30 demos, 6,300 frames).

1. On the workstation. Convert it, and label SAIL's precise steps from gripper
   events (25% of steps, as for filter-10-6-bowl-plate's 26%) rather than with
   SAIL's AWE pass, which marked 92% precise on that recording. Labels already
   present make SAIL skip AWE entirely. The recipe lives in `policy/`, which
   the image copies, so rebuild it after any change there:

```bash
cd ~/franka_ws
python policy/prepare_baseline_datasets.py --source-repo-id HuskyMango/10-6-bowl-plate --skip sysid \
    --out-dir ~/franka_data/training/real/<ts>-prep/task_10-6-bowl-plate
python -m policy.sail_bridge.gripper_labels ~/franka_data/training/real/<ts>-prep/task_10-6-bowl-plate/sail.hdf5
TAG=$(git describe --always --dirty)
docker build -f policy/tillicum/Dockerfile -t atsai06/franka-baselines:$TAG .
docker tag atsai06/franka-baselines:$TAG atsai06/franka-baselines:latest
docker push atsai06/franka-baselines:$TAG && docker push atsai06/franka-baselines:latest
bash policy/tillicum/sync.sh code                                        # these scripts + our wrapper's source
bash policy/tillicum/sync.sh real 10-6-bowl-plate                        # sail.hdf5, bspline.hdf5, B-Spline's caches (3.8 GB)
bash policy/tillicum/sync.sh lerobot HuskyMango/10-6-bowl-plate   # the recording, for our policy
```

   The three `sync.sh` lines are what `bash policy/tillicum/send_datasets.sh
   <user> ~/franka_data/training/real/<ts>-prep/task_10-6-bowl-plate` runs in one go,
   and `fetch_policies.sh <user> <repo_id>` is step 6's fetch. The whole loop, up
   to the real evaluation and its report, is [TRAIN_AND_EVAL.md](../../TRAIN_AND_EVAL.md).

2. On Tillicum, on a compute node, pull the images:

```bash
ssh atsai06@tillicum.hyak.uw.edu
salloc --qos=debug --gpus=1 --cpus-per-task=8 --mem=64G --time=00:30:00
export APPTAINER_CACHEDIR=/gpfs/scrubbed/$USER/apptainer_cache APPTAINER_TMPDIR=/gpfs/scrubbed/$USER/tmp
mkdir -p /gpfs/scrubbed/$USER/containers $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
apptainer pull --force /gpfs/scrubbed/$USER/containers/franka-baselines.sif docker://atsai06/franka-baselines:latest
[ -f /gpfs/scrubbed/$USER/containers/lerobot-train.sif ] || \
    apptainer pull /gpfs/scrubbed/$USER/containers/lerobot-train.sif docker://atsai06/lerobot-act-train:v0.5.1
exit
```

3. On the login node, a smoke run of 1000 steps each into a throwaway home. It
   checks both images, the mounts and the recipe before 200k steps are spent:

```bash
T=/gpfs/scrubbed/$USER/tillicum
S=/gpfs/scrubbed/$USER/franka_smoke
CLUSTER_DATA=/gpfs/scrubbed/$USER/franka_home/franka_data
SD=$S/franka_data   # the throwaway home's data folder
rm -rf $S && mkdir -p $SD/baseline_prep/real $S/.cache/huggingface/lerobot/HuskyMango
cp -rp $CLUSTER_DATA/baseline_prep/real/task_10-6-bowl-plate $SD/baseline_prep/real/
cp -rp /gpfs/scrubbed/$USER/franka_home/.cache/huggingface/lerobot/HuskyMango/10-6-bowl-plate $S/.cache/huggingface/lerobot/HuskyMango/
CLUSTER_HOME=$S SBATCH_TIMELIMIT=00:30:00 bash $T/submit_libero_train.sh real --tasks 10-6-bowl-plate --steps 1000 --apply
CLUSTER_HOME=$S SBATCH_TIMELIMIT=00:30:00 bash $T/submit_diffusion_train.sh HuskyMango/10-6-bowl-plate \
    --steps 1000 --name smoke --apply -- --wandb.enable=false
CLUSTER_HOME=$S bash $T/progress.sh real
CLUSTER_HOME=$S bash $T/progress.sh diffusion HuskyMango/10-6-bowl-plate
```

   It passes when both `progress.sh` calls say `finished` for all three, and these
   print the recipe's numbers:

```bash
grep -h "=== training\|steps per epoch" $SD/baseline_prep/real/train_logs/task_10-6-bowl-plate.*.log
#   === training (epochs 0..1 x 500 steps = 1000 steps, batch 64) ===
#   --steps 1000: 6270 samples / batch 64 = 98 steps per epoch -> 11 epochs (1078 steps)
grep -h "crop (203, 203)\|End of training" $SD/policies/HuskyMango/10-6-bowl-plate/diffusion/slurm_logs/*.out
```

4. The real run. Leave off `--apply` for a dry run first:

```bash
T=/gpfs/scrubbed/$USER/tillicum
export WANDB_API_KEY=<your wandb key>
bash $T/submit_libero_train.sh real --tasks 10-6-bowl-plate --steps 200000 --apply \
    -- --extra --wandb --wandb-project franka-recipe
bash $T/submit_diffusion_train.sh HuskyMango/10-6-bowl-plate --steps 200000 --name recipe-200k --apply \
    -- --wandb.project=franka-recipe
```

   `--policy-repo-id HuskyMango/<new repo>` (with `HF_TOKEN` exported) also pushes
   our policy to the Hub.

5. Monitor, on the login node:

```bash
T=/gpfs/scrubbed/$USER/tillicum
squeue -u $USER                                                   # R running, PD waiting for a GPU
bash $T/progress.sh real                                          # SAIL and B-Spline: epoch, rate, time left
bash $T/progress.sh diffusion HuskyMango/10-6-bowl-plate   # ours: step, rate, time left
sacct -X -S now-2days --format=JobID%18,JobName%34,State,Elapsed,NodeList
CLUSTER_DATA=/gpfs/scrubbed/$USER/franka_home/franka_data
tail -f $CLUSTER_DATA/baseline_prep/real/train_logs/task_10-6-bowl-plate.sail.log
tail -f $(ls -t $CLUSTER_DATA/policies/HuskyMango/10-6-bowl-plate/diffusion/slurm_logs/*.out | head -1)
```

   A job that hits the 12 h limit resumes when you submit the same command again.

6. Back on the workstation:

```bash
bash policy/tillicum/sync.sh fetch HuskyMango/10-6-bowl-plate
```

   The policies are then, under `<data root>/training/HuskyMango__10-6-bowl-plate/<ts>-tillicum/` once `sync.sh fetch` brings them back:
   `diffusion/recipe-200k/checkpoints/last/pretrained_model` (EMA weights, for
   `run_residual.py --base-policy`), `sail/<timestamp>/models/model_epoch_399.pth`,
   and `bspline/<timestamp>/checkpoints/latest.ckpt`.

How it works:

- **Our policy's code reaches the cluster without a checkout.** Only
  `policy/tillicum/` is synced there, and the LeRobot image has none of this
  repo. `sync.sh code` ([code](../../policy/tillicum/sync.sh#L34)) also builds the tree the
  wrapper imports and sends it to `/gpfs/scrubbed/$USER/franka_src`: our files,
  B-Spline's `ema_model.py`, `franka_config` with `config/`, and the EE-state
  step (`ee_state.py` and the three modules it imports) under an empty package
  `__init__.py`. The real one loads the robot driver, which needs `rpyc`, and the
  image has none. The job binds that read-only into the image
  and runs the wrapper with the interpreter `lerobot-train` itself uses
  ([train_diffusion.slurm](../../policy/tillicum/train_diffusion.slurm#L87)), and the submit
  script refuses to queue without it
  ([`FRANKA_SRC`](../../policy/tillicum/submit_diffusion_train.sh#L55)).
- **The crop.** The wrapper sets `crop_shape` from the recording's image size
  ([`make_policy_with_ema`](../../policy/training/lerobot_train_recipe.py#L123)).
  LeRobot crops randomly while the policy is in training mode and centrally
  otherwise, as SAIL's `CropRandomizer` and B-Spline's `eval_fixed_crop` do. On a
  smoke checkpoint the same image gave different features twice in training mode
  and identical features at inference.
- **The old recipe's policies are not reused.** A task whose `.trained.json`
  predates the recipe, such as filter-10-6-bowl-plate, is trained again
  ([`trained_on_other_recipe`](train.py#L90)). The new runs land
  beside the old ones, and `sail-config.json` is overwritten with the new run's
  config.
- **Monitoring our policy.** `progress.sh diffusion` ([diffusion](../../policy/tillicum/progress.sh#L17))
  reads the newest Slurm log of each run name and converts tqdm's bar, which
  restarts from 0 on a resume, back to absolute steps.

Cost. The last real run, 9-16-libero-90-9 at 200k steps on an H200 under the old
recipes, took 9.5 h for B-Spline and 12.3 h for SAIL, AWE pass included. The
recipe does not change B-Spline's cost. SAIL now trains at batch 64 instead of
128 and skips AWE once labels are present, so expect it to take roughly half as
long. Our
policy is a quarter of its old size; on the workstation's 5090 one update takes
0.076 s, about 4.5 h for 200k steps, not yet measured on Tillicum.

| symptom | cause |
|---|---|
| `no .../franka_src/...; on the workstation: bash policy/tillicum/sync.sh code` | the code sync has not run |
| our log: `dirname: missing operand` | `SIF` is not the LeRobot image, so there is no `lerobot-train` in it |
| our log: `ModuleNotFoundError: No module named 'baselines'` | `franka_src` is incomplete; `sync.sh code` again |
| our log: `ModuleNotFoundError: No module named 'lerobot_robot_bimanual_franka'` | `franka_src` predates the EE-state step (2026-10-14); `sync.sh code` again |
| SAIL log: `This config is key-locked - cannot add key` | the baselines image predates the recipe; rebuild, push and pull it |
| SAIL log: `was not trained on the shared diffusion recipe` | a resume from an old-recipe checkpoint; `-- --retrain` |
| sweep log: `trained on an earlier diffusion recipe; training it again` | expected for this task the first time |
| our log: `wandb: ERROR api_key not configured` | `WANDB_API_KEY` was not exported before submitting |

## Evaluating on Tillicum

The sweeps run on Tillicum too, so they stop holding the workstation's GPU.
Each unit is one task at one setting, e.g. task_3 at SAIL kp 1000. Several units
share one GPU at once, because a rollout is mostly mujoco on the CPU. The
rollouts land in the cluster's `outputs/` tree (`$CLUSTER_DATA/outputs`), at the same paths as
here.

It uses its own image, `franka-sim-eval`. That image holds the two policy envs,
copied from the local `franka-baselines:latest` so checkpoints trained in it
load, plus multi-fast's sim env (robosuite, libero, openpi). Rebuild it after
changing code in `policy/`, `rollouts/`, `sysid/multi-fast/` or `config/`, because the code is
baked in. Only the last layers rebuild. On the workstation:

```bash
cd ~/franka_ws
TAG=$(git describe --always --dirty)
docker build -f policy/tillicum/Dockerfile.eval --build-arg FRANKA_WS_IMAGE=$TAG \
    -t atsai06/franka-sim-eval:$TAG .
docker tag atsai06/franka-sim-eval:$TAG atsai06/franka-sim-eval:latest
docker push atsai06/franka-sim-eval:$TAG && docker push atsai06/franka-sim-eval:latest
rsync -a --mkpath policy/tillicum/ atsai06@tillicum.hyak.uw.edu:/gpfs/scrubbed/atsai06/tillicum/
```

Pull it on a Tillicum compute node, not the login node. The pull unpacks 52 GB
and squashes it into one `.sif`, so ask for 2 hours rather than the training
pull's 30 minutes:

```bash
ssh atsai06@tillicum.hyak.uw.edu
salloc --qos=normal --gpus=1 --cpus-per-task=8 --mem=64G --time=02:00:00
# the prompt changes to the node's name (g0xx) once the allocation starts
export APPTAINER_CACHEDIR=/gpfs/scrubbed/$USER/apptainer_cache APPTAINER_TMPDIR=/gpfs/scrubbed/$USER/tmp
mkdir -p /gpfs/scrubbed/$USER/containers $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
apptainer pull --force /gpfs/scrubbed/$USER/containers/franka-sim-eval.sif docker://atsai06/franka-sim-eval:latest
exit                                     # gives the node back; you are on the login node again
```

Everything after this runs on the login node.

The prep HDF5s and the policies must already be on the cluster. They are if the
suite trained there. pi05 downloads its checkpoint (12 GB) into the cluster's
`~/.cache/openpi` the first time it runs. To skip that, copy it up once:

```bash
rsync -a --mkpath --info=progress2 ~/.cache/openpi/ \
    atsai06@tillicum.hyak.uw.edu:/gpfs/scrubbed/atsai06/franka_home/.cache/openpi/
```

On the login node, run a smoke test first: 1 episode of one task per method,
written to a separate outputs tree:

```bash
bash /gpfs/scrubbed/$USER/tillicum/submit_libero_eval.sh libero_goal --tasks 0 --episodes 1 \
    --prefix smoke --sail-gains 300:0.5 --bspline-speeds 2 --apply \
    -- --output-root <the job's data folder>/outputs_smoke
```

Then the full sweep. With no flags it runs pi05, SAIL at its four gain settings
and B-Spline at 1x, 2x, 4x and 8x, with 50 episodes per task. The sweep ids are
`libero_report_ep50`'s: `ep50_pi05`, `ep50_sail_kp300_d050` ... `ep50_bsp_8x`.
Drop `--apply` to print the units first.

```bash
bash /gpfs/scrubbed/$USER/tillicum/submit_libero_eval.sh libero_goal --apply

squeue -u $USER
CLUSTER_DATA=/gpfs/scrubbed/$USER/franka_home/franka_data
for f in $CLUSTER_DATA/baseline_prep/libero_goal/rollout_logs_ep50_*/*.log; do
    printf '%-50s %s\n' "${f##*rollout_logs_}" "$(grep -o '\[[0-9]*/[0-9]* = [0-9]*%\]' "$f" | tail -1)"
done
```

Back on the workstation, fetch the runs, then [read them](#read-results) as usual:

```bash
rsync -a --info=progress2 \
    atsai06@tillicum.hyak.uw.edu:$CLUSTER_DATA/outputs/libero_goal/ \
    ~/franka_data/rollouts/libero_goal__task_<i>/
python viz/rollout_report.py --sweep ep50_pi05 ep50_sail_kp300_d050 ep50_bsp_2x
```

Other flags: `--methods`, `--sail-gains "kp:ratio ..."`, `--bspline-speeds`,
`--tasks`, `--episodes`, `--prefix` (default `ep<episodes>`), `--per-gpu`
(default 4) and `--save-video`. Anything after `--` goes to every rollout.
A SAIL or B-Spline unit is left out, with a warning, until its policy has a
`.trained.json`.

How it works:

- [eval_libero.slurm](../../policy/tillicum/eval_libero.slurm) starts each unit as the
  unchanged `evaluate --tasks <i> --backend <b> --sweep-id <id>`. The same home
  mount as training puts the cluster data at `/home/franka`, so the run
  directories and manifests copy back unchanged. Each unit gets its own policy
  port, and the job skips nodes g001, g003, g005 and g011, whose EGL stalls at startup
  ([EGL_STARTUP_STALL.md](../../sysid/multi-fast/docs/EGL_STARTUP_STALL.md)).
- **Resubmitting is safe.** `evaluate --resume` skips a unit whose sweep already
  has a completed run. An unfinished run is moved to `outputs_unfinished/` and
  the unit runs again, so the sweep counts each episode once
  ([`sweep_runs`](evaluate.py#L49)). A preempted job requeues the
  same way.
- **Units started in the same second do not clash.** The second run takes the
  next second's directory ([`RunDir`](../baselines/run_record.py#L99)).
- Manifests record the image tag as `environment.git.image`, because the image
  has no `.git`.

| symptom | cause |
|---|---|
| `no .../franka-sim-eval.sif` | the pull step |
| `not trained, left out: task_3:sail` | no `.trained.json` for that policy on the cluster |
| `port N is already held by pid P` | another job on the node holds that port; resubmit and the unit runs again |
| `ModuleNotFoundError` in a unit log | the image predates the code change; rebuild, push and pull |
| `OSError: [Errno 28] No space left on device` from `numba/core/caching.py` | an older `eval_libero.slurm` that ran the image with `--writable-tmpfs`, a 64 MB overlay. rsync `policy/tillicum/` up again |

## Speed

Each method has its own knob; they are not interchangeable.

| method | knob | default |
|---|---|---|
| SAIL | `--fast-fps` / `--slow-fps`, playback rate of action rows | 100 / 20 Hz (`baselines.exec`) |
| B-Spline | `--speed-up-times`, plan playback multiplier | 1.0 |
| pi05 | none, one action per env step | -- |

`fast_fps` does nothing for B-Spline in sim -- on the arm it is a goal dispatch
rate, here the plan is sampled on the env clock.

SAIL also needs a controller that keeps up with its playback, so it rolls out
under its own gains ([SAIL's controller](#sails-controller)). `--osc-kp` and
`--osc-damping-ratio` override them for one run, and take B-Spline too. LIBERO's
5 cm per-step limit is the same for every method and has no flag.

`--extra` forwards everything after it to each rollout
([evaluate.py:80](evaluate.py#L80)). One `--sweep-id` per setting
keeps the pooled rows separate:

```bash
PREP=~/franka_data/training/libero_90/<ts>-prep
TASKS=rollouts/libero_sim/teacher_tasks.txt

for s in 1 2 4 8; do
    python -m rollouts.libero_sim.evaluate "$PREP" \
        --tasks-file "$TASKS" --backend bspline --num-episodes 20 --save-video \
        --sweep-id "bsp_${s}x" --log-dir "$PREP/rollout_logs_bsp_${s}x" \
        --extra --speed-up-times "$s"
done
```

`--dry-run` prints the commands instead of running them. Videos cost ~145 KB per
episode.

## Read results

Runs live under `<data root>/rollouts/`, one folder per dataset (`runs.dataset_segment`):

```
libero_10__task_2/                         the suite and the task the policy trained on
  <timestamp>-bspline/                     one run
    manifest.json                          config, provenance, git state, ckpt sha256
    episodes.jsonl                         one line per episode
    force_profiles.npz                     per-step wrist force and torque (see Wrist force)
    videos/                                with --save-video
libero_90__KITCHEN_SCENE9_turn_on_the_stove/  libero_90: named, not numbered
HuskyMango__<dataset>/                     hardware runs, same shape
```

`rollout_summary.py`'s positional argument is any path prefix under that root.
A numbered task's header also prints its instruction.

```bash
python viz/rollout_summary.py --all                     # everything
python viz/rollout_summary.py libero_90                 # one suite
python viz/rollout_summary.py libero_10/task_2          # one task (a repo id or its segment)
python viz/rollout_summary.py \
    libero_90__KITCHEN_SCENE9_turn_on_the_stove/20260926_163435-bspline
```

`--sweep <id>` picks one `evaluate` invocation's rollouts wherever they landed and
adds a row per backend and suite pooling the sweep, plus an `all` row when a
backend ran more than one suite
([`render_sweep`](../../viz/rollout_summary.py#L89)). `--sweep latest` takes the
newest. Every run recorded since 2026-10-01 shows the OSC it ran in its notes,
e.g. `[kp 300, damping 0.5, step limit 5 cm]`
([`osc_text`](../baselines/run_record.py#L327)); the step limit is the largest position step
one env step may command. Only rollouts started through `evaluate` carry an id unless you pass
`--sweep-id` yourself. `--json` emits manifests instead of the table.

Success rate is the fraction where LIBERO's own goal predicate fired.
Time-to-success is over successes only -- a failure's duration is just the
timeout.

For a PNG sheet instead of a table -- stat tiles, outcome per task, every episode
as a dot, episode-length histogram, the run's parameters straight from the
manifest, OSC gains and step limit included, and the wrist force
([below](#wrist-force)) -- use
[rollout_report.py](../../viz/rollout_report.py). It takes any number of sweep
ids and draws one sheet per method and suite in each, so a sweep that ran all
three gives `<sweep>.sail.png`, `<sweep>.bspline.png` and `<sweep>.pi05.png`,
and one that ran both suites gives `<sweep>.libero_10.png` and
`<sweep>.libero_90.png`. With more than one sheet in a suite it adds
`comparison.png` (`comparison.<suite>.png` when there are several suites).
Every sheet is 16:9 (3200 x 1800 px). Panels that list tasks sit side by side and
share one column of task names. On the comparison sheet each method has one
colour in every bar chart (pi05 green, SAIL amber, B-Spline indigo, base dp pink,
base dp + ZAP dark green), and several sweeps of one method are shades of that
colour, lightest first in speed-up order
([`column_colors`](../../viz/rollout_report.py#L993)). The sheets call the
imported `dp` and `multifast` runs "base dp" and "base dp + ZAP", and the header
names the plant the runs recorded:

```bash
python viz/rollout_report.py --sweep sail_100_20 bsp_1x bsp_2x bsp_4x bsp_8x
./viz/collect_rollout_report.sh ~/franka_ws/libero_report sail_100_20 bsp_2x
./viz/collect_rollout_report.sh ~/franka_ws/libero_report_sail_gains sail_kp300_z05
```

The collect script copies the sheets, each sweep's `rollout_summary.py --sweep`
table as `<sweep>.summary.txt`, and every rollout video into one folder, split by
outcome as `videos/<sweep>/<task>/{success,timeout}/`, with an `index.json`
giving each run's rates, video counts and OSC. That folder is data, so it
is gitignored -- regenerate it rather than committing it.

### Wrist force

Every sim rollout since 2026-10-01 records the force and torque at the gripper's
wrist sensor after each env step. It is the same reading multi-fast's
`eval_fast.py` takes
([libero.py:406](../../sysid/multi-fast/utils/envs/libero.py#L406)), read by
[`SimTask.wrench`](sim_env.py#L256) and recorded by
[`Stepper._advance`](rollout.py#L180). It lands in three places:

| where | what |
|---|---|
| `force_profiles.npz` in the run directory | `ee_force_003` and `ee_torque_003` are episode 3's (steps, 3) vectors in N and Nm; `control_freq` converts steps to seconds. 3-10 KB per episode, rewritten after each one |
| `episodes.jsonl`, `ee_force_n` | that episode's mean, median, p95 and max of \|F\| ([`force_stats`](../baselines/force_log.py#L22)) |
| `manifest.json`, `summary.ee_force_n` | the run: each of those averaged over episodes, which is what `eval_fast.py` prints ([eval_fast.py:539](../../sysid/multi-fast/eval_fast.py#L539)), plus `peak`, the largest single reading ([`force_summary`](../baselines/run_record.py#L236)) |

The numbers compare directly with eval_fast's. It masks every step after
success; here the episode already ends at success, so nothing needs masking. At
rest the sensor reads about 5 N, which is the gripper's own weight. A mean near
5 N therefore means the arm barely touched anything; contact shows in p95 and
max.

Where it shows up:

- The rollout log: `|F| mean / p95 / max` on every episode line, and the run's
  averages after the success rate.
- `rollout_summary.py`: an `|F| N avg/p95/max` column, per run and pooled per
  sweep.
- The sweep sheet: a seventh tile (mean \|F\|, with p95 and max), each episode's
  p95 as a dot per task (the third per-task panel in the top row), a histogram of
  each episode's peak, and every episode's \|F\| profile overlaid on a log axis
  ([`force_overlay`](../../viz/rollout_report.py#L520)). Colour is the task, in
  sheet order. Shade is the episode, first lightest. Tasks 9-16 reuse the eight
  colours dashed, and any beyond that are grey
  ([`task_styles`](../../viz/rollout_report.py#L504)). A key beside the overlay
  lists each task's p95 and peak.
- The comparison sheet: a per-task p95 grid and mean/p95/max bars per sweep.
- `collect_rollout_report.sh`'s `index.json`: `ee_force_n` per run.

The real rollouts record the same statistics in the same files, from the arm's
own force estimate ([rollouts/baselines/ROLLOUT.md](../baselines/ROLLOUT.md#end-effector-force)). So do base dp
and base dp + ZAP: eval_distill reads the same sensor after each env step, writes
each episode's readings into `comparison.json`, and `import_eval_distill` turns
them into `force_profiles.npz`.

Runs recorded before 2026-10-01 have no profiles, nor do eval_distill runs from
before 2026-10-29. Their tile reads "not
recorded", the column shows `-`, and the extra rows are left out.

To pull one episode's profile out of the newest run:

```bash
python - <<'EOF'
import numpy as np
import runs
npz = max((runs.data_root() / "rollouts").glob("libero_*/*/force_profiles.npz"),
          key=lambda p: p.stat().st_mtime)
z = np.load(npz)
f = z["ee_force_000"]                                    # (steps, 3), N
t = np.arange(1, len(f) + 1) / float(z["control_freq"])  # simulated seconds
print(npz.parent.name, f.shape, f"peak {np.linalg.norm(f, axis=1).max():.1f} N")
EOF
```

## The environment

Every rollout -- SAIL, B-Spline, dp here, base dp + ZAP in eval_distill -- runs in
multi-fast's [comparison_env.py](../../sysid/multi-fast/utils/envs/comparison_env.py), on
one of two plants, each with its own gripper:

| plant | gripper | demos |
|---|---|---|
| `default`, robosuite's stock plant | robosuite's (speed 0.01, 20 N) | LIBERO's own, converted as they are |
| `sysid_2026_09_16`, the CMA-ES fit of MuJoCo to the FR3 | ZAP's, from `cfg/distill/eval.yaml` (speed 0.05, 40 N) | re-recorded on it first ([The matched comparison](#the-matched-comparison)) |

Both use the suite's own start states and 10 settle steps with the gripper
commanded open. The rollout runs the plant the policy's demos were recorded on
([`demos_env`](rollout.py#L196)): the stamp a re-recorded training
file carries, or the stock plant for an unstamped one. `--plant` names one
explicitly, and a plant other than the demos' is refused. In eval_distill the
`_dp` task suffix gives a base trained on `<suite>_default/task_<i>` robosuite's
gripper and any other base ZAP's, and `plant=` must match the base's.
[`SimTask`](sim_env.py#L164) builds the env and
[`comparison_env.reset`](../../sysid/multi-fast/utils/envs/comparison_env.py#L71) re-applies
the plant after every reset: LIBERO resets with `hard_reset=True`, which rebuilds
the model from XML. [`identity`](../../sysid/multi-fast/utils/envs/comparison_env.py#L51) is
stamped on every re-recorded file, dataset and run manifest.

B-Spline and dp run the plant's controller: kp 150, damping ratio 1.0,
`uncouple_pos_ori` true, `output_max` 0.05 m / 0.5 rad, `control_freq` 20 Hz;
SAIL runs its own ([next section](#sails-controller)). The two plants are not
comparable with each other; `rollout_summary.py` says `NOT COMPARABLE` when a
table mixes them.

## SAIL's controller

SAIL rolls out under its own OSC gains,
[`baselines.sail.sim_osc`](../../config/policy.yaml#L87): kp 300 (stock 150) and
damping ratio 0.5 (the plant's 1.0). Everything else is the plant's, including LIBERO's 5 cm
limit on how far one env step may move the position target, which every method
runs under. B-Spline and pi05 keep the stock gains
([`baselines.bspline.sim_osc`](../../config/policy.yaml#L139) is null). Each run's
manifest records what the controller actually ran as `environment.osc`, and
`rollout_summary.py` and the report sheets print it as
`kp 300, damping 0.5, step limit 5 cm`.

**Why SAIL gets its own.** SAIL trains on the poses the arm *reached*
(`absolute_actions`, see [Where the data comes from](#where-the-data-comes-from)),
not on the goals the teleoperator sent. A reached pose does not depend on the
controller that produced it. So the method swaps the soft teleoperation
controller for a stiff one at rollout and plays the targets faster than they were
recorded (SAIL paper, arXiv 2506.11948, Sec. 4.2). The paper's settings:

| source | kp | damping ratio | step limit | torque limits |
|---|---|---|---|---|
| paper, sim (Table J.4) | 1000-3000 per task | 0.5-1.0 | none (absolute poses) | removed |
| upstream code, `osc_pose_SAIL.json` | 600 | 1.0 | none | removed |
| paper, real Franka (Table J.5) | 2x position, 1.6x rotation | 1.0 | -- | -- |
| here | 300 | 0.5 | 5 cm (stock) | stock |

Without the stiff controller, the paper's ablation loses most of SAIL's speed
and some of its success (Table K.6, column "-HG": on Lift, success 1.00 to 0.67
and speed over the demos 3.98x to 0.71x).

**Why the stock gains held SAIL back.** Each env step's position target is at
most 5 cm from the measured pose. While the arm chases a target further than
that, the commanded acceleration `kp·0.05 - kd·v` reaches zero at
`v = sqrt(kp)·0.05 / (2·damping ratio)`: 0.31 m/s at the stock gains. The demos
already move at up to 0.24-0.34 m/s (per task, from `absolute_actions` at 20 Hz),
and SAIL's 5x playback asks for 0.7 m/s at the median and 1.25 m/s at the 95th
percentile. kp 300 alone raises the cap to 0.43 m/s; kp 300 at damping 0.5
raises it to 0.87 m/s, which is why halving the damping matters as much as
doubling kp.

**Measured without a policy.** Replay each demo's reached poses on SAIL's own
schedule -- precision-labelled rows at 1x, the rest at 5x -- and check whether
the task still succeeds. This is the paper's App. G.1 test. 12 tasks (the 8
teachers and libero_10 tasks 0-3), 10 demos each:

```bash
for t in 9 29 44 46 57 61 67 72; do
    sysid/multi-fast/.venv/bin/python tests/rollouts_tests/check_libero_sim_rollout.py --task $t --demos 10 \
        --targets reached --osc-kp 300 --osc-damping-ratio 0.5
done
for t in 0 1 2 3; do
    sysid/multi-fast/.venv/bin/python tests/rollouts_tests/check_libero_sim_rollout.py --suite libero_10 --task $t \
        --source-dir ~/libero_data/libero_10/libero_10_relabeled --demos 10 \
        --targets reached --osc-kp 300 --osc-damping-ratio 0.5
done
```

| kp | damping ratio | demos succeeded | mean steps to success | substeps with a joint at its torque limit |
|---|---|---|---|---|
| 150 | 1.0 (stock) | 22.5% | 96 | 2.6% |
| 300 | 1.0 | 50.8% | 91 | 13.5% |
| **300** | **0.5** | **56.7%** | **80** | 27.4% |
| 600 | 1.0 | 65.0% | 79 | 26.6% |
| 1000 | 0.75 | 53.3% | 81 | 56.3% |
| 3000 | 0.5 | 37.5% | 74 | 80.5% |

The paper removed the torque limits; here the plant stays stock, which is why
kp 1000 and up do worse. At demo speed (`--fast-fps 20`, every row at 1x) the
same replay succeeds on 88.3% of demos stock and 94.2% at kp 300 and damping
0.5, so the gains only matter once SAIL speeds up. kp 600 replays best; kp 300
is what the policies were measured at, and the 2x the paper used on its real
Franka.

**Measured with the policies.** 11 tasks (the 8 teachers and libero_10 tasks
0-2), 20 episodes each, all on 2026-10-01, all with the 5 cm limit:

| kp | damping ratio | sweep | libero_90 | libero_10 | all 11 tasks |
|---|---|---|---|---|---|
| 150 | 1.0 (stock) | `gains_stock` | 85.6%, 5.35 s | 71.7%, 13.30 s | 81.8%, 7.52 s |
| 300 | 1.0 | `gains_kp300` | 86.9%, 4.56 s | 61.7%, 10.82 s | 80.0%, 6.27 s |
| **300** | **0.5** | `sail_kp300_z05` | **86.2%, 3.94 s** | **66.7%, 9.48 s** | **80.9%, 5.45 s** |

Each cell is success rate and mean median time to success. Success does not
move: the spread is smaller than the run-to-run noise (three reruns of the stock
setting on the teachers scored 86.2%, 88.8% and 91.9%; libero_10 has only 60
episodes per row). Time falls 28%, and kp 300 at damping 0.5 was faster than
stock on all 11 tasks and faster than damping 1.0 on 10. In closed loop the
policy re-plans from wherever the arm is, so a slow arm costs time rather than
success. The replay above cannot re-plan, which is why it shows the tracking so
plainly.

Lifting the 5 cm limit to 1 m, as upstream's absolute pose targets would, was
tried the same day (sweeps `gains_*_clip`) and dropped: the limit is part of
LIBERO's action space, every method runs under it, and with it kept the same
gains were no slower (5.45 s against 5.82 s).

**The evaluation grid.** SAIL is evaluated in sim at four settings, the
default plus three inside the paper's range (Table J.4):

| kp | damping ratio |
|---|---|
| 300 | 0.5 (default, and what the arm runs) |
| 1000 | 1.0 |
| 2000 | 0.75 |
| 3000 | 0.5 |

```bash
for g in "300 0.5" "1000 1.0" "2000 0.75" "3000 0.5"; do
    set -- $g
    python -m rollouts.libero_sim.evaluate ~/franka_data/training/libero_10/<ts>-prep \
        --backend sail --num-episodes 20 --sweep-id sail_kp$1_z${2/./} \
        --extra --osc-kp $1 --osc-damping-ratio $2
done
```

Run them one after another, or give each its own `--port` (below).

Reproduce a row. This one is stock; with no `--osc-*` flags SAIL runs its
default. Use a new sweep id, or the pooled row mixes in the runs above:

```bash
SWEEP=sail_stock_rerun
OSC=(--osc-kp 150 --osc-damping-ratio 1)
python -m rollouts.libero_sim.evaluate ~/franka_data/training/libero_90/<ts>-prep \
    --tasks-file rollouts/libero_sim/teacher_tasks.txt --backend sail --num-episodes 20 \
    --sweep-id $SWEEP --extra "${OSC[@]}"
python -m rollouts.libero_sim.evaluate ~/franka_data/training/libero_10/<ts>-prep \
    --tasks 0 1 2 --backend sail --num-episodes 20 --sweep-id $SWEEP --extra "${OSC[@]}"
python viz/rollout_summary.py --sweep $SWEEP
```

To run several settings at once, give each its own `--port` after `--extra`.

**What still limits SAIL's speed: the precision labels.** Rows near a gripper
event or a dense cluster of waypoints play at `slow_fps`, 20 Hz, which is demo
speed. Over the 12 tasks that is 74% of env time even with perfect tracking, so
SAIL can at best run about 2x faster than the demos. In the `sail_kp300_z05`
sweep, 70% of env steps went to slow rows. The paper sets the slow speed per
task, from 1x to 5x (Table J.4, "slowdown c"); `--slow-fps` is the knob here.

**B-Spline keeps the stock gains.** B-Spline trains on the goals the
teleoperation controller was sent (`goal_pos`), which lead the reached pose by
29 mm at the median. Those goals belong to the controller that was chasing
them. A stiffer one reaches them sooner than the demos did and overshoots (the
paper's App. G.1 makes the same point). Measured:

- Replay of the commanded goals at demo speed (`check_libero_sim_rollout.py`
  without `--targets`, the 12 tasks above): 98.3% of 120 demos stock, 95.0% at
  kp 300 with damping 1.0 or 0.5.
- The policy at `--speed-up-times 2` on the 11 tasks above: stock 89.1% at
  6.38 s (`bsp_2x` and the 2026-09-30 libero_10 runs), kp 300 85.5% at 5.54 s
  (`bsp2x_kp300`).

kp 300 trades 3.6 points of success for 13% of time, the trade
`--speed-up-times` already makes. The `--osc-*` flags still take B-Spline for
anyone who wants that trade.

pi05 refuses the `--osc-*` flags: its normalised deltas were learned under the
stock controller.

## The bridge

Three processes, three interpreters:

| process | interpreter | holds |
|---|---|---|
| policy server | `.venv-sail` / `.venv-bspline` | checkpoint, torch, upstream repo |
| rollout + env | `sysid/multi-fast/.venv` | robosuite, libero, mujoco, pi0.5 |
| launcher | `.venv` | `franka_config`, for ports and constants |

SAIL and B-Spline conflict with each other and with lerobot -- diffusers 0.21.4
vs 0.11.1, robomimic 0.3.1 vs 0.2.0 -- and neither has libero. So the policy is a
separate process and only a socket crosses between them. That is why the sim work
needed no new policy code: both servers are the unchanged hardware ones
([sail](../../policy/sail_bridge/policy_server.py), [bspline](../../policy/bspline_bridge/policy_server.py)),
which do not care whether an observation came from an arm or from mujoco.
[`python_for`](../../policy/interpreters.py#L34) picks the interpreter: `$SAIL_PYTHON` /
`$BSPLINE_PYTHON`, else the venv, else `conda run`.

**[libero_rollout.sh](libero_rollout.sh)**, in order: splits arguments
(`--guide-config` and `--port` to the server, rest to the rollout,
[:33](libero_rollout.sh#L33)); refuses if the port is already held,
because a leftover server would answer the handshake as if it were ours
([:98](libero_rollout.sh#L98)); starts the server in its own
interpreter ([:108](libero_rollout.sh#L108)); waits on the handshake
rather than sleeping, since checkpoint load time varies
([:114](libero_rollout.sh#L114)); runs the rollout under
`sysid/multi-fast/.venv` ([:122](libero_rollout.sh#L122)); on exit kills the
server's process group and waits for the port to free
([`cleanup`](libero_rollout.sh#L73)). The group, not the pid, because
`conda run` spawns python as a child. It never `exec`s the rollout, which would
drop the trap and orphan the server.

**Wire protocol** ([rollouts/baselines/zmq_client.py](../baselines/zmq_client.py), one REQ socket, pickle):

```
{"meta": True}   -> capability dict
{"reset": True}  -> {}
{"obs": ...}     -> SAIL      {"chunk": (N, act_dim)}
                    B-Spline  {"bspline": ndarray, "bspline_meta": {...}}
```

[`PolicyClient.meta`](../baselines/zmq_client.py#L80) lists every field. The rollout takes
`obs_key_shapes` to size frames, `act_dim` and `precision_column` to parse rows,
`n_obs_steps` for the frame stack, and checks `backend` and `train_dataset`
against what it was told to run. `REQ_RELAXED` + `REQ_CORRELATE`
([:54](../baselines/zmq_client.py#L54)) stop one timed-out request from poisoning the socket
for every later send. Every use is behind a lock
([`PolicyClient`](../baselines/zmq_client.py#L43)) because a REQ socket is not thread-safe and
B-Spline's planner requests from a worker thread. Both servers reply
`{"error": ...}` instead of dying
([`SAILPolicyServer.run`](../../policy/sail_bridge/policy_server.py#L277)).

**B-Spline's server needed wrapping.** Upstream's `policy_server_bspline.py` is a
submodule file we do not edit, and it replies `{}` to anything but `reset` and
`obs` -- including the handshake. So
[policy/bspline_bridge/policy_server.py](../../policy/bspline_bridge/policy_server.py) loads it by
path ([`_load_upstream`](../../policy/bspline_bridge/policy_server.py#L45)) and subclasses its
server to add the `meta` branch
([`Server`](../../policy/bspline_bridge/policy_server.py#L180)), built from the checkpoint's
config. Start upstream's directly and the handshake returns `{}`.

**Shared helpers.** `rollout.py` runs under `sysid/multi-fast/.venv`, which has no
lerobot, so it cannot import `rollout_common.py`. What both loops need lives in
[rollouts/baselines/policy_math.py](../baselines/policy_math.py) and
[rollouts/baselines/bspline_spline_plan.py](../baselines/bspline_spline_plan.py)
([`decode_action`](../baselines/bspline_spline_plan.py#L45)); `rollout_common`
re-exports it, so the hardware entrypoints are untouched.

## Where the data comes from

Not raw LIBERO, but what
[regenerate_libero_dataset.py](../../sysid/multi-fast/scripts/libero/regenerate_libero_dataset.py)
writes -- every demo replayed, with three changes:

1. No-ops dropped ([:260](../../sysid/multi-fast/scripts/libero/regenerate_libero_dataset.py#L260))
   and failed replays discarded ([:282](../../sysid/multi-fast/scripts/libero/regenerate_libero_dataset.py#L282)),
   so the baselines see exactly the frames multi-fast sees.
2. The OSC controller's absolute goal recorded as `goal_pos` / `goal_ori`
   ([:151](../../sysid/multi-fast/scripts/libero/regenerate_libero_dataset.py#L151)). This
   is why conversion is a re-key, not a replay -- no simulator needed.
3. Ten settle steps before recording
   ([:248](../../sysid/multi-fast/scripts/libero/regenerate_libero_dataset.py#L248)); the
   rollout repeats them (`sim_env.SETTLE_STEPS`).

**Reached vs commanded.** `obs/ee_*` is where the arm was, `goal_*` where it was
told to go. SAIL trains on reached poses (upstream's design), B-Spline on
commanded. They are in different frames -- `goal_pos` and `obs/ee_pos` are the
grip site, `obs/ee_ori` is the wrist body -- so the regeneration script converts
with a per-demo tool transform
([:92](../../sysid/multi-fast/scripts/libero/regenerate_libero_dataset.py#L92)) and
sign-canonicalises against the pre-action quaternion
([:152](../../sysid/multi-fast/scripts/libero/regenerate_libero_dataset.py#L152)). The
rollout undoes exactly that.

[dataset.py](dataset.py) writes the two files
([`sail_episode`](dataset.py#L121),
[`bspline_episode`](dataset.py#L135)):

| key | SAIL | B-Spline | from |
|---|---|---|---|
| `obs/robot0_eef_pos` | yes | yes | `obs/ee_pos` |
| `obs/robot0_eef_quat` | yes | yes | `obs/ee_ori` |
| `obs/robot0_joint_pos` | yes | -- | `obs/joint_states` (AWE needs it) |
| `obs/robot0_gripper_qpos` | yes | yes | `obs/gripper_states` |
| `obs/agentview_image` | yes | yes | `obs/agentview_rgb`, flipped, resized |
| `obs/robot0_eye_in_hand_image` | yes | yes | same |
| `actions` | LIBERO's deltas | commanded pose | |
| `absolute_actions` | reached pose | -- | what SAIL trains on |
| `commanded_absolute_actions` | commanded pose | -- | for comparison |

Pose rows are `[pos(3), rotvec(3), gripper(1)]`; the gripper column is LIBERO's
own ±1 channel, unconverted. Frames are 84x84 (both upstreams' benchmark size),
`INTER_AREA` from 256, rotated 180° by
[`sim_env.policy_frame`](sim_env.py#L57) -- which the converter
imports rather than copying, so training and rollout frames cannot drift.
Rotation vectors are copied, not re-derived
([`poses`](dataset.py#L85)): scipy's `as_rotvec` folds the angle
into `[0, π]` and the gripper-down pose sits at π, so passing these through scipy
is what would introduce a discontinuity. Demos are renumbered from 0, since
LIBERO's indices have gaps and B-Spline's loader indexes `demo_{i}` by position.

### pi0.5 rollouts as demos

From 2026-12-16 the sim comparison runs on `default_uncouple_false`: the stock
plant and gripper with `uncouple_pos_ori: false`
([cfg/plant](../../sysid/multi-fast/cfg/plant/default_uncouple_false.yaml)). LIBERO's demos
were recorded with it true, so the dps there train on pi0.5's successful
rollouts instead, 50 per task:

```bash
cd ~/franka_ws
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl sysid/multi-fast/.venv/bin/python -m rollouts.libero_sim.collect_pi05 \
    --suite libero_10 --task 0 --out-dir ~/libero_data_pi05/default_uncouple_false/libero_10
.venv/bin/python -m rollouts.libero_sim.dataset ~/libero_data_pi05/default_uncouple_false/libero_10 \
    --out-dir ~/franka_data/training/libero_10_default_uncouple_false/<ts>-prep --skip sail bspline
```

[`collect_pi05`](collect_pi05.py) is the evaluation and the
collection in one pass. Its first 50 rollouts go once through the init states
and score pi0.5 on the plant; under 30% the task is reported `broken` and nothing
is written. It then cycles the init states until 50 successes (pi0.5 samples new
noise on every call, so a repeat is a new attempt). Every outcome goes to
`<task>_demo.collect.json`. The file has `regenerate_libero_dataset.DemoRecorder`'s
fields and is stamped with the plant, so `dataset.py` names it
`<suite>_default_uncouple_false/task_<i>` and the dp rollout runs that plant.

Two differences from LIBERO's demos. pi0.5 runs at its own 96-pixel render, so
each camera is also rendered at 256 at the instant robosuite renders the 96 one
([`StoredFrames`](collect_pi05.py#L71)), checked against the
observation every step and once against a 256 env. Neither a render after the
step nor a replay in a second env would match: robosuite takes its camera images
partway through a step's substeps, a settle reproduces only to 1e-15, and LIBERO
places jointless fixtures (libero_spatial's cabinet and stove) at random on every
reset, outside the saved state, up to 1.7 cm apart. No-ops are kept and the gripper column is pi0.5's own
value near ±1, not LIBERO's exact ±1; robosuite's gripper reads only its sign.
4 collectors at once ran the 5090 out of memory; 3 fit in 24 GB.

## Training

[train.py](train.py) is a loop, not a trainer -- each task's HDF5
goes to the unchanged `policy.{sail,bspline}_bridge.train` as a subprocess, so
sim and hardware policies are trained by identical code.

- `--steps` goes to both, so they train equally long.
- Checkpoints land in `<data root>/training/<suite>__task_<i>/<ts>-<backend>/`, from
  the id the converter stamped on the HDF5
  ([`backend_dirs`](train.py#L61)).
- SAIL first runs its AWE waypoint and precision-labelling passes, ~5 min/task.
  They edit the HDF5 in place and skip if the keys exist.
- Completion is a marker, not a checkpoint
  ([`marker_for`](train.py#L86)) -- both trainers checkpoint
  periodically, so "a checkpoint exists" would roll out a half-trained policy.
  `.trained.json` records the budget reached; `--allow-unfinished` overrides.
- `--resume` continues an unfinished training from its newest checkpoint
  instead of starting over (see Training on Tillicum).

[teacher_tasks.txt](teacher_tasks.txt) lists eight libero_90 tasks
(9, 29, 44, 46, 57, 61, 67, 72) -- the ones multi-fast itself trains and evaluates
on. All 89 convertible tasks work, but at 100k steps that is ~12 days of GPU for
the two baselines.

## Rollout

**Action space.** The policies predict absolute poses; LIBERO takes normalised
deltas. robosuite's OSC under `control_delta=True` composes

```
goal_pos = measured_pos + scale_action(a[:3])        # ±0.05 m
goal_ori = R(scale_action(a[3:6])) @ measured_ori    # ±0.5 rad
```

so hitting a target means solving for `a` against the pose measured at that step.
[`SimTask.action`](sim_env.py#L294) calls multi-fast's
[`target_slot_to_delta`](../../sysid/multi-fast/utils/base_policy_utils.py#L555) rather than
reimplementing the inverse -- it is the exact inverse of the relabeler that wrote
the training targets, so executor and converter cannot drift. It also undoes the
site-to-body transform with
[`estimate_site_to_body`](../../sysid/multi-fast/utils/base_policy_utils.py#L600),
re-estimated per episode in
[`SimTask.start`](sim_env.py#L222). Skip that transform and nothing
errors; it just commands a goal rotated ~90°. The delta is recomputed every env
step against that step's measured pose
([`Stepper.send`](rollout.py#L162)), matching `EE_POS` on the arm,
and out-of-range targets saturate like `scale_action` does. pi05 skips all of it
([`Stepper.send_raw`](rollout.py#L175)).

**Clock.** The clock is the env's step counter; otherwise a plan's phase depends
on GPU speed and success rates do not reproduce. SAIL executes a fixed `inf_delay`
rows of the old plan before entering the new one, which is upstream's own latency
model. B-Spline's planner gets the sim clock and runs synchronously
([clock / synchronous](../baselines/bspline_spline_plan.py#L93)) -- the only change to
that file. Episode time is simulated seconds, written to `wall_time_s` so
`rollout_summary.py` reads it unchanged, with real time beside it as
`clock_time_s`.

**SAIL** ([`sail_episode`](rollout.py#L253),
[`sail_settings`](rollout.py#L235)) implements upstream's three eval
mechanisms:

- *Receding horizon* -- enter a new chunk at the row matching what went out since
  its observation, never row 0, which is where the arm was already seen.
- *Precision speed modulation* -- the last action column is a label; a label near
  the current step drops it to `slow_fps`. `--no-precision` disables it.
- *Error-adaptive guidance* -- condition the next prediction on the current
  plan's tail, only while the arm tracks it. Needs a checkpoint trained with
  `future_action_condition` and a `--guide-config`; `--no-eag` disables it.

A SAIL row is a trajectory sample at the recording rate, so at `fast_fps` 100 Hz
the trajectory plays 5x faster than recorded -- the same ratio the arm runs, and
the point of the method. Each row is one env step lasting `1/hz`
([`SimTask.step(action, dt)`](sim_env.py#L240)), which is all
SAIL's robosuite patch does: it changes the control period, not the physics. The
step's observables are read fresh, since robosuite otherwise refreshes them at
the env's own 20 Hz. Before this, a row lasted a fifth of a 20 Hz step and only
the row that completed a step reached the env, so 4 of every 5 fast rows were
dropped and every fifth was held for 50 ms; runs before 2026-10-02 were made that
way. The rate must be a whole number of 2 ms physics steps (100 and 20 Hz are);
any other rate raises. The env is built with `ignore_done=True` because 100 Hz
steps pass robosuite's 1000-step horizon inside libero_10's budget; the episode
budget is the Stepper's, in simulated seconds. The arm only keeps up under
SAIL's own controller ([SAIL's controller](#sails-controller)).

**B-Spline** ([`bspline_episode`](rollout.py#L359),
[`bspline_planner_kwargs`](rollout.py#L322)) is shorter because the
server returns spline parameters, not actions, so the loop samples the plan
itself. `origin_time_scale` is the env's control rate: knots count demo frames, so
`t` advances one knot per env step. Time alignment is off in sim -- upstream
stitches a new plan onto the old within a window bounded by time since its
observation, and with synchronous inference on a sim clock no sim time passes, so
the window is empty and the plan starts at `min_t`. That is correct at zero
latency; only the diagnostic was meaningless. `--time-align` restores it.

The plan is sampled once per `fast_fps` step (100 Hz, as the paper samples in
sim), not once per 20 Hz env step, and observations are kept every
`fast_fps / 20` steps so the policy's frames stay one demo frame apart. Each
sample is led forward by `(kd/kp)·(1 - 1/speed_up_times)` seconds along the
plan's velocity, read from the live sim controller; the hardware rollout does
the same, and ROLLOUT.md ("The two speed mechanisms") explains why.

**pi05.** [`pi05.load`](pi05.py#L63) builds the config block
multi-fast's own `load_base_policy` expects and returns its `Pi05BaseWrapper`, so
the 8-D state vector, the 224x224 resize-with-pad and the action unnormalisation
are multi-fast's code. This module owns only
[`observation`](pi05.py#L103), which turns one LIBERO observation
into a batch-of-one with images rotated 180° and CHW float in `[0, 1]`. Four
differences from the baselines:

- **Renders at 96, not 256.** The baselines' training frames were rendered at 256
  and downscaled to 84, so their rollout renders at 256. pi0.5 is sensitive to
  it: on KITCHEN_SCENE9 the same policy scored 0/20 at 256 and 9/10 at 96.
  `--render-resolution` defaults per backend, reading multi-fast's own constant.
- **No policy server** -- openpi is already in `sysid/multi-fast/.venv`, so it loads
  in-process. `rollout.SERVED` ([:71](rollout.py#L71)) is the list
  that needs one.
- **No action-space inverse** -- it emits LIBERO's own seven normalised deltas.
- **No receding horizon** -- [`pi05_episode`](rollout.py#L427)
  replans every `chunk_size` (5) steps, matching `sysid/multi-fast/scripts/libero/eval_pi05.py`.

`load` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` before the first JAX import,
or JAX takes 90% of the card. The checkpoint is
`gs://openpi-assets/checkpoints/pi05_libero`, cached under `~/.cache/openpi`; the
task instruction comes from the LIBERO benchmark API via multi-fast's loader.

**One episode:** reset, `set_init_state` with init state *i* from the suite's own
50 ([`SimTask.start`](sim_env.py#L222) -- LIBERO's standard eval
states, the ones `eval_pi05.py` uses); ten settle steps; estimate the tool
transform; then loop observe / infer / convert / step
([`Stepper`](rollout.py#L99)) until the env's own `done` -- LIBERO
scores the task itself, which is the whole reason to run this in sim -- or the
400-step budget. Each episode appends to `episodes.jsonl` and rewrites the
manifest.

## Results

8 tasks x 20 episodes, stock plant, all on 2026-09-26 unless marked. These are
the sweeps in `libero_report/`; `rollout_summary.py --sweep <id>` reprints any
of them.

| method | sweep | success | mean median-time |
|---|---|---|---|
| SAIL (100/20 Hz), stock controller | `sail_100_20` | 86.2% | 5.29 s |
| SAIL (100/20 Hz), its own gains, 2026-10-01 | libero_90 rows of `sail_kp300_z05` | 86.2% | **3.94 s** |
| B-Spline 1x | `bsp_1x` | 88.8% | 6.58 s |
| B-Spline **2x** | `bsp_2x` | **93.1%** | 4.91 s |
| B-Spline 4x | `bsp_4x` | 89.4% | **4.70 s** |
| B-Spline 8x | `bsp_8x` | 78.8% | 6.26 s |
| pi05 | `pi05_base` | 94.4% | 6.27 s |

B-Spline's 2026-09-24 speed sweep matched these exactly. SAIL and pi05 move
between reruns: three full SAIL sweeps scored 86.2%, 88.8% and 91.9%, three
pi05 sweeps 93.8%, 94.4% and 95.6%.

With its own gains SAIL is the fastest method here, but still below B-Spline 2x
and pi05 on success. A same-day rerun with the stock gains scored 85.6% at
5.35 s (`gains_stock`), so the gains bought the time and cost no success.

**B-Spline peaks at 2x**, beating 1x on both axes. 4x is faster for ~4 points of
success. 8x is worse than 1x on both.

8x fails on replan rate, not the action envelope. Plans per env step over
successful episodes: 0.072 at 1x, 0.152 at 2x, 0.342 at 4x, **0.844 at 8x**.
(`viz/rollout_report.py` pools all episodes instead, so its figures are
higher -- a timeout replans for the full 400 steps.) A plan's horizon in wall-time
shrinks as `1/speed`, so at 8x the spline is consumed in about one env step and
B-Spline becomes a single-step controller, losing the open-loop plan it depends
on. Successful episodes take 132 steps at 1x, 103 at 2x, 102 at 4x, 133 at 8x.

The obvious alternative -- LIBERO's ±0.05 m per-step clip being the ceiling --
was tested and rejected: 40-80% of steps exceed the clip at 8x, but the
correlation between a task's saturation fraction and its 2x-to-8x drop is -0.59,
i.e. backwards.

Per-task spreads at 20 episodes are about ±10 points. Read the pooled rows.

## Verified

| claim | how | result |
|---|---|---|
| the executor reproduces the demos | `check_libero_sim_rollout.py --task <T>` replays each demo's recorded targets through `SimTask.action` and the `Stepper` | 40/40 over the eight tasks (5 demos each, 2026-10-01) |
| the pose-to-delta inverse | same check, derived deltas vs recorded actions | mean 3e-4 normalised, max 3e-2 (~1.5 mm) |
| the env reproduces the recording | replay recorded actions, diff observations | 3e-14 on `robot0_eef_pos` |
| the plant is stock | read `dof_armature` etc. off the live env | values above |
| SAIL's gains follow its targets at its speed better than stock | `check_libero_sim_rollout.py --targets reached`, 12 tasks x 10 demos ([SAIL's controller](#sails-controller)) | 56.7% at SAIL's gains, 22.5% stock |
| both hardware loops still work | `check_baseline_rollout_offline.py` | 118/118 |
| the line numbers here | `python tests/repo_tests/check_doc_refs.py` | 0 problems |

Run `check_libero_sim_rollout.py` after touching `sim_env.py` or `Stepper`. Needs
mujoco, no policy, no GPU, ~1 min for five demos.

## When a run fails

| symptom | cause |
|---|---|
| `server on port N is a 'bspline' server, not sail` | a previous run's server of the other backend holds the port |
| `the server on port N serves a policy trained on <other task>` | `--suite` or `--task` does not match `--ckpt`, or a previous run's server of the **same** backend holds the port. Before this guard existed a stale server scored 0% on every task but its own. `ss -ltnp \| grep 5556`, kill that pid |
| `<file> holds libero_10/task_2, not libero_90/task_2` | the converter's `--out-dir` is another suite's prep directory |
| `<prep dir> should hold one LIBERO suite's tasks` | two suites, or a conversion from before the numbering, share one prep directory |
| `port N is already held by pid P` | a previous run's server is still up; the launcher refuses before loading a checkpoint. `kill P` and retry |
| `port N answered without a backend: {}` | upstream's `policy_server_bspline.py` started directly; use `policy/bspline_bridge/policy_server.py` |
| `PolicyTimeout: no reply from the policy server` | the server died. Its traceback is in the sweep's per-task log, not the rollout's |
| `no checkpoint yet` / `training has not finished` | the `.trained.json` gate; `--allow-unfinished` overrides |
| `ValidationError` naming `run_tags` | B-Spline's wandb tag exceeded 64 chars. `policy/bspline_bridge/train.py:task_name` truncates with a hash, so the guard was bypassed |
| `ModuleNotFoundError: robosuite` | wrong interpreter; must be `sysid/multi-fast/.venv` |
| `no interpreter for the sail baseline` | `setup_baseline_envs.sh` has not run, or `$SAIL_PYTHON` is stale |
| the card fills when a pi05 rollout starts | JAX preallocation; check nothing imported JAX before `pi05.load` |
| 0% where the method should work | check `render_resolution` in the manifest first |

## Traps

- **`pi05` is a base policy, not multi-fast.** The table compares two complete
  methods against one method's base.
- **pi0.5 sees a different observation** -- 224x224 resize-with-pad and an 8-D
  state, against 84x84 crops. That is each method's own training distribution, so
  it is the right comparison, but a success-rate gap is not attributable to
  architecture alone.
- **`fast_fps` means different things per backend.** SAIL: playback rate.
  B-Spline: a dispatch rate on the arm, nothing in sim.
- **Init states are the suite's 50**, not the demos' start states. They overlap
  but differ, so a policy can start from a state no demo did. Standard LIBERO
  protocol; `--first-episode` shifts the window.
- **Keep `--render-resolution` at 256 for SAIL and B-Spline** unless you
  reconvert the training data. pi05 defaults to 96.
- **One policy per task.** Neither baseline is language-conditioned.
- **SAIL runs before 2026-10-01 used the stock controller.** Their manifests
  have no `environment.osc`. Do not pool them with later SAIL runs, nor with the
  2026-10-01 sweeps named `gains_*_clip`, which lifted the 5 cm step limit and
  were dropped; their summaries say `step limit 100 cm`.
- **An index means a different task in every suite.** `--task 2` is valid in all
  of them, so a by-hand rollout on the wrong `--suite` runs the wrong task
  rather than failing. SAIL and B-Spline catch it against the checkpoint; pi05
  has no checkpoint to check against.

## Files

| file | what |
|---|---|
| [rollouts/libero_sim/dataset.py](dataset.py) | LIBERO demos -> `sail.hdf5` + `bspline.hdf5` |
| [rollouts/libero_sim/sim_env.py](sim_env.py) | the stock env, the observation, the pose-to-delta inverse |
| [rollouts/libero_sim/rollout.py](rollout.py) | the sim loop for all three backends |
| [rollouts/libero_sim/pi05.py](pi05.py) | multi-fast's base policy as a backend |
| [rollouts/libero_sim/collect_pi05.py](collect_pi05.py) | pi0.5's successful rollouts on one plant as a LIBERO demo file, and its success rate there |
| [rollouts/libero_sim/train.py](train.py) | per-task training sweep |
| [rollouts/libero_sim/evaluate.py](evaluate.py) | per-task rollout sweep, sweep ids |
| [rollouts/libero_sim/import_eval_distill.py](import_eval_distill.py) | files multi-fast's base dp and base dp + ZAP evals as run directories |
| [policy/tillicum/submit_libero_train.sh](../../policy/tillicum/submit_libero_train.sh) | the training sweep on Tillicum, one Slurm array element per task and backend |
| [policy/tillicum/train_libero.slurm](../../policy/tillicum/train_libero.slurm) | one array element: stage, mount, train |
| [policy/tillicum/progress.sh](../../policy/tillicum/progress.sh) | each unit's epoch, rate and time left, read from its training log; `diffusion <repo>` for our policy |
| [policy/tillicum/submit_diffusion_train.sh](../../policy/tillicum/submit_diffusion_train.sh) | the diffusion base policy of a real recording on Tillicum, one GPU |
| [policy/tillicum/train_diffusion.slurm](../../policy/tillicum/train_diffusion.slurm) | that job: `lerobot_train_recipe.py` from `franka_src`, or its resume from `checkpoints/last` |
| [policy/tillicum/sync.sh](../../policy/tillicum/sync.sh) | the workstation's side: code, converted tasks and recordings up, policies and logs back |
| [policy/tillicum/Dockerfile](../../policy/tillicum/Dockerfile) | the image, both envs pinned to this machine's |
| [policy/tillicum/submit_libero_eval.sh](../../policy/tillicum/submit_libero_eval.sh) | the evaluation sweep on Tillicum, several units per GPU |
| [policy/tillicum/eval_libero.slurm](../../policy/tillicum/eval_libero.slurm) | one array element: its units, each its own `evaluate` |
| [policy/tillicum/Dockerfile.eval](../../policy/tillicum/Dockerfile.eval) | the evaluation image: both policy envs plus multi-fast's sim env |
| [rollouts/baselines/zmq_client.py](../baselines/zmq_client.py) | the client for both policy servers |
| [policy/interpreters.py](../../policy/interpreters.py) | which python runs each baseline |
| [rollouts/baselines/policy_math.py](../baselines/policy_math.py) | helpers shared by sim and hardware loops |
| [libero_rollout.sh](libero_rollout.sh) | starts the server and the env in their own venvs |
| [policy/setup_baseline_envs.sh](../../policy/setup_baseline_envs.sh) | builds the two baseline venvs |
| [tests/rollouts_tests/check_libero_sim_rollout.py](../../tests/rollouts_tests/check_libero_sim_rollout.py) | replays demos through the executor |
| [viz/rollout_summary.py](../../viz/rollout_summary.py) | the comparison table |
| [viz/rollout_report.py](../../viz/rollout_report.py) | PNG summary sheets, one per sweep |
| [viz/collect_rollout_report.sh](../../viz/collect_rollout_report.sh) | sheets + videos into one folder |

Unchanged and reused: both `*_bridge/train.py`, both `*_bridge/policy_server.py`,
`train_common.py`, `zmq_client.py`. `run_record.py` and `rollout_summary.py` only
gained sweep ids, the OSC each run recorded and, for the summary, the
instruction beside a numbered task.
