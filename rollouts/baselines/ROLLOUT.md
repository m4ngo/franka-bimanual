# Running a trained policy on the arm

The converters in this directory turn one recording into the three formats the
three methods train on. This is the other end: running each trained policy on
the real FR3 and writing down success and time, so the comparison the directory
exists for can actually be scored.

All three methods -- SAIL, B-Spline and our own multi-fast residual runner --
share the operator protocol, the episode log and the output tree, so their runs
are directly comparable. Only the two baselines need a separate policy process.

## Why there are two processes

Each upstream project needs its own environment (`.venv-sail`, `.venv-bspline`,
from `policy/setup_baseline_envs.sh`), and they conflict with each other and
with the workspace venv that owns `lerobot`, `franka_config` and the RPyC link
to the arm. So the policy never runs in the same process as the robot:

```
 baseline venv (.venv-sail / -bspline)  workspace venv (~/franka_ws/.venv)
 -------------------------------------  ---------------------------------
 policy_server.py                       rollout.py
   loads the checkpoint         ZMQ       owns the arm, the cameras,
   answers "what action?"   <-------->    the clock and the recording
                                            |
                                            v
                                        send_action -> NUC -> 500 Hz OSC
```

The arm side stays in our venv on purpose: that is where the safety screen, the
rig profiles and the action schema live, and none of it should be reimplemented
against a foreign checkout.

## Running it

Each script starts both halves. `--rig` picks the profile; **check the banner** —
if it says `single_arm_franka` when you meant `single_arm_right`, the flag did
not take and the other arm is about to move.

```bash
./rollouts/baselines/sail_rollout.sh --start-server \
    --ckpt ~/franka_data/training/HuskyMango__9-16-libero-90-9/<ts>-sail/.../models/model_epoch_400.pth \
    --rig=single_arm_right --speed 1 --num-episodes 20

./rollouts/baselines/bspline_rollout.sh --start-server \
    --ckpt ~/franka_data/training/HuskyMango__9-16-libero-90-9/<ts>-bspline/.../checkpoints/latest.ckpt \
    --rig=single_arm_right --speed 1 --num-episodes 20

python rollouts/residual/run_residual.py \
    --base-policy ~/franka_data/training/pickup-bowl/<ts>-multifast/pretrained_model \
    --residual-policy ~/franka_data/training/pickup-bowl/<ts>-multifast/best.pt \
    --rig=single_arm_right --num-episodes 10
```

Repeat each with `--speed 2` and `--speed 3` for the 1x/2x/3x comparison; what
`--speed` means for each method is under **How each method runs** below.
`sail_rollout.sh` passes SAIL's own `base_cfg_weight_1.json` guide config, as
upstream's README evaluates; `--guide-config ""` runs unguided.

**The arm homes to where the demonstrations started.** Without `--home-pose-name`,
the rollout reads the training recording's first frames and homes to the saved
pose (`config/home_poses/*.json`) nearest that start; a home further than
`baselines.exec.home_tolerance_{m,rad}` (2 cm / 0.1 rad) from it is refused, by
name, unless `--allow-home-mismatch`. The manifest records the match under
`environment.home_match`. This exists because it went wrong:
`filter-10-6-bowl-plate` was recorded from `home_pose_raised_19cm`, the
2026-10-08 rollouts homed to the default `home_pose` 19 cm lower, and both
policies started outside their training distribution -- SAIL's first goal was
15 cm from the arm, B-Spline's 0.9 rad, and the plans after them disagreed with
each other.

Run them with the GPU otherwise idle. SAIL's inference measured 30 ms per
request unguided and 53 ms guided (two denoiser passes) on an idle GPU, and
140-150 ms while a LIBERO sweep shared it. A slow inference costs SAIL a held
goal only once the current plan has run out (`plan_exhausted_s` in the notes).

**`run_residual.py --rtc`** infers each chunk after the first on a worker thread
while the current chunk runs, and plans its rows for the steps they will run on.
This is real-time chunking's timing (arXiv 2506.07339). Without it, every chunk's
first goal goes out about 35 ms after the observation it was planned from. Check
the base first:

```bash
python policy/check_rtc_sampler.py \
    --ckpt ~/franka_data/training/HuskyMango__filter-10-26-bowl-plate/<ts>-tillicum/diffusion/recipe-200k/checkpoints/200000/pretrained_model \
    --dataset ~/franka_data/rollouts/HuskyMango__filter-10-26-bowl-plate/20261027_145835-multifast/dataset
```

It prints the `--rtc-delay` that fits and whether RTC's guidance (`--rtc-beta`) is
worth its cost. For `recipe-200k` it is not. That base's prediction barely depends
on the noisy sample, so guidance moved its chunks by under 1 mm and raised
inference from 18 to 41 ms. `--rtc` cannot be combined with `--infer-lead` or
`--reanchor`.

None of them takes an output path. Each works out which dataset its policy was
trained on and files itself under that task automatically -- see **Where a run
goes** below. Pass `--train-dataset <repo-id>` when a checkpoint predates the
stamp and the run cannot work it out.

Each wrapper reaps the policy server's whole process group on exit, including a
Ctrl-C. That matters: an orphaned server keeps the port — the next run would
then handshake with the stale one and silently evaluate the previous checkpoint
under the new one's recorded sha256. The interpreter comes from
`policy/interpreters.py` (`$SAIL_PYTHON` / `$BSPLINE_PYTHON` override it).

To run the halves separately, start the server yourself and drop
`--start-server`:

```bash
.venv-sail/bin/python    policy/sail_bridge/policy_server.py    --ckpt-path <CKPT> --port 5556
.venv-bspline/bin/python policy/bspline_bridge/policy_server.py --ckpt-path <CKPT> --port 5555
```

Then, before the arm is involved at all:

```bash
python policy/check_policy_server.py sail --port 5556      # or bspline --port 5555
```

prints the checkpoint's handshake and checks that one inference comes back in
the shape the rollout expects. It is the only check that runs the real server
against the real checkpoint; the offline harness fakes both.

The B-Spline server subclasses upstream's own `policy_server_bspline.py` to add
one request (`meta`) and changes nothing else — upstream replies `{}` to a key it
does not know, so it cannot tell the client the image sizes or the spline degree,
and both are load-bearing. The SAIL server does three things upstream's simulator
env did for the policy: frame-stacks observations, processes images to CHW float,
and asks for the whole action sequence (item 11 below). Neither submodule is
edited.

During an episode: **right arrow** ends it as a success, **left arrow** as a
failure, **up arrow** throws the attempt away and runs the same episode again
(no episode row, frames, video, force trace or chunks are kept), a timeout counts
as a failure, and Ctrl-C aborts the run. That verdict is the measurement — there
is no automatic success detector on this rig.

Between episodes the arm homes while the finished episode is written to the
dataset, rather than after it, and the gripper is always opened: `home()`
re-sends the open command every tick and does not report converged until the
gripper reads open, because the Franka Hand driver drops a command sent within
0.5 s of the last one (a reset right after a grasp). Also, and `homing.max_qdot_rad_s` /
`homing.tau_fraction` (`config/control.yaml`) were raised to 0.8 / 0.8 for
about 1.6x faster homing; back them off if homing starts tripping reflexes.

## Where a run goes

Every run is one self-contained directory, grouped by the dataset the policy was
**trained** on rather than by method. That grouping is the experiment: one task's
demonstrations, every method that learned from them, side by side.

```
~/franka_data/rollouts/
  HuskyMango__pickup-bowl/
    20260912_143000-sail/
      manifest.json      everything known about the run (schema 2, runs/README.md)
      episodes.jsonl     one line per episode, appended as it finishes
      dataset/           the LeRobotDataset recorded during the run
      videos/            one time-aligned mp4 per camera (--save-videos)
      force_profiles.npz the end-effector force at every goal sent (see End-effector force)
      chunks.npz         every plan the policy returned, as base-frame poses, at the step it arrived
      episode_000.html   per-episode 3D page: arm, realized EE path, current plan, dispatched goals
                         (written at run end; re-render with `python -m viz episode <run dir>`)
    20260912_151500-bspline/
    20260912_160200-multifast/
```

Nothing is written into the repo. `--outputs-root` files runs under another rollouts folder, `--no-record`
skips the LeRobotDataset (the manifest and episode log are always written), and
two runs of one method in the same second are refused rather than merged.

After a sim replay run `python -m viz episode <run>`, since multi-fast still prints plot skipped.

### How a run knows its task

The converters stamp the dataset id onto the HDF5 they write
(`--source-repo-id`, defaulting to the dataset argument), the policy servers read
it back off the checkpoint's training file and report it in the `meta`
handshake, and the rollout files itself under it. multi-fast reads
`train_config.json` next to its base-policy checkpoint instead.

`--train-dataset` overrides all of that, and is required when none of it
resolves. When the flag and the checkpoint disagree the flag wins and the
manifest records both with `agrees: false` -- that disagreement is usually a
checkpoint pointed at the wrong directory, and silently filing a run under the
wrong task is the failure this exists to prevent.

## What the manifest holds

Enough to tell, months later, exactly what ran:

| Section | What it answers |
|---|---|
| `run` | id, method, `sweep` (the sweep id, when the run came from one -- null for a standalone rollout), status (`completed` / `interrupted` / `failed`), start, duration |
| `train_dataset` | which task, how it was resolved, whether the flag and checkpoint agreed, and the recording's own episode/frame counts |
| `policy` | checkpoint path, sha256, size and mtime; the server's full `meta`; the control mode and **why** it was chosen |
| `parameters` | every resolved knob -- rates, horizons, speed-up, guidance, tolerances |
| `environment` | rig profile and the **physical** arm behind the `r_` prefix, its IPs and ports, cameras and their resolutions, the `torque:` and `tuning:` blocks in force, the safety floor, the git commit and whether the tree was dirty, host, user, python, argv |
| `outputs` | the recorded dataset's repo id, path, episodes and frames; the videos |
| `summary` | episodes, successes, success rate, and time-to-success (mean/median/min/max) over successes only; the end-effector force `ee_force_n` ([below](#end-effector-force)) |

`episodes.jsonl` carries one line per attempt: the verdict and how it was
reached, wall time, goals dispatched, frames recorded, inferences, slow steps,
guided inferences, achieved vs nominal rate, send-gap mean and max, worst lead,
the end-effector force (`ee_force_n`), whether homing converged, and any abort
reason. It is appended as each episode
finishes, so a run interrupted at the robot still describes everything that did.

The recorded LeRobotDataset carries the same `observation.state` / `action`
features a `run_residual.py` recording does, so all three methods' rollouts are
readable by one set of tools.

## End-effector force

Every real rollout records the force at the end effector, the same way
multi-fast's `eval_fast.py` records it in sim: one sample per control step,
summarised per episode as the mean, median, p95 and max of |F|. The sim side is
in [LIBERO_SIM.md](../libero_sim/LIBERO_SIM.md#wrist-force); both use
[force_log.py](force_log.py).

**Where it comes from.** The FR3 has no wrist force sensor. It has a torque
sensor in each of its seven joints, and libfranka turns those into an estimate
of the external wrench at the end effector, `O_F_ext_hat_K`: force (N) then
torque (Nm), in the base frame. Both NUCs' pylibfranka expose it (checked
2026-10-01, alongside `K_F_ext_hat_K` and `tau_ext_hat_filtered`). The control
child publishes it with every state
([pylibfranka_control.py:445](../../robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/pylibfranka_control.py#L445)) into a
free slot of the state block
([pylibfranka_shm.py:106](../../robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/pylibfranka_shm.py#L106)). The server appends
it to the state bundle, and the workstation unpacks it
([`_unpack`](../../robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/franka_process.py#L53)) and exposes it per arm as
[`BimanualFranka.last_ee_wrench`](../../robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/bimanual_franka.py#L602).

**When it is sampled.** Once per goal sent, right after `send_action`, from the
latest state read: for SAIL and B-Spline that is the observation thread's, which
their goals are sent on as their anchor, so the value repeats between camera
frames ([`Dispatcher.send`](rollout_common.py#L458)), and `_run_episode` for
`run_residual.py` ([run_residual.py:745](../residual/run_residual.py#L745))
and `run_residual_openpi.py`. The reach scripts (`real_reach_rollout.py` and
`run_residual.py` with a FAST `.zip`) read it in `RealReach.step`
([real_reach.py:211](../../robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/real_reach.py#L211)), with the end-of-period pose, and
put it in `info["ee_force"]` like the sim env does.

**Where it is written.**

| run | per step | per episode |
|---|---|---|
| SAIL, B-Spline, `run_residual.py` (best.pt) | `force_profiles.npz` in the run directory: `ee_force_003`, `ee_torque_003` and `time_003` (seconds since the episode started) for episode 3 | `ee_force_n` in `episodes.jsonl`; the run's average in the manifest's `summary.ee_force_n` |
| reach (`real_reach_rollout.py`, FAST `.zip`) | `ee_force` and `ee_torque` datasets in `episodes.hdf5` ([EPISODE_HDF5.md](../../EPISODE_HDF5.md)) | attrs `ee_force_mean_n`, `_median_n`, `_p95_n`, `_max_n` |
| `run_residual_openpi.py` | `force_profiles.npz` in `--viz-dir`, else `<output-dir>_force_profiles.npz` beside the dataset | printed only |

Each episode's end-of-episode line prints `|F| mean/p95/max`, and
`python -m viz summary` shows an `|F| N avg/p95/max` column for every run that
recorded it.

**It is not the same quantity as the sim's.** robosuite's sensor sits between
the arm and the gripper, so it carries the gripper's own weight and reads about
5 N at rest. libfranka's is the *external* wrench: its model subtracts the end
effector load configured in Desk, so at rest it should read near 0 N plus
estimation error (friction and cable torque reach `tau_ext`; see
`sysid/identify_payload.py`). Compare contact forces between the two, not the
resting level. A wrong end-effector mass in Desk shows up as a constant offset
here. Two more libfranka conventions: positive means the robot pushing on the
environment, which |F| ignores, and the estimate is zeroed near a singularity.
The resting level on this rig has not been measured yet.

**It needs a redeploy.** Until the NUC runs the new server and control child,
the client gets the old 49-float state bundle, the wrench is `None`, and the run
logs `EE force not recorded` once and carries on without it. Redeploy both
NUCs:

```bash
./operate/deploy_nuc_server.sh luigi
./operate/deploy_nuc_server.sh mario
```

To read the newest real run's first episode:

```bash
python - <<'EOF'
import numpy as np
import runs
real = [p for p in (runs.data_root() / "rollouts").rglob("force_profiles.npz")
        if "time_000" in np.load(p).files]
npz = max(real, key=lambda p: p.stat().st_mtime)
z = np.load(npz)
f = np.linalg.norm(z["ee_force_000"], axis=1)          # |F| per goal sent, N
t = z["time_000"]                                      # seconds since the start
print(npz.parent.name, f"{len(f)} samples, peak {f.max():.1f} N at {t[f.argmax()]:.2f} s")
EOF
```

## Reading the comparison

```bash
python -m viz summary HuskyMango/pickup-bowl
```

```
HuskyMango/pickup-bowl
  run                        method      eps   ok   rate  median s   mean s  status       notes
  ---------------------------------------------------------------------------------------------
  20260912_143000-sail       sail          4    3    75%      9.10     9.23  completed    100Hz precision eag
  20260912_151500-bspline    bspline       4    3    75%      7.40     7.37  completed    100Hz 2.0x
  20260912_160200-multifast  multifast     4    4   100%      6.10     6.00  completed    20Hz
```

Time is over **successes only**: a failure's duration is the timeout and says
nothing about how fast a method is.

The positional argument is any path prefix under the output root, so the same
command narrows to a suite, a task or one `<timestamp>-<method>` run directory.
`--all` sweeps every task and `--json` emits the manifests instead of the table.

`--sweep <id>` is the other axis: it selects the rollouts of one sweep wherever
they landed and adds a row per backend pooling the whole thing, which is the
comparison a multi-task sweep exists to produce.

```
bsp_2x -- pooled over tasks
  method     tasks   eps    ok   rate  mean median s  notes
  ---------------------------------------------------------
  bspline        8   160   149  93.1%           4.91  2.0x
```

`--sweep latest` picks the newest sweep on disk. Only rollouts started through a
sweep runner carry an id; one launched by hand gets none unless you pass
`--sweep-id` yourself.

## How each method runs

B-Spline's loop is a port of upstream's own rollout code. SAIL's repo ships only
a simulator executor; the arm runs the hardware executor its paper describes.

| | SAIL | B-Spline |
|---|---|---|
| upstream | repo: `run_trained_agent_receding_horizon.py:rollout_diffusion_policy` (simulator); paper arXiv 2506.11948 Sec. 4.4 and App. D.1 (hardware, unreleased) | `rollout_local_policy.py:rollout_episode` + `policy_local_bspline.py:PolicyLocalBSpline` |
| port | [sail_rollout.py](sail_rollout.py), [schedule.py](sail_schedule.py) | [bspline_rollout.py](bspline_rollout.py), [bspline_spline_plan.py](bspline_spline_plan.py) |
| `--speed s` | fast rows due at s x 20 Hz; precision rows at `slow_fps` (20 Hz, 1x) | `speed_up_times` = s |
| goals | a spline fitted over the plan, streamed at `goal_hz` (100), each goal led along its velocity by kd/kp | the spline sampled at wall-clock `t`, `control_freq` (200) times a second |
| OSC | `baselines.sail.osc_kp_scale` (2) x the stock kp = 300, the paper's hardware kp; damping ratio `osc_damping_ratio` 0.5 (the paper's is 1.0) | stock at every speed, each goal led along the plan, standing in for upstream's servo speed-up |

**SAIL.** The repo's executor drives a simulator, which pauses while the policy
thinks: latency is modelled as `inf_delay` rows of the previous plan, and every
row is a goal robosuite's stiff OSC holds for one control period. Run line for
line on the arm (this port did until 2026-10-08) that is a staircase of goals
with a zero velocity target. The arm brakes toward every row and lurches to the
next, trails the plan by kd/kp (1.4 cm at 1x, 2.8 cm at 2x), and the trailing
switches EAG off -- 4 of 21 inferences guided on the 2026-10-08 run -- so
successive plans disagree. That was the shaking and the bouncing. The executor
now is the paper's ([`ScheduledPlan`](sail_schedule.py#L50)):

- a plan's row k is due at its observation's time plus the intervals before it,
  1/fast_hz or 1/slow_hz as the precision window says;
- the plan in hand keeps running while the next is inferred, and the next takes
  over when it lands, at the row due then; the old plan's later rows are
  dropped ([`install`](sail_rollout.py#L173));
- the next request goes out `execute_n_actions` (8) rows after a plan took over,
  by row H - `inf_delay` (12) at the latest, and earlier when the measured
  inference time would run the plan dry ([`request`](sail_rollout.py#L156));
- EAG conditions the next inference on the current plan's rows from the
  observation's time on, and drops guidance when the arm, at that observation,
  is more than `pos_teb` / `ori_teb` from where the plan wanted it -- upstream's
  thresholds and error definitions;
- a cubic least-squares spline, one knot every `spline_knot_rows` (4) rows, is
  fitted over the plan and streamed at `goal_hz`. Each goal is led along the
  spline's velocity by the OSC's own kd/kp (0.058 s at kp 300, damping 0.5), which turns its
  kp*e_p - kd*v into the paper's kp*e_p + kd*e_v without touching the law. A
  fit rather than an interpolation because the rows are reached poses, and the
  demonstrations' reached poses carry the recording's frame-to-frame jitter.

With the trained `filter-10-6-bowl-plate` checkpoint and a training episode
replayed into it in real time (no arm), 14 of 15 inferences were guided, the
goal jumped 0.2 cm at the median plan switch and 0.6 cm at the worst (0.9 cm
and 4.9 deg unguided), and the planned pose stayed within 0.2 cm (median) of the
demonstration.

**B-Spline.** Every 1/200 s the loop requests a new spline if the current one
ends within `predict_before_end` (0.1 s), time-aligns a new spline onto the old
one, and sends the plan sampled at `t = elapsed * speed_up_times *
origin_time_scale`. Nothing is sent before the first plan exists, and only the
robot's EE_POS lead clamp (`ee_pos_lead`) bounds how far a goal may lead the arm. Upstream speeds its servo up with the
plan for B-Spline rollouts (`set_ik_dt_scale(speed_up_times)`), so the arm
trails a sped-up plan by the distance it trailed it at 1x, and leaves its motor
stiffness alone. Here the OSC stays stock at every speed -- the controller the
demonstrations were recorded under -- and each goal is led along the plan by
(kd/kp)(1 - 1/speed): 82 ms at 2x, 109 ms at 3x
([`bspline_lead`](rollout_common.py#L401)). That holds the 1x lag on a steady
plan; unlike upstream's faster servo, the arm still recovers from a jump in the
plan at the 1x rate. `baselines.bspline.goal_lead` false sends the plan as
sampled.

One deviation, `baselines.bspline.defer_stitch` (on): upstream enters a new
plan the moment it lands. When that is before the plan's first knot, its
alignment has no window to search and the plan starts at that knot, so the
goal jumps ahead by the gap; YAM's IK servo (orientation gain 1/s) glides over
it, the OSC does not. Deferred, the old plan runs until that knot is due and
the stitch is then searched as upstream searches it
([`_install`](bspline_spline_plan.py#L353)). Offline on this task at 75 ms
latency and 1x, the stitch jump's p90 went from 1.3 cm / 1.6 deg to
0.3 cm / 0.6 deg. `stitches_deferred` in the notes counts them; false is
upstream exactly.

A second, `baselines.bspline.grasp_hold_s` (0.15 s): upstream never waits for a
grasp, and at speed the arm carried on while the fingers were still closing.
When the plan's gripper command crosses `grasp_threshold` (0.5) toward shut, the
arm holds the pose it is at for `grasp_hold_s` (0.5 s) with the gripper commanded
shut, whether or not the fingers have finished -- pause, grasp, unpause. The plan's clock stands still meanwhile
([`HoldClock`](bspline_spline_plan.py#L72)), so the plan resumes where it
stopped. The gripper stays commanded shut until the plan opens it: resumed
mid-transition, the plan's own value (about 0.5) would reopen the fingers to
half open around what they just grasped. `grasp_holds` and `grasp_hold_s` in
the notes count and time them; `grasp_hold_s` 0 disables.
Releasing never pauses: once a grasp has held, another can only trigger after
the command has opened past `grasp_rearm` (0.9) again, so a release whose
command dips back under 0.5 -- at a replan, or a spline overshoot -- is not
taken for a grasp.

Three things are this side's, not upstream's, and each is forced by the arm:

1. **Observations come from a background reader** (`ObservationPump`). A camera
   read blocks until the next frame and `get_observation` waits for both
   cameras -- 15-20 reads/s measured, 72 ms per read with the CPU loaded -- so
   the control loop never reads the robot itself; it takes the newest snapshot.
2. **The policy's two frames are two distinct snapshots** (`ObservationPump.window`):
   for B-Spline one demonstration step (50 ms) apart, as upstream's `obs_stride`;
   for SAIL one fast step apart, as upstream's frame stack is one env step,
   which past 1x is shorter than a camera period, so it is the previous frame.
   Upstream picks them by control tick, which at these read rates would often
   hand the policy the same frame twice.
3. **The dataset is written after the episode**, from frames buffered at 20 Hz.
   The video encoder holds the Python GIL for about a second when an episode's
   first frame arrives; written live, that froze the goal stream at the start
   of every episode (the 200-500 ms first `send_gap` in every earlier run).
4. **A goal costs one RPyC call, not two.** `send_action` re-reads the arm to
   anchor its goal, which an absolute EE_POS goal only uses for diagnostics; the
   observation thread makes that read instead and goals go out on it. Together
   with the GIL hand-off cut from CPython's 5 ms to
   `baselines.exec.gil_switch_interval_s`, this is aimed at the goal rate: the
   2026-10-08 B-Spline runs managed 76-100 Hz of their 200, with 25-50 ms gaps.
   Not yet measured on the arm -- the once-a-second `goals ... Hz` line says.

The SAIL server clamps the normalised guidance reference to [-1, 1]: a model
output clamped to +-1 comes back as 1.0000002 after unnormalising and
normalising again, which tripped `step_classifier_free_guidance`'s assert.

The B-Spline server runs inference the way upstream deploys it: 10 DDIM steps
(`--num-inference-steps`), the whole denoising loop replayed as one CUDA graph
(upstream's `CudaGraphDDIMSampler`), and one warm-up at startup instead of one
inside every episode.

## Things that fail silently

Read this list before debugging a rollout that "just tracks badly". Each is
covered by a check in tests/rollouts_tests/check_baseline_rollout_offline.py.

1. **The observation pose is `O_T_EE`.** The converters build every training
   observation from `ee_kinematics.eef_poses_from_qpos`, and the rollout uses the
   same function. `rollouts/residual`'s `current_ee_pose` looks like the obvious
   helper and applies a *different* correction (grip-site position, hand-body
   orientation) for sim-trained students; using it here puts both baselines 45
   degrees off distribution.
2. **`origin_time_scale` is the RECORDING rate, not upstream's 10.0.** The
   spline's knots count frames and `t` advances in knot-index units per second.
   Upstream's default is their own 10 Hz; against our 20 Hz data every plan plays
   at **0.5x** — twice the wall clock — which reads as a sluggish controller
   rather than a misconfiguration. It defaults to `control_fps()` here.
3. **SAIL executes absolute poses only.** Upstream evaluates with
   `control_delta: False`; a checkpoint whose `train.action_keys` is not an
   `absolute_actions*` key (our converter's delta `actions`) is refused.
4. **Ours takes an EE_POS base and dispatches EE_DELTA, like the reach path.**
   `run_residual.py` reads the checkpoint's own unnormaliser stats and refuses a
   base whose training actions were per-step deltas. The base's absolute poses
   are taken relative to the pose it planned from, the residual is summed in
   that normalised space (FAST's `clip(base + residual, ±chunk length)`), and
   every resulting target is executed as the one-step delta from the pose
   measured at that step -- the two stages of multi-fast's ActionChunkWrapper
   in target mode, shared with `reach_residual.py`. The manifest records
   `base_action_space: EE_POS` next to `control_mode: EE_DELTA` for that reason.
5. **The precision label must be stripped before dispatch, and only if present.**
   It is the last column. Strip it when it is not there and the gripper channel
   is amputated instead; leave it when it is and the label is commanded as a
   gripper position. The server derives this and refuses to claim a label the
   action width cannot hold.
6. **`EE_POS` goals are held within `ee_pos_lead` of the arm.** A sped-up
   plan leads the arm on purpose, and neither upstream bounds the lead. Since
   2026-11-05 the robot does (`safety.clamp_lead`, `ee_pos_lead` in
   control.yaml, 0.05 m / 0.5 rad at the time), and the OSC caps the hand wrench
   (`torque.limits.ee_force_max_n` / `ee_moment_max_nm`). Before that, 283 of 335
   recorded B-Spline episodes and 36 of 67 SAIL episodes led by more than
   0.05 m or 0.5 rad, so runs either side of that date are not like for like. `max_lead_m` / `max_lead_rad` in the episode row measure the
   plan's lead before the clamp and are never acted on. They used to abort the episode at 0.15 m /
   0.5 rad, which cut B-Spline off on its first goal whenever the arm started
   away from the demonstrations (see the home check under **Running it**).
7. **The policy's two observations are distinct snapshots, spaced as upstream
   spaces them.** B-Spline's `obs_stride` (control rate / data rate) puts them one
   demonstration step apart; SAIL's frame stack puts them one env step apart.
   Here `ObservationPump.window` picks the distinct snapshot nearest that spacing.
8. **Camera frames are resized to what the checkpoint declares.** SAIL's HDF5
   carries full-resolution frames while its config expects 84x84, and nothing
   else in the stack would notice the mismatch. Both servers report their shapes
   in the `meta` handshake.
9. **A run is filed by its TRAINING dataset, not its rollout.** The directory
   name comes from the demonstrations the policy learned from, so every method
   trained on one task lands together. A checkpoint converted before the stamp
   existed cannot say which that was, and the run stops and asks for
   `--train-dataset` rather than guessing.
10. **The two single-arm rigs expose different cameras** — `single_arm_franka` has
   cam_1/cam_5/cam_2, `single_arm_right` has cam_3/cam_4/cam_2 — so a checkpoint
   trained on one names keys the other does not have. The rollout refuses that
   before homing rather than letting it surface as a `KeyError` inside the policy
   server mid-episode. `--allow-missing-cameras` sends blank frames instead and
   accepts that the policy is off-distribution.
11. **A recorded dataset is labelled at the demonstrations' rate (20 Hz)**: every
   1/20 s, the newest observation and the goal last sent, written after the
   episode. Goals go out faster than that; `steps` counts them and
   `chunks.npz` indexes each plan by the recorded frame it took over at, which
   is what the episode pages draw it against.
12. **SAIL's policy wants what its simulator env used to hand it.** With
   `train.frame_stack: 2` (the template) every observation key must arrive as a
   `[T, ...]` stack -- the client sends both frames of the window each time, and
   the first inference of an episode gets two copies of the first frame, as
   FrameStackWrapper does; images must already be CHW float in [0, 1]; and
   `get_action` returns ONE action and then serves an internal queue unless
   asked for the sequence. The server does all three
   (`sail_bridge/policy_server.py`), and `check_policy_server.py` is where a
   regression shows up as a shape error rather than as a policy that "does
   nothing".

Every knob above lives in `config/policy.yaml` under `baselines:` and nowhere
else. `python -m franka_config get policy.baselines.sail.osc_kp_scale` prints what
the stack will actually use.

## Checking it without the robot

`tests/rollouts_tests/check_baseline_rollout_offline.py` runs both loops end to end against a
fake arm and fake policy servers — no hardware, no baseline venv:

```bash
python tests/rollouts_tests/check_baseline_rollout_offline.py
python tests/rollouts_tests/check_baseline_rollout_offline.py --only sail
```

The fake arm holds a real joint configuration and responds to a goal with a
damped-Jacobian step toward it using this repo's own `zero_jacobian`, so the
`q -> FK pose` relationship the rollout reads back is self-consistent — which is
what makes the lead monitor and the tracking-error check testable at all. The
servers are real ZMQ peers answering with synthetic chunks and splines, so the
client, the pickling and the handshake are the real ones.

It covers the ported helpers against upstream's own source; SAIL's schedule
(rows due at their own step's interval, the fitted spline and its base-frame
velocity, take-over at the row due on arrival, a plan per `execute_n_actions`
rows, a slow inference that does not run the plan dry, guidance being the
previous plan's rows from the observation on) and that a velocity-led goal is
the PD law with a velocity term; the home check against a recording's first
frames; both methods' gain channels, B-Spline's sped up with the plan; B-Spline's
goal rate, its distinct observation window, no goal before the first plan, a
stalled arm that does not end the episode, and the deferred stitch; the spline's
wall-clock timing at three `(speed_up, origin_time_scale)` combinations; goals
sent on the observation's state read; and the recorded dataset's schema, rate
and the chunk indexing the episode pages draw from.

Its `[servers]` section also drives the real servers' request handling under a
stubbed robomimic: frame stacking, image processing, key filtering,
`return_action_sequence`, and the checkpoint-config reads.

What it cannot tell you: whether the arm tracks, and whether a real checkpoint's
actions are sane — `check_policy_server.py` covers the second. Run it after
touching `rollout_common.py`, either bridge's `rollout.py`, `schedule.py` or
`spline_plan.py`.

## First run on hardware

Operator on the e-stop. Preflight per `RIGHT_ARM_RIG_HANDOFF.md` (want
`RobotMode.Idle []`) and `policy/check_policy_server.py` against the server,
then walk up:

```bash
SAIL=~/franka_data/training/HuskyMango__filter-10-6-bowl-plate/<ts>-tillicum/sail/20261008012044/models/model_epoch_400.pth
BSP=~/franka_data/training/HuskyMango__filter-10-6-bowl-plate/<ts>-tillicum/bspline/20261008_011303/checkpoints/latest.ckpt

# 1. handshake and homing only, no motion
./rollouts/baselines/sail_rollout.sh --start-server --ckpt "$SAIL" --rig=single_arm_right --dry-run --num-episodes 1

# 2. one episode at 1x per method
./rollouts/baselines/sail_rollout.sh --start-server --ckpt "$SAIL" --rig=single_arm_right --speed 1 --num-episodes 1
./rollouts/baselines/bspline_rollout.sh --start-server --ckpt "$BSP" --rig=single_arm_right --speed 1 --num-episodes 1

# 3. then --speed 2, then --speed 3
```

Check the `homing to <pose>` line before the first episode: it should name the
pose the demonstrations started from (`home_pose_raised_19cm` for
`filter-10-6-bowl-plate`), within a few millimetres.

Watch the once-a-second `goals ... Hz  send-gap avg/max` line: SAIL's should sit
at `goal_hz` (100 Hz) and B-Spline's at 200 Hz, both with a send-gap max of a few
ms. A send-gap max near 50+ ms is the arm sitting on one goal. In the episode
notes, SAIL's `switch_jump_cm_*` and `tracking_error_cm_*` say how well plans
agree and how closely the arm follows them, and `guided_inferences` against
`inferences` how often EAG was on. B-Spline runs the stock kp at every speed.
On the NUC, watch `control_command_success_rate` and reflexes in
`~/pylibfranka_server.log`. Nothing here changes `torque:`, so no
`deploy_nuc_server.sh` is needed.
