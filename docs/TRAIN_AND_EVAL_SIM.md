# Train and evaluate SAIL, B-Spline and ZAP in sim (LIBERO)

The sim version of [TRAIN_AND_EVAL.md](TRAIN_AND_EVAL.md), for whole LIBERO
suites. As written it covers libero_10, libero_goal and libero_spatial: 30 tasks,
10 per suite.

```
convert LIBERO's demos into three training sets → send to Tillicum → train SAIL,
B-Spline and base dp on Tillicum → fetch → evaluate SAIL, B-Spline and base dp →
base dp's stats → train ZAP on Tillicum → evaluate ZAP → report with charts
```

**The same recipe as on the arm.** All three methods train on the same demos with
the same network, optimizer, learning-rate schedule, EMA (a running average of
the weights, which is what inference loads) and batch size, all from
`policy/diffusion_recipe.py`. Only what each policy reads and predicts
differs. One thing is not the same: the step budget is 100k steps in sim and 200k
on the arm. To match the arm, use `--steps 200000 --name recipe-200k` in step 3;
training then takes twice as long.

**One environment for every method: the stock plant.** Robosuite's own plant and
gripper (multi-fast calls it plant `default`), and each task's 50 standard LIBERO
start states. LIBERO's original demos were recorded there, so they train as they
are. Every evaluation runs the plant the policy's demos came from, and refuses
any other.

**Names.** "Base dp" is our diffusion policy alone. "Base dp + ZAP" is base dp
with the ZAP residual on top (a point-cloud policy that corrects base dp's plan).
The code files ZAP runs as method `multifast` and base dp runs as `dp`; the
report's charts use the names above. A *task index* is a task's position in its
suite in LIBERO's own order, 0-9; everything for task 3 of libero_goal is filed
under `libero_goal_default/task_3`.

How each step works is in [rollouts/libero_sim/LIBERO_SIM.md](../rollouts/libero_sim/LIBERO_SIM.md).
An earlier version of this comparison re-recorded the demos on the fitted
`sysid_2026_09_16` plant first; that route is in LIBERO_SIM.md's
[The matched comparison](../rollouts/libero_sim/LIBERO_SIM.md#the-matched-comparison).

## Status (2026-11-03)

| step | state |
|---|---|
| 1-3 on all 30 tasks | converted and sent on 2026-11-03; 90 trainings submitted |
| evaluating on the stock plant | checked on an older stock-trained B-Spline policy (2 of 2 episodes); a sysid-trained policy still runs its own plant and is refused the stock one |
| 6, ZAP on a dp base | **never run** on any plant. The commands follow the sysid pilot's, untested on Tillicum |
| 7, eval and charts | checked end to end on libero_90 task 9 (sysid), using the old student 40cdf603 for 10 episodes |

## What it costs

Measured numbers are marked; the rest are extrapolated from them.

| step | where | time | notes |
|---|---|---|---|
| 1. convert | workstation | 15 min, three suites at once | measured 2026-11-03; 21 GB for the 30 tasks |
| 2. send | workstation | about 45 min | measured: about 20 MB/s, 1 GB a task |
| 3. train | Tillicum | about 290 GPU-hours; about 21 h with the 16-GPU cap below | measured on an H200, one task: SAIL 112 min, B-Spline 135 min, base dp 5 h 32 min |
| 4. fetch | workstation | | 4.5 GB a task |
| 5. evaluate SAIL, B-Spline, base dp | workstation | several hours | measured: 50 episodes of base dp in 135 s on libero_90 task 9 |
| 6. ZAP | Tillicum | the long pole | one 24 h teacher per task, then collection, then one student per suite |

Of the 4.5 GB a task, two thirds are checkpoints evaluation never reads: SAIL's
epoch 100, base dp's 20k-80k steps and B-Spline's best-loss `epoch=*.ckpt` files
(the last stay on Tillicum).

## Set some constants

Run this block in every new terminal on the workstation before any step.

```bash
cd ~/franka_ws && source .venv/bin/activate
TUSER=[YOUR TILLICUM USERNAME GOES HERE]   # your Tillicum (UW NetID) username
export TILLICUM_USER=$TUSER
SUITES="libero_10 libero_goal libero_spatial"
PLANT=default                              # sysid/multi-fast/cfg/plant/<name>.yaml; names every dataset
RUN=default                                # prefix of this evaluation's sweep ids; pick a new one to evaluate again

# The newest prep folder step 1 made for a suite, and its task indices.
prep_of() { python -m runs list --kind training --dataset ${1}_$PLANT | awk '$5=="prep"{print $NF; exit}'; }
tasks_of() { ls -d $(prep_of $1)/task_* | sed 's/.*task_//' | sort -n; }
# Base dp's newest checkpoint for <suite> <task index>.
base_of() { P=$(python -m runs list --kind training --dataset ${1}_$PLANT/task_$2 | awk '$5=="tillicum"{print $NF; exit}'); echo "$(ls -td $P/diffusion/*/checkpoints/last | head -1)/pretrained_model"; }
# Serve one base dp checkpoint on port 5557 and return once it answers. dp_down stops it.
dp_up() {
    ~/franka_ws/.venv/bin/python ~/franka_ws/policy/dp_bridge/policy_server.py --port 5557 \
        --ckpt-path "$1" > ~/franka_data/dp_server.log 2>&1 &
    DP_PID=$!
    ~/franka_ws/.venv/bin/python ~/franka_ws/policy/_wait_policy_server.py dp 5557 300
}
dp_down() { kill $DP_PID; wait $DP_PID 2>/dev/null; }
```

Base dp needs its own process: multi-fast's Python environment cannot load it, so
multi-fast asks this server for base dp's plans. One server holds one task's
checkpoint, which is why step 6 starts and stops it for each task.

## Folder structure

```
~/libero_data/<suite>/<suite>_relabeled/         LIBERO's demos (multi-fast's regenerate_libero_dataset.py)
~/franka_data/                                  the data root (paths.data_root)
  training/<suite>_default/<ts>-prep/task_<i>/  SAIL's and B-Spline's training data: sail.hdf5, bspline.hdf5
  training/<suite>_default__task_<i>/<ts>-tillicum/   trained policies, fetched from Tillicum
    diffusion/recipe-100k/                        base dp
    sail/<timestamp>/                             SAIL
    bspline/<timestamp>/                          B-Spline
    cluster_logs/                                 SAIL and B-Spline training logs, Slurm logs
  rollouts/<suite>_default__task_<i>/           one folder per evaluation run, <timestamp>-<method>:
                                                sail, bspline, dp (base dp) or multifast (base dp + ZAP)
  eval/<suite>_default/<ts>-<label>/            the report: charts, tables, videos, and its .zip
~/.cache/huggingface/lerobot/<suite>_default/task_<i>/   base dp's training data (a LeRobot dataset)
~/franka_ws/sysid/multi-fast/
  cfg/base_stats/libero/dp_recipe/default/<suite>/task_<i>.yaml   base dp's success rate and episode length, plus _references.npz
  logs/distill/<student>/                       ZAP students, fetched from Tillicum

Tillicum, /gpfs/scrubbed/<user>/
  tillicum/      the job scripts             franka_src/   the code the diffusion jobs run
  containers/    the images                  franka_home/  mirrors ~ above (franka_data/, .cache/)
  sysid/multi-fast/    ZAP's code: logs/fast/ teachers, data/distill/ their rollouts, logs/distill/ students
```

## First time only

1. **Images on the workstation.** Rebuild and push the baselines image whenever
   the training code in `policy/` has changed since its last push, and build
   the image that runs base dp inside a Slurm job once:
   ```bash
   cd ~/franka_ws
   TAG=$(git describe --always --dirty)
   docker build -f policy/tillicum/Dockerfile -t atsai06/franka-baselines:$TAG .
   docker tag atsai06/franka-baselines:$TAG atsai06/franka-baselines:latest
   docker push atsai06/franka-baselines:$TAG && docker push atsai06/franka-baselines:latest
   docker build -f policy/tillicum/Dockerfile.dp -t atsai06/lerobot-dp-server:v0.5.1 policy/tillicum
   docker push atsai06/lerobot-dp-server:v0.5.1
   ```
2. **Pull them on a Tillicum compute node**, not the login node:
   ```bash
   ssh $TUSER@tillicum.hyak.uw.edu
   salloc --qos=debug --gpus=1 --cpus-per-task=8 --mem=64G --time=00:30:00
   export APPTAINER_CACHEDIR=/gpfs/scrubbed/$USER/apptainer_cache APPTAINER_TMPDIR=/gpfs/scrubbed/$USER/tmp
   C=/gpfs/scrubbed/$USER/containers; mkdir -p $C $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
   apptainer pull --force $C/franka-baselines.sif docker://atsai06/franka-baselines:latest
   [ -f $C/lerobot-train.sif ] || apptainer pull $C/lerobot-train.sif docker://atsai06/lerobot-act-train:v0.5.1
   [ -f $C/lerobot-dp-server.sif ] || apptainer pull $C/lerobot-dp-server.sif docker://atsai06/lerobot-dp-server:v0.5.1
   exit
   ```
3. **multi-fast on Tillicum under your own account**, for step 6. Follow
   [sysid/multi-fast/scripts/cluster/README.md](../sysid/multi-fast/scripts/cluster/README.md)
   steps 2 and 3 (the container and your folders), with two differences.
   `bash policy/tillicum/sync.sh multifast` (on the workstation) replaces its
   `git clone`. And step 4's `sed` goes over every job script:
   `sed -i "s#/gpfs/scrubbed/ecai0608#/gpfs/scrubbed/$USER#g" scripts/cluster/*_tillicum.slurm`.

## 1. Convert (workstation)

```bash
for S in $SUITES; do
  python - $S <<'EOF' 2>/dev/null | grep '^[0-9]' |
import sys
from pathlib import Path
from rollouts.libero_sim.sim_env import resolve_task
for f in sorted(Path.home().glob(f"libero_data/{sys.argv[1]}/{sys.argv[1]}_relabeled/*_demo.hdf5")):
    print(resolve_task(sys.argv[1], f.stem), f)
EOF
  PREP=$(python -c "import runs; print(runs.data_root())")/training/${S}_$PLANT/$(date +%Y%m%d_%H%M%S)-prep
  while read -r I f; do
    out=$PREP/task_$I
    python -m rollouts.libero_sim.dataset "$f" --suite $S --out-dir $out --source-repo-id ${S}_$PLANT/task_$I
    python -m policy.sail_bridge.gripper_labels $out/sail.hdf5
  done
done
```

1. **Convert.** For every task, three training sets from the same demos and the
   same 84x84 frames: `sail.hdf5` and `bspline.hdf5` in
   `baseline_prep/<suite>_default/task_<i>/`, and base dp's LeRobot dataset in
   `~/.cache/huggingface/lerobot/<suite>_default/task_<i>`. `--source-repo-id`
   files them as `<suite>_default`, apart from the older stock-plant runs under
   `<suite>/task_<i>`, which were trained before the shared recipe.
2. **Label SAIL's precise steps** from gripper events, as on the arm: 9-38% of
   steps on most tasks. SAIL slows down on these steps. Two libero_goal tasks
   barely use the gripper and get almost none: task 0, open the middle drawer
   (2%), and task 5, push the plate (0%), so SAIL plays them nearly all fast.
   Without labels, SAIL runs its own labelling pass (AWE) on Tillicum instead,
   about 27 min a task.

Keep the LeRobot datasets after training: base dp's policy server reads which
environment its demos came from out of the dataset's `source.json`, and the
evaluation refuses a base whose environment it cannot confirm.

## 2. Send to Tillicum (workstation)

```bash
bash policy/tillicum/sync.sh code
for S in $SUITES; do
  for I in $(tasks_of $S); do
    bash policy/tillicum/sync.sh sim $(prep_of $S)/task_$I
    bash policy/tillicum/sync.sh lerobot ${S}_$PLANT/task_$I
  done
done
```

Sends the code the training jobs run, then each task's `sail.hdf5`,
`bspline.hdf5` and LeRobot dataset. It asks for your password and a Duo push
once, at the first transfer. Every later transfer reuses that login, which stays
open until no transfer has used it for 30 minutes, so the whole loop needs one
login however long it runs. Running the block again resumes and skips what
arrived.

## 3. Train SAIL, B-Spline and base dp (Tillicum login node)

90 trainings: SAIL, B-Spline and base dp for each task, one GPU each. Slurm would
let them take up to 48 GPUs at once; on a shared cluster with hundreds of jobs
waiting, these commands hold them to 16 instead. SAIL and B-Spline run as one
array per suite with at most 2 trainings at a time; base dp runs in 10 lanes, each
lane one training after another.

```bash
T=/gpfs/scrubbed/$USER/tillicum; CLUSTER_DATA=/gpfs/scrubbed/$USER/franka_home/franka_data; PREP=$CLUSTER_DATA/baseline_prep
PLANT=default; LANES=10
export WANDB_API_KEY=<your wandb key>
for S in libero_10 libero_goal libero_spatial; do
  bash $T/submit_libero_train.sh ${S}_$PLANT --steps 100000 --max-running 2 --apply \
      -- --extra --wandb --wandb-project franka-recipe
done
LANE=(); n=0
for S in libero_10 libero_goal libero_spatial; do
  for d in $PREP/${S}_$PLANT/task_*; do
    l=$((n % LANES)); n=$((n + 1))
    out=$(bash $T/submit_diffusion_train.sh ${S}_$PLANT/${d##*/} --steps 100000 --name recipe-100k \
          ${LANE[$l]:+--after ${LANE[$l]}} --apply -- --ee-state=as-recorded --wandb.project=franka-recipe)
    echo "$out" | tail -1
    LANE[$l]=$(echo "$out" | awk '/Submitted batch job/ {print $4}')
  done
done
```

`--ee-state=as-recorded` is the one difference from the arm's commands: the sim
state already is the end-effector pose, so the job must not convert joint angles
into one. Leave out both `--apply` to see what would be submitted. To let the
SAIL and B-Spline arrays use more GPUs later:
`scontrol update JobId=<array job id> ArrayTaskThrottle=<n>`.

To track the jobs:

```bash
squeue -u $USER
for S in libero_10 libero_goal libero_spatial; do
  bash $T/progress.sh ${S}_$PLANT                                   # SAIL and B-Spline: epoch, speed, time left
  for d in $PREP/${S}_$PLANT/task_*; do bash $T/progress.sh diffusion ${S}_$PLANT/${d##*/}; done   # base dp
done
```

Loss curves are in the wandb project `franka-recipe`. Tillicum stops a job after
12 hours. Submitting the SAIL and B-Spline block again resumes what is unfinished
and skips what finished; for base dp, submit `submit_diffusion_train.sh` again
for the tasks `progress.sh` does not report finished.

## 4. Fetch the policies (workstation)

Once `progress.sh` says `finished` for every job:

```bash
for S in $SUITES; do
  for I in $(tasks_of $S); do bash policy/tillicum/sync.sh fetch ${S}_$PLANT/task_$I; done
done
```

Copies the policies and the training logs into a new
`<data root>/training/<suite>_default__task_<i>/<ts>-tillicum/` per task (logs in `cluster_logs/`).

## 5. Evaluate SAIL, B-Spline and base dp (workstation)

Every condition runs 50 episodes per task, one from each of LIBERO's 50 start
states, on the stock plant. SAIL plays its fast steps at 100 Hz, under four OSC
settings (stiffness kp and damping ratio): 300 / 0.5 (its default,
`config/policy.yaml`), 1000 / 1.0, 2000 / 0.75 and 3000 / 0.5. B-Spline runs at
1x, 2x and 4x speed at the plant's kp 150 and damping ratio 1. A suite's seven
settings run at once, each with its own policy-server port:

```bash
for S in $SUITES; do
  P=$(prep_of $S); port=5560
  for g in "300 0.5 050" "1000 1.0 100" "2000 0.75 075" "3000 0.5 050"; do
    set -- $g; id=${RUN}_sail_kp$1_d$3
    python -m rollouts.libero_sim.evaluate $P --backend sail --num-episodes 50 --save-video --resume \
        --sweep-id $id --log-dir $P/rollout_logs_$id \
        --extra --port $((port++)) --osc-kp $1 --osc-damping-ratio $2 > $P/eval_$id.log 2>&1 &
  done
  for x in 1 2 4; do
    id=${RUN}_bsp_${x}x
    python -m rollouts.libero_sim.evaluate $P --backend bspline --num-episodes 50 --save-video --resume \
        --sweep-id $id --log-dir $P/rollout_logs_$id \
        --extra --port $((port++)) --speed-up-times $x > $P/eval_$id.log 2>&1 &
  done
  wait
done
```

`tail $(prep_of libero_10)/eval_${RUN}_*.log` shows progress (one suite at a time; use the suite's `prep_of`).
`--resume` makes running the block again skip what finished.

**Base dp alone**, through the same loop:

```bash
for S in $SUITES; do for I in $(tasks_of $S); do
  ./rollouts/libero_sim/libero_rollout.sh --backend dp --start-server --port 5567 --ckpt "$(base_of $S $I)" \
      --suite $S --task $I --num-episodes 50 --save-video --sweep-id ${RUN}_dp
done; done
```

## 6. Train and evaluate ZAP

ZAP trains in three stages on Tillicum: an RL teacher for each task (24 h), 500
rollouts of each teacher, and then one point-cloud student per suite distilled
from them. Every job that rolls base dp out starts its own copy of base dp's
server. Base dp runs with robosuite's own gripper throughout, because it learned
its grasp timing from demos recorded with it; ZAP's earlier students ran a faster,
stronger gripper (speed 0.05, 40 N).

**6a. Base dp's stats (workstation).** The teacher needs base dp's success rate
and episode length, and 20 of its successful paths as references, for every task.

```bash
cd ~/franka_ws/sysid/multi-fast
for S in $SUITES; do for I in $(tasks_of $S); do
  export DP_BASE_CKPT=$(base_of $S $I)
  dp_up "$DP_BASE_CKPT" || { dp_down; continue; }
  UV_NO_SYNC=1 ARM_FILTER=dp_recipe TASKS=${S}_$I EXTRA_OVERRIDES="plant=$PLANT" \
      OUT_DIR=logs/action_space_sweep/dp_recipe_${S}_${I}_$PLANT bash ~/franka_ws/sysid/multi-fast/scripts/libero/eval_action_space_sweep.sh "" 50 10
  .venv/bin/python ~/franka_ws/sysid/multi-fast/scripts/libero/sweep_to_base_stats.py logs/action_space_sweep/dp_recipe_${S}_${I}_$PLANT
  [ -f cfg/base_stats/libero/dp_recipe/$PLANT/$S/task_$I.yaml ] && \
      UV_NO_SYNC=1 MUJOCO_GL=egl bash ~/franka_ws/sysid/multi-fast/scripts/utils/precompute_references.sh ${S}_dp libero.task_id=$I plant=$PLANT
  dp_down
done; done
grep -H avg_success_rate cfg/base_stats/libero/dp_recipe/$PLANT/libero_*/task_*.yaml
cd ~/franka_ws
bash policy/tillicum/sync.sh multifast       # the code and these stats, for the Tillicum jobs
```

A task where base dp never succeeds gets no stats file and no teacher; ZAP is still
evaluated on it.

**6b. On the Tillicum login node**, first these, in any new terminal:

```bash
cd /gpfs/scrubbed/$USER/multi-fast
PLANT=default
export WANDB_API_KEY=<your wandb key>
export DP_SERVER_SH=/gpfs/scrubbed/$USER/tillicum/dp_server.sh
# Base dp's checkpoint for <suite> <task index>, as the jobs see it.
JOB_DATA=/home/franka/franka_data     # the cluster keeps its own layout; sync.sh fetch files it as a run
ckpt_of() { echo $JOB_DATA/policies/${1}_$PLANT/task_$2/diffusion/recipe-100k/checkpoints/last/pretrained_model; }
# A teacher's id, from its Slurm job id.
teacher_of() { cat logs/slurm_logs/train_fast_$1/seed1/wandb_run_id.txt; }
```

**Teachers**, one per task that has base stats. Run this once; it appends each
job to `teachers_dp_recipe_default.txt`, which the next blocks read. The teachers
use the settings of the pi0.5 teachers ZAP was built on (`77bb0d2a`): variable
impedance (the residual also sets the controller's stiffness and damping) and a
cumulative residual.

```bash
for S in libero_10 libero_goal libero_spatial; do
  for f in cfg/base_stats/libero/dp_recipe/$PLANT/$S/task_*.yaml; do
    I=$(basename $f .yaml); I=${I#task_}
    export DP_BASE_CKPT=$(ckpt_of $S $I)
    JOB=$(sbatch --parsable --export=WANDB_API_KEY,DP_SERVER_SH,DP_BASE_CKPT \
        scripts/cluster/run_tillicum.slurm online ${S}_${I}_dp plant=$PLANT policy.cumulative_residual=True)
    echo "$S $I ${JOB%%;*}" | tee -a teachers_dp_recipe_default.txt
  done
done
```

**Collect** 500 rollouts of each teacher, once every teacher has finished
(`squeue -u $USER` shows no `train_fast`):

```bash
while read -r S I JOB; do
  mkdir -p data/distill/dp_recipe_${S}_default
  export DP_BASE_CKPT=$(ckpt_of $S $I)
  sbatch --export=WANDB_API_KEY,DP_SERVER_SH,DP_BASE_CKPT scripts/cluster/collect_distill_tillicum.slurm \
      ${S}_dp libero.task_id=$I plant=$PLANT teacher.id=$(teacher_of $JOB) distill.teacher_set=dp_recipe_${S}_default
done < teachers_dp_recipe_default.txt
```

**Students**, one per suite, once collection has finished:

```bash
for S in libero_10 libero_goal libero_spatial; do
  SET=dp_recipe_${S}_default
  {
    echo "notes: |"
    echo "  ZAP on the shared-recipe diffusion base (dp_recipe), stock plant and gripper,"
    echo "  variable impedance, cumulative residual."
    echo "suites:"
    echo "  $S:"
    while read -r s I JOB; do
      [ "$s" = "$S" ] && [ -f data/distill/$SET/${S}_$I.hdf5 ] && echo "    $I: '$(teacher_of $JOB)'"
    done < teachers_dp_recipe_default.txt
  } > cfg/teacher_sets/$SET.yaml
  cat cfg/teacher_sets/$SET.yaml
  sbatch scripts/cluster/train_distill_tillicum.slurm online policy=pointnet_xa2 data.teacher_set=$SET
done
```

`policy=pointnet_xa2` is 40cdf603's student architecture. 40cdf603 also trained on
reach data, but that was collected on the sysid plant, and the student trainer
refuses to mix plants; add it with `data.allow_plant_mismatch=True` only on
purpose. The teacher set lists only the tasks whose collection finished; a task
left out is held out from that student, which is fair to evaluate but worth
saying when you report it.

The students' ids, once they finish:

```bash
for S in libero_10 libero_goal libero_spatial; do
  echo "$S $(grep -l "teacher_set: dp_recipe_${S}_default" logs/distill/*/run_cfg.yaml | xargs -r ls -t | head -1 | cut -d/ -f3)"
done
```

**6c. Evaluate base dp + ZAP (workstation).** Fetch the three students that
printed, then evaluate each suite with its newest student:

```bash
for id in <the three ids>; do bash policy/tillicum/sync.sh student $id; done
declare -A STUDENT
for S in $SUITES; do
  STUDENT[$S]=$(grep -l "teacher_set: dp_recipe_${S}_default" sysid/multi-fast/logs/distill/*/run_cfg.yaml \
      | xargs -r ls -t | head -1 | cut -d/ -f4)
  echo "$S: ${STUDENT[$S]}"                      # each suite must print an id
done
cd ~/franka_ws/sysid/multi-fast
for S in $SUITES; do for I in $(tasks_of $S); do
  export DP_BASE_CKPT=$(base_of $S $I)
  dp_up "$DP_BASE_CKPT" || { dp_down; continue; }
  UV_NO_SYNC=1 MUJOCO_GL=egl bash ~/franka_ws/sysid/multi-fast/scripts/distill/eval.sh ${S}_dp libero.task_id=$I plant=$PLANT \
      libero.comparison_env=true n_eval=50 env.n_envs=10 student.id=${STUDENT[$S]}
  dp_down
  (cd ~/franka_ws && python -m rollouts.libero_sim.import_eval_distill \
      sysid/multi-fast/logs/distill/${STUDENT[$S]}/${S}_$I/comparison.json --sweep-id ${RUN}_zap)
done; done
cd ~/franka_ws
```

`libero.comparison_env=true` puts multi-fast's eval in the same environment and
start states as the other methods. The importer files each run beside theirs,
tagged with the sweep id the report reads. Add `save_video=True` to the eval for
a video of each env's first episode, under the student's folder.

## 7. Report

```bash
OUT=$(python -c "import runs; print(runs.data_root())")/eval/libero_$PLANT/$(date +%Y%m%d_%H%M%S)-${RUN}_report
SWEEPS=$(for g in kp300_d050 kp1000_d100 kp2000_d075 kp3000_d050; do echo ${RUN}_sail_$g; done; \
         echo ${RUN}_bsp_1x ${RUN}_bsp_2x ${RUN}_bsp_4x ${RUN}_dp ${RUN}_zap)
python -m viz collect $OUT $SWEEPS
for S in $SUITES; do python -m viz summary ${S}_$PLANT > $OUT/$S.runs.txt; done
(cd $(dirname $OUT) && zip -qr $(basename $OUT).zip $(basename $OUT))
echo "scp franka@deepblue:$OUT.zip ."
```

Leave `${RUN}_zap` out until step 6 is done. The last line prints the command that
downloads the zip to your PC.

| in the folder | what it is |
|---|---|
| `comparison.<suite>.png` | every condition side by side, one sheet per suite: pooled success, time to success, replans per step, success per task, wrist force per task |
| `<sweep>.<suite>.png` | one sheet per condition and suite: summary tiles, outcome per task, every episode's duration and wrist force, episode-length and peak-force histograms, every episode's force over time, and the run's settings |
| `<sweep>.summary.txt` | the condition's table per task, pooled per suite and over all three |
| `<suite>.runs.txt` | every run of a suite, one row each, tagged with its environment |
| `index.json` | each run's success rate, times, force and video counts |
| `videos/<sweep>/<task>/{success,timeout}/` | SAIL's, B-Spline's and base dp's episode videos |

Success is LIBERO's own check that the task is done. Time to success counts
successful episodes only, in simulated seconds. Wrist force is the gripper's
wrist sensor; about 5 N at rest is the gripper's own weight.

## When something fails

| symptom | cause |
|---|---|
| step 1: `... exists; delete it to convert over it` | that task's LeRobot dataset was converted already. Delete `~/.cache/huggingface/lerobot/<suite>_default/task_<i>` or add `--skip lerobot`, then re-run the gripper labels, since `sail.hdf5` was rewritten |
| step 3: `expected [7 joints, gripper] states, got width 9` | `--ee-state=as-recorded` is missing from the diffusion job |
| step 3, submit: `no .../franka_src/...` | step 2's `sync.sh code` has not run |
| `progress.sh`: `FAILED: ...` | it prints the log path; the troubleshooting tables are in [LIBERO_SIM.md](../rollouts/libero_sim/LIBERO_SIM.md#training-on-tillicum) |
| `the policy's demos were recorded in ..., but this rollout runs in ...` | `--plant` names a plant other than the one the policy's demos came from |
| `no reply from the dp policy server`, or `dp_up` returns without `ready` | the server did not start; read `~/franka_data/dp_server.log` |
| `dp_server.log`: `Address already in use` | a server from an earlier loop is still up: `kill $DP_PID`, or `ss -ltnp \| grep 5557` for its pid |
| `lerobot_dp base: the server holds ..., not base_policy.checkpoint=...` | `DP_BASE_CKPT` and the server name different checkpoints |
| `lerobot_dp base: ... recorded in a different environment` | `plant=` names another plant, a gripper override differs from the demos', or the LeRobot dataset was deleted |
| step 6a writes no stats for a task | base dp never succeeded on it; it gets no teacher. If step 5's base dp succeeds on the same task, see the next row |
| step 6a scores base dp near 0% with high wrist force, while step 5 scores it well | the run started with LIBERO's half-closed gripper instead of settling with it open, as every demo did. The `_dp` overrides in `sysid/multi-fast/scripts/task_config.sh` pass `++settle_steps=10` since 2026-11-06; an older multi-fast on Tillicum needs `sync.sh multifast` |
| step 6a after retraining base dp prints `[have]` and `have ...` | the earlier base dp's eval and stats are still there. Delete `sysid/multi-fast/logs/action_space_sweep/dp_recipe_<suite>_<i>_default/` and add `--force` to `sweep_to_base_stats.py` |
| `No base stats at cfg/base_stats/libero/dp_recipe/...` | step 6a has not run for this task, or its stats did not reach Tillicum (`sync.sh multifast`) |
| `traj_deviation_lambda > 0 requires ... references` | step 6a's `precompute_references.sh` |
| a Slurm job: `no .../lerobot-dp-server.sif` | first-time step 2 |
| `..._dp names no task id to find its dp checkpoint by` | `DP_BASE_CKPT` is not set in this shell |
| `n_eval=... must be a multiple of env.n_envs` | keep `n_eval=50 env.n_envs=10`, so that each start state runs exactly once |
| `env ...'s episode ... started at state ..., not ...: a reset outside the schedule` | something reset an eval env an extra time; the run's start states no longer match the baselines', so its numbers cannot be used |
| `python -m viz summary`: `no runs tagged ...` | the eval was imported without `--sweep-id`. Delete that run folder under `<data root>/rollouts/` and import again with it |
| `python -m viz summary` ends with `NOT COMPARABLE` | some runs come from another environment; compare only rows from the same one |
