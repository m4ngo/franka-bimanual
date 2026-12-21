# Entry points: recording, replaying and comparing real and sim

Every script that moves the real arm, runs the sim, or compares the two, grouped
by what you want to do. Workstation venv (`~/franka_ws/.venv`) unless the row says
`sysid/multi-fast/.venv`. File formats are in [EPISODE_HDF5.md](EPISODE_HDF5.md).

## replay vs rerun, in one paragraph

`replay_goals_in_sim.py` **replays goals**: it takes the OSC goal the real arm was
actually sent at every step and sends the same goal to the sim arm, open loop. The
policy is not involved; the sim arm is told exactly where real's arm was told to
go, so any difference in where it ends up is the plant (and the controller
constants). Use it for sysid questions.

`rerun_policy_in_sim.py` **reruns the policy**: it puts the sim arm at the real
episode's start joints on the real episode's curve, loads the same checkpoint,
and lets the policy act on what the sim arm sees, closed loop. The goals it sends
are its own. Use it for policy questions: would this residual have done the same
thing in sim, and where does its behaviour diverge once the plant differs.

Both write `sim_replay.hdf5` beside the real `episodes.hdf5` and then render
the comparison (the sim overlay on `episode_*.html`, `errors.json`) through `python -m viz episode`
in the workstation venv; `--no-viz` skips that, and `python -m viz episode <run>`
re-renders on its own.

## The three data formats

| format | what it is | who makes it | who reads it |
|---|---|---|---|
| LeRobot dataset (`~/franka_data/recordings/<repo>/<ts>-record/dataset/`) | training data: images, state, action rows `[x y z qx qy qz qw gripper kp kd]` | `lerobot-record` wrappers, `run_residual.py` (best.pt), `rollout_policy.sh`, the baseline rollouts | `policy/training/lerobot_train_recipe.py` (lerobot-train on the shared diffusion recipe), `policy/train_pipeline.py` (conversion + all three trainings from one yaml), `replay.sh`, `replay_dataset.py`, `real_trajectory_rollout.py`, `lerobot_to_hdf5.py` |
| episode HDF5 (`episodes.hdf5`, `sim_replay.hdf5`, `excitation.hdf5`) | one trajectory per group: goals, joints, EE pose, gains, curve | the rollouts, excitation and conversions below | the sim replays, the plant fit, the figures |
| sim sweep HDF5 (`~/sysid/<condition>/data.hdf5`) | sim-generated reference sweeps (sine/circle deltas) | `sysid/multi-fast/scripts/sysid/collect_osc_sweeps.py` | `sysid/run_sysid.py --mode replay`, `sysid/tune.py` |

## Setting up, deploying and checking the rig

| script | does | notes |
|---|---|---|
| `operate/setup_workstation.sh` | one-command workstation setup: `<repo>/.venv`, pinned packages, extras, the six editable packages, config check, baseline venvs | safe to re-run; `--no-baselines`, `--dry-run`; its header lists the uninstall steps |
| `operate/deploy_nuc_server.sh <mario\|luigi> [--no-restart]` | resolves `control.yaml`'s `torque:` block, copies the torque server and controller to the NUC, restarts it under `chrt -f 80` | re-run after any `torque:` or NUC-source change |
| `operate/kill_nuc_server.sh [mario\|luigi]` | stops the NUC server | the kill step of the deploy script on its own |
| `operate/open_fci.sh <mario\|luigi\|left\|right>` | forwards port 443 to the arm's Desk (needs `sudo`) | then browse `https://localhost` |
| `operate/bringup.sh` | key setup and Desk windows | still starts the older `start_control.sh`, which this stack cannot use; deploy with the script above |
| `operate/home_pose.py` | saves and drives named home configurations (`config/home_poses/*.json`) | joint mode |
| `operate/check_spacemouse.py` | prints raw SpaceMouse channels and the base-frame delta they become | no arm |
| `operate/check_franka_gripper.py --arm <left\|right>` | opens and closes one Franka Hand and times each command; `--stack` goes through `FrankaGripper.move()`, `--bench` runs a fixed sequence, `--watch` adds when the fingers moved | opens its own connection: stop robot scripts first |
| `rollouts/openpi_client_franka.py` | single-arm OpenPI inference client: DROID-style joint-velocity observations to a remote websocket policy | joint mode |

## Recording on the real arm

| script | drives the arm with | writes | notes |
|---|---|---|---|
| `operate/teleop.sh`, `gello_ee_teleop.sh`, `spacemouse_teleop.sh`, `single_arm_teleop.sh <mode>` | a human leader (GELLO joint / GELLO EE / SpaceMouse) | nothing | teleop only |
| `operate/record_data.sh`, `ee_record_data.sh` `<repo_id> <n_eps> <task> <resume>` | GELLO teleop, bimanual | LeRobot dataset under `recordings/<repo>/<ts>-record/dataset/` | joint-mode / EE-mode |
| `operate/single_arm_teleop.sh <mode>`, `operate/teleop_single_arm.py <mode>` | one leader on one arm; `teleop_single_arm.py`'s `MODES` table is the only place leader and control mode are paired | nothing | modes `spacemouse_delta`, `spacemouse_ee`, `gello_ee`, `gello`; `--rig` picks the profile |
| `operate/lerobot_record_homed_single_arm.py` | one leader on one arm (`--teleop-mode` from `teleop_single_arm.py`'s table), homing between episodes | LeRobot dataset | the single-arm recorder |
| `operate/rollout_policy.sh` | a trained LeRobot policy | LeRobot dataset | bimanual |
| `rollouts/baselines/sail_rollout.sh`, `bspline_rollout.sh` | a baseline policy in its own venv, via a policy server | LeRobot dataset under `~/franka_data/rollouts/<train-dataset>/<ts>-<method>/`, the end-effector force in `force_profiles.npz`, every plan in `chunks.npz`, and an `episode_<NNN>.html` per episode | `check_policy_server.py` is the preflight; `python -m viz episode <run>` re-renders the pages of a run |
| `rollouts/residual/run_residual.py --base-policy <ckpt> --residual-policy best.pt` | LeRobot base policy (EE_POS targets; a delta-trained checkpoint is refused) + point-cloud residual, executed as the reach path executes its base: targets composed relative to the chunk anchor, each dispatched as the one-step delta from the measured pose | LeRobot dataset + viz HTML + `force_profiles.npz` | `run_residual_openpi.py` is the same loop with an OpenPI base |
| `rollouts/residual/run_residual.py --residual-policy <FAST .zip> --seed S` | analytic reach base + FAST residual (`--policy base\|residual\|both`) | `~/franka_data/rollouts/<rig>/<ts>-reach_residual/episodes.hdf5` + viz HTML | the run `rerun_policy_in_sim.py` twins |
| `rollouts/real_reach_rollout.py` | analytic reach base policy only, seeded curve | `~/franka_data/rollouts/<rig>/<ts>-real_reach/episodes.hdf5` + HTML | the run `replay_goals_in_sim.py` replays |
| `sysid/excite_panda.py [--kp/--kd] [--gain-amp]` | panda_control excitation trajectories, fixed or oscillating gains | `~/franka_data/sysid/<rig>/<ts>-<tag>/{ee_pose,ee_delta}/excitation.hdf5` | the sysid recording; `--dry-run` off-hardware |
| `sysid/run_sysid.py --mode track\|replay` | sine/circle/hold specs, or a sim sweep file | `~/franka_data/sysid/<rig>/<ts>-<tag>/` | the older bulk collector |
| `sysid/delta_sweep.py --backend real`, `joint_id.py --backend real`, `identify_payload.py`, `identify_bias.py` | fixed probes | `~/franka_data/sysid/<rig>/<ts>-<tool>/` | the sysid ladder (SYSID.md); each has a `--backend sim` or sim twin except the last two |
| `operate/measure_joint_friction.py`, `sysid/measure_vibration.py` | per-joint friction, and vibration against `friction_kc` | stdout; no run folder | not sysid run writers: they command the arm, print, and leave `config/` to you |
| `operate/check_osc_axes.py` | one OSC axis at a time | stdout | commanded vs measured per axis |

## Replaying on the real arm

| script | replays | as | notes |
|---|---|---|---|
| `operate/replay.sh <repo> <episode>` | one LeRobot episode | joint positions | `lerobot-replay` |
| `rollouts/replay_dataset.py --mode delta\|ee_pose` | a whole LeRobot dataset | EE_DELTA as recorded, or the absolute goals those deltas produced (EE_POS) | re-measures old recordings under the current controller |
| `rollouts/real_trajectory_rollout.py --source arm [--gain-amp]` | one LeRobot episode's absolute goals (`--episode N`), or every episode's (`--all`); EE_DELTA or EE_POS source | EE_POS | writes `episodes.hdf5`, one group per episode; `--source dataset` writes the recording itself instead (no arm). `sysid/merge_episodes.py` joins it with an excitation run for the fit |
| `sysid/tune.py <sim ref> [--sweep knob=...]` | a sim sweep trajectory's deltas | EE_DELTA | scores real against sim per step while sweeping `tuning:` knobs |
| `sysid/run_sysid.py --mode replay <sim.hdf5>` | a sim sweep file's deltas | EE_DELTA | older |

## Running a real trajectory in sim (`sysid/multi-fast/.venv`)

| script | input | what sim does | output |
|---|---|---|---|
| `sysid/multi-fast/scripts/reach/replay_goals_in_sim.py <run> --episode N\|<name> [--plant]` | `episodes.hdf5` (reach, trajectory, or an excitation file) | re-issues the real goals open loop from the real start | `sim_replay.hdf5` (`mode: replay_absolute_goal`) |
| `sysid/multi-fast/scripts/reach/rerun_policy_in_sim.py <run> [--episode] [--plant]` | a `run_residual.py` FAST run | same checkpoint, closed loop, on the real start and curve | `sim_replay.hdf5` (`mode: policy_rerun`) |
| `sysid/multi-fast/scripts/sysid/rollout_fit.py <fit dir> --real-dir <dir>` | any directory of episode files | the fitted plant tracks the real goals open loop, the fit's own env | overlays + the fit's summary YAML with error by gain tercile |
| `sysid/multi-fast/scripts/sysid/fit_sim_controller.py` | a directory of episode files (`fit.real_dir`) | fits the plant (armature, friction) to them | `logs/sysid_fit/<ts>/` |
| `sysid/delta_sweep.py --backend sim`, `joint_id.py --backend sim --q ...` | the real run's anchor | the same probe in mujoco | `~/franka_data/sysid/` for `--compare` |
| `sysid/multi-fast/scripts/sysid/collect_osc_sweeps.py` | a config | open-loop delta sweeps in sim, optional gain grid | sim sweep HDF5 |
| `eval_fast.py env_name=reach` | a FAST checkpoint | the sim's own evaluation on sim-sampled curves | wandb / videos |

## Rolling a baseline out in LIBERO (`sysid/multi-fast/.venv` + the policy's venv)

The sim half of the SAIL / B-Spline comparison, described in full in
[rollouts/libero_sim/LIBERO_SIM.md](../rollouts/libero_sim/LIBERO_SIM.md). The env is **stock**
robosuite -- no plant, controller or gripper overrides -- because that is the
model `regenerate_libero_dataset.py` recorded the demonstrations under.

| script | does | output |
|---|---|---|
| `rollouts/libero_sim/dataset.py <demo.hdf5\|suite dir> --out-dir <dir>` | a regenerated LIBERO file to `task_<i>/{sail,bspline}.hdf5`, `<i>` its index in the suite | training data, one pair per task |
| `rollouts/libero_sim/train.py <prep dir> --tasks-file ... --steps N` | the unchanged trainers, one policy per task per backend, one after another; `--resume` continues an unfinished one from its newest checkpoint | `~/franka_data/training/<suite>__task_<i>/<ts>-<backend>/` per task and backend (the trainer's own folders inside) + `.trained.json` |
| `policy/tillicum/submit_libero_train.sh <suite> --tasks "3 4" --steps N --apply` | on Tillicum: the same trainings as a Slurm array, one GPU each, all at once, in the image `policy/tillicum/Dockerfile` builds | the same layout under `/gpfs/scrubbed/$USER/franka_home/franka_data/`, synced back by rsync |
| `rollouts/libero_sim/libero_rollout.sh --backend sail\|bspline --start-server --ckpt <C> --task <i>` | one task: policy server in its own venv, LIBERO env in multi-fast's, absolute pose targets inverted to OSC deltas. SAIL runs its own OSC gains (`baselines.sail.sim_osc`); `--osc-kp` and `--osc-damping-ratio` override them | a run dir under `~/franka_data/rollouts/<suite>/`, with each episode's wrist force in `force_profiles.npz` |
| `rollouts/libero_sim/libero_rollout.sh --backend pi05 --task <i>` | multi-fast's base policy (pi0.5) on the same env, init states and clock; loads in-process, no server | a run dir filed as `pi05` |
| `sysid/multi-fast/scripts/distill/eval.sh libero_90_target libero.task_id=<i> plant=... student.log_dir=~/checkpoints student.id=<id>` | a ZAP student (`~/checkpoints/<id>`) on its pi0.5 base, on the sysid plant; see [A ZAP student from multi-fast](../rollouts/libero_sim/LIBERO_SIM.md#a-zap-student-from-multi-fast) | success rate on stdout; with `save_video=True`, mp4s and point-cloud HTML under `~/checkpoints/<id>/<suite>_<i>/` |
| `rollouts/libero_sim/evaluate.py <prep dir> --tasks-file ...` | that rollout for every task and all three backends; tags them all with one sweep id and prints the pooled table at the end. `--save-video` for an mp4 per episode (~145 KB), `--extra --speed-up-times N` to sweep B-Spline's speed | the same run dirs, each carrying `run.sweep` |
| `python -m viz summary --sweep <id>\|latest` | one sweep's rollouts wherever they landed, plus a pooled row per backend | the comparison table |
| `python -m viz summary --sweep <id> [<id> ...]` | an HTML summary sheet per task, with a section per sweep (run parameters including the OSC gains and step limit, outcome per task). It opens with bar charts comparing the methods: success rate with its 95% interval, completion time, successes per minute, peak contact force and how episodes ended; then the methods table with each run's checkpoint and command. The charts are also written as 1920x1080 PNGs for slides and Slack (taller past 12 bars): `summary.png` holds all of them, `summary_success.png`, `_time`, `_throughput` and `_force` one each | `<root>/eval/<dataset>/<ts>-summary/` |
| `python -m viz summary --runs <run-dir> [<run-dir> ...] --out-dir <dir>` | the same sheet, charts included, for real-arm run directories, one row per run (`--labels` names them) | the summary sheet and its PNGs under `<dir>` |
| `python -m viz stitch --runs <base-run> <residual-run> -o <dir>` | episode N of each run stacked, cameras side by side, with a wall-clock timer and race bar per run; H.264 | `<dir>/episode_NNN.mp4`, `<dir>/all_episodes.mp4` |
| `python -m viz package <repo_id>` | the real comparison for one task: the newest 20-episode run of SAIL 5x, B-Spline 1x/2x/4x, base dp and base dp + ZAP, their sheets, `python -m viz summary` table, per-episode 3D pages and labelled clips ([TRAIN_AND_EVAL.md](TRAIN_AND_EVAL.md)) | `~/franka_data/eval/<dataset>/<ts>-real_eval/` and its `.zip` |
| `python -m viz collect <out-dir> <id> [<id> ...]` | those sheets, each sweep's `python -m viz summary` table, and every rollout video, in one handover folder, videos split by outcome | `<out-dir>/summary.html`, `summary*.png`, `<sweep>.summary.txt`, `videos/<sweep>/<task>/{success,timeout}/`, `index.json` |
| `tests/rollouts_tests/check_libero_sim_rollout.py --task <T> [--targets reached] [--osc-kp ...]` | replays a demo's own recorded targets through the executor; `--targets reached` replays SAIL's targets on SAIL's schedule instead, to measure a controller | pass/fail per demo, the delta-vs-recorded error, and the share of control steps at a torque limit |

Episode time is reported in **simulated** seconds, in `wall_time_s`, so
`python -m viz summary` compares methods on a clock that does not depend on the
machine; `clock_time_s` carries the real elapsed time beside it.

Every page and image takes its colours from [viz/theme.py](../viz/theme.py): sim is blue and real
is orange, the base policy aqua and the residual violet, and nothing else uses those four. Add a colour
there, never in a plot.

`replay_goals_in_sim.py` and `rollout_fit.py` both track real goals open loop. The
difference is the sim they build: `rollout_fit.py` rebuilds the fit's env exactly
(the plant it found, its Stribeck friction, its law armature) and is the sysid
answer; `replay_goals_in_sim.py` uses the reach env with an exported `cfg/plant`
yaml plus the real torque rate limit and reports success and cursor like the
task does.

## Comparing real and sim

| script | compares | output |
|---|---|---|
| `python -m viz episode <run>` | `episodes.hdf5` against `sim_replay.hdf5`, episode by episode | `episode_<ep>.html` (3D + panels, gain row), `errors.json` (position, rotation, cursor lag, error by gain tercile) |
| `sysid/multi-fast/scripts/sysid/rollout_fit.py --real-dir` | the fitted plant against the recording | per-trajectory HTML, the fit's summary YAML |
| `sysid/delta_sweep.py --compare`, `joint_id.py --compare` | the sim and real probe runs | tables: travel vs amplitude, per-joint inertia and friction |
| `sysid/tune.py` | live, while sweeping knobs | per-step response ratios |
| `sysid/multi-fast/scripts/utils/compare_real_sim.py` | dataset distributions, not trajectories | workspace and action histograms |

## Finding and repeating runs

| script | does |
|---|---|
| `python -m runs list [--kind K] [--dataset D] [--since DATE] [--status S]` | one line per run under `~/franka_data/<kind>/<dataset>/<ts>-<label>/`, newest first (`runs/README.md`) |
| `python -m runs show <run folder>` | the run's manifest: command, commit, config hashes, inputs, nested runs |
| `python -m runs rerun <run folder> [--yes]` | repeat a run into a new dated folder, listing what changed since first; always asks for a run that moves the arm |
| `python -m runs migrate [--confirm]` | move folders from the old layout into the new one (dry run without `--confirm`) |

## Training, baselines and clusters

| script | does |
|---|---|
| `policy/training/train.sh <repo_id> <policy_repo> <bs> <steps> <policy_type> <resume> <config>` | train a policy with wandb logging and upload to the Hub |
| `policy/training/lerobot_train_recipe.py <lerobot-train flags>` | `lerobot-train` for the diffusion base policy on the recipe SAIL and B-Spline share (`policy/diffusion_recipe.py`); robot state becomes EE pose plus gripper through a saved preprocessor step (`ee_state.JointStateToEEPose`), so rollouts convert the same way |
| `policy/train_pipeline.py start <policy/pipelines/*.yaml>` | convert a recording and train all three policies on one shared recipe, detached, into one run directory; `status`, `summary`, `stop`, `retry <stage>`; `--retrain <stage>` |
| `python -m policy.sail_bridge.train`, `python -m policy.bspline_bridge.train` | train a baseline on its HDF5 in its own venv |
| `policy/setup_baseline_envs.sh` | build `.venv-sail` and `.venv-bspline`, the baselines' own interpreters |
| `policy/tillicum/send_datasets.sh <user> <task_* folder>` | send one task to Tillicum's scrubbed space: `sail.hdf5`, `bspline.hdf5`, the filtered recording and the diffusion job's code, on one password and Duo |
| `policy/tillicum/fetch_policies.sh <user> <repo_id>` | bring the trained ZAP base, SAIL and B-Spline policies and logs back; prints the newest checkpoint of each |
| `policy/check_policy_server.py <sail\|bspline>` | handshake and one synthetic inference against a running policy server: the preflight for a new checkpoint |
| `policy/check_rtc_sampler.py --ckpt <pretrained_model> --dataset <run>/dataset` | a diffusion base's real-time-chunking sampler on its real checkpoint without the arm: parity with the stock sampler, whether guidance (`--rtc-beta`) pulls a chunk toward the previous one, and the timing that sets `--rtc-delay` |

## Converting and checking files

| script | does |
|---|---|
| `sysid/lerobot_to_hdf5.py <dataset>` | LeRobot EE_POS recording to an episode file for the fit; per-step gains carried when they moved |
| `policy/prepare_baseline_datasets.py` | one EE_POS recording to the sysid, SAIL and B-Spline files |
| `rollouts/results_json_to_hdf5.py <run dirs>` | legacy `results.json` runs to `episodes.hdf5` / `sim_replay.hdf5` |
| `operate/filter_noop_actions.py --source-repo-id <dataset> --target-repo-id <id>` | a recording minus its no-op frames, as a new dataset; `ee_pose` drops frames whose target did not move, `delta` frames whose delta is under threshold; `--dry-run` first |
| `sysid/merge_episodes.py <out> <files...>` | join episode files into one fit dataset, with `--prefix`, `--rename`, `--validate` |
| `sysid/multi-fast/utils/sysid/episode_hdf5.py <file>` | describe and validate any episode file |
| `python -m viz coverage <file.hdf5>` | coverage figure for one episode file: every EE path and orientation overlaid, each joint's span against the FR3 range, and joint angles over time |
| `sysid/excite_panda.py --verify <run>` | an excitation run's two files agree and its gains resolve |

## Off-hardware checks

| script | exercises |
|---|---|
| `tests/run_all.py [--layer <name>] [--list] [-v]` | every check below and the rest of `tests/*_tests/`, each as its own process; a check with a missing need is skipped with the reason |
| `tests/rollouts_tests/check_real_reach_offline.py -n N --out <dir>` | the reach rollout against a fake arm; writes an `episodes.hdf5` the sim replay accepts |
| `tests/viz_tests/check_reach_compare_offline.py <run>` | the comparison and figure on a synthesised sim episode |
| `tests/rollouts_tests/check_baseline_rollout_offline.py` | both baseline loops against fake servers |
| `tests/rollouts_tests/check_libero_sim_rollout.py --task <T>` | the sim rollout's absolute-pose executor, by replaying recorded demos through it (needs mujoco, no policy) |
| `tests/rollouts_tests/check_residual_executor_offline.py` | `run_residual.py`'s EE_POS-base executor against `reach_residual.py`'s own functions and a fake arm: chunk-relative targets, FAST's composition, one-step deltas, the delta-checkpoint refusal, `--rtc`'s timing |
| `tests/repo_tests/check_doc_refs.py` | every relative link and `file.py#L<n>` line link in every tracked `.md` outside `docs/plans`, `docs/maps` and the submodules still lands on its target; exits 77 (skipped, with the reason) when only links into undownloaded submodules remain unchecked |
| `sysid/excite_panda.py --selftest`, `--dry-run` | the excitation generators and the whole write path |
| `sysid/multi-fast/scripts/sysid/test_plant_fit.py <combined ee_pose dir>` | the fit, the loader, variable-impedance replay |
| `sysid/multi-fast/scripts/sysid/check_fastpath.py` | the fit's step fast path is bit-identical |
| `tests/control_tests/check_osc_parity.py`, `check_osc_e2e.py` | the ported controller against robosuite's |
| `tests/control_tests/test_osc_stack.py`, `test_spacemouse_action.py`, `test_grippers.py` | the control stack against robosuite |

## Three usual chains

Sysid (does the plant match, with or without gain actions):
```
python sysid/excite_panda.py --gain-amp 0.3 --tag panda_excite_gain --yes
cd sysid/multi-fast && .venv/bin/python scripts/sysid/rollout_fit.py logs/sysid_fit/<fit> \
    --real-dir <sysid run>/ee_pose --out <sysid run>/sim
```

Reach task, goal replay (is the arm's response the sim's):
```
python rollouts/real_reach_rollout.py --episodes 5
cd sysid/multi-fast && .venv/bin/python scripts/reach/replay_goals_in_sim.py ~/franka_data/rollouts/<rig>/<ts>-real_reach --episode 0 --plant sysid_2026_09_12
# episode_ep000.html + errors.json are rendered at the end; python -m viz episode <run> re-renders
```

Reach task, policy twin (would the residual have done the same in sim):
```
python rollouts/residual/run_residual.py --residual-policy ft_policy_400000_steps.zip --seed 42 --policy both --num-episodes 3
cd sysid/multi-fast && .venv/bin/python scripts/reach/rerun_policy_in_sim.py ~/franka_data/rollouts/<rig>/<ts>-reach_residual
# episode_*.html + errors.json are rendered at the end
```
