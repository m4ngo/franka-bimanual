# Map: where every entry point writes output, and what provenance it records

> **Superseded in part (noted 2026-12-19, plan standard-viz):** checked against `a31905e`, before the run-manifests merge (`85b9098`). Output paths and manifest schema here are the old ones (schema 1, per-writer literals); `runs/README.md` is current. For what the viz tools read and the per-path file lists, use `docs/maps/viz.md` and `docs/maps/episode-data.md`. Not re-verified.


Checked against: `a31905e` (origin/main, 2026-12-19, after the directory-layout move). Covers: `operate/`, `policy/` (not the `sail/` and `bspline_policy/` submodules), `rollouts/`, `sysid/*.py` (not `sysid/multi-fast/`), `viz/`, `calibration/`, `config/franka_config/`, `robot/.../lerobot_source.py`, and `~/franka_data` on this machine.

The older maps in this folder name the pre-move layout (`scripts/`, `baselines/`) and were checked at `37f9fb0`. Use them for import and install coupling only; use this one for output paths.

## The one idea

There is no shared output-path helper and no data root in `config/`. Each writer builds its own path from a literal. Only one family (rollouts) writes a real manifest. The rest write a log, an HDF5, or nothing.

```
user runs an entry point
   -> entry point picks a root (hardcoded literal or CLI flag)
   -> adds a name: timestamp / dataset id / user-supplied dir
   -> writes data
   -> maybe writes a record (manifest.json | run.json | pipeline.json | HDF5 attrs | none)
```

## Roots and name styles on disk and in code

Three timestamp formats are in use: `%Y%m%d_%H%M%S` (most), `%Y%m%d` (package_real_eval), and ISO-8601 inside files. Name order differs: `<ts>-<method>` (rollouts, pipeline), `<ts>_<tag>` (sysid), `<which>_<source>_<ts>` (real_trajectory), `<ts>` alone (real_reach).

The data root `~/franka_data` is a literal `Path.home() / "franka_data"` in code, repeated in at least these places: `rollouts/baselines/run_record.py:41` (`DEFAULT_ROOT`, outputs), `policy/train_pipeline.py:72` (pipeline), `policy/train_common.py:15` (policies), `viz/package_real_eval.py:48` (analysis), `rollouts/real_reach_rollout.py:142`, `rollouts/real_trajectory_rollout.py:172`, `rollouts/residual/run_residual.py:1135`, `robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/lerobot_source.py:23` (dataset search), `tests/check_libero_sim_rollout.py:43`. `grep -rniE "data_root|franka_data" config/` finds nothing, so `config/` has no data-root setting. `fc.repo_root()` exists (`real_reach_rollout.py:79`) but nothing like `fc.data_root()`.

`sysid/*.py` uses a different root: `~/sysid/outputs` (`sysid/run_sysid.py:1035`, `OUT_ROOT` in `delta_sweep.py:42`, `identify_bias.py:62`, `identify_payload.py:42`, `joint_id.py:60`, default of `lerobot_to_hdf5.py:348`). That folder does not exist on this machine.

## Per area

### Recordings (`operate/`)
- `record_data.sh`, `ee_record_data.sh`, `rollout_policy.sh`: pass `$4` straight to `lerobot-record --dataset.root` (`record_data.sh:31`). The user names the folder; no date, no manifest. The `lerobot-record` CLI itself is not in this repo.
- `record_data_homed.sh`, `single_arm_record_data_homed.sh`, `single_arm_rollout_policy_homed.sh`: pass `$4` as `--output-dir` to `lerobot_record_homed*.py`, which calls `LeRobotDataset.create(repo_id, root=args.output_dir)` (`lerobot_record_homed_single_arm.py:182-194`). Same: user-named, no manifest.
- `replay.sh`, `single_arm_replay.sh`: write nothing (replay reads `--dataset.repo_id`).
- `rollouts/replay_dataset.py`: `--output-dir` required (`:215`), no date, no manifest.
- `operate/filter_noop_actions.py`: target is a repo id / path the user gives.
- `operate/strip_depth.py`: `--new-root`, else `$HF_LEROBOT_HOME/<new_repo_id>` (`:17`).
- Dataset lookup, used by every converter: `resolve_root()` tries the given path, then `~/franka_data/<spec>`, `~/.cache/huggingface/lerobot/<spec>`, and the same with only the last path segment (`lerobot_source.py:23-37`). So a recording's folder name need not equal its repo id.
- LeRobot's own `meta/info.json` does not record a repo id (`policy/common.py:224-228`, `run_record.py` docstring).

### Policy training (`policy/`)
- `train_pipeline.py start <yaml>`: `<root>/<safe dataset id>/<YYYYmmdd_HHMMSS>-<name>/` (`:551`); `root` is the yaml key, default `~/franka_data/pipeline` (`:72`; yaml `root:` in `policy/pipelines/libero-90-9.yaml:12`). Fails if the dir exists (`mkdir(exist_ok=False)`, `:570`). Contents are in the next section. Reuse of earlier stages scans sibling runs by `pipeline.json` fields (`find_earlier`).
- `sail_bridge/train.py` and `bspline_bridge/train.py` alone: `policies_dir(source_repo_id, --output-dir)` = `~/franka_data/policies/<safe dataset id>` (`train_common.py:15,23-31`). SAIL then writes `<name>/<ts>/models/` (SAIL's own timestamp, upstream code); B-Spline names its own `<output>/<name>/<%Y%m%d_%H%M%S>` (`bspline_bridge/train.py:247`). SAIL also writes `<output-dir>/<name>-config.json` beside (`sail_bridge/train.py:310`).
- `policy/training/*.sh` (`train.sh:18`, `train_diffusion.sh:24`, `train_diffusion_chunkrel.sh:23`, `train_act.sh:18`): `--output_dir="../franka_data/policy/train/<type>_<repo_id>"`. Relative to the caller's cwd, and `policy/train` is a different name from `policies`. No date, so a re-run collides.
- `policy/cluster/*.sh`: `/gpfs/projects/$HYAK_PROJECT/.../franka_data/policy/train/act_$2`. Cluster paths; out of scope for a local manifest.
- `policy/tillicum/*`: the cluster mirrors `~/franka_data/{baseline_prep,policies}` under `$CLUSTER_HOME` (`train_diffusion.slurm:29`, `submit_libero_train.sh:52`). `fetch_policies.sh` -> `sync.sh fetch` rsyncs `policies/<repo_id>/` back (`sync.sh:87`). `send_datasets.sh` pushes `baseline_prep/...`. Run names on the cluster are made on the cluster.
- `prepare_baseline_datasets.py --out-dir` (required): `<out-dir>/{sysid,sail,bspline}.hdf5` (`:49-64`). Docs use `~/franka_data/baseline_prep/<name>`; `libero_sim/dataset.py` `--out-dir` is `baseline_prep/<suite>/task_<i>/`.
- Diffusion base policy: written by `lerobot-train` (via `lerobot_train_recipe.py`) under the pipeline run's `diffusion/`, or, from Tillicum, `policies/<repo>/diffusion/<run>/` (`train_diffusion.slurm:29`).
- `rollouts/libero_sim/train.py`: `policies_dir(id)/<backend>`, and `mark_finished` writes a small json marker (`train.py:99-112`).

### Rollouts (`rollouts/`)
- `baselines/{sail,bspline}_rollout.py`, `residual/run_residual.py`, `libero_sim/rollout.py`, `libero_sim/import_eval_distill.py`: all go through `run_record.RunDir`. Path is `<root>/<safe train-dataset id>/<YYYYmmdd_HHMMSS>-<method>/` (`run_record.py:240-270`). `METHODS = sail, bspline, multifast, pi05, dp` (`:51`). Root: `--outputs-root` / `--output-root`, else `DEFAULT_ROOT` (`rollout_common.py:1042`, `run_residual.py:1239`, `libero_sim/rollout.py:576`). Same-second collisions retry for up to 30 s (`:259-270`).
- `libero_sim/evaluate.py`: a sweep id `sweep_<ts>` (`:124`) is stamped into each run's manifest `run.sweep`; logs go to `<prep>/rollout_logs` (`:119`).
- `real_reach_rollout.py`: `<out>/<%Y%m%d_%H%M%S>/episodes.hdf5` (`:176`; default `~/franka_data/real_reach`, `:142`).
- `real_trajectory_rollout.py`: `<out>/<repo with / -> __>/<ep###|all>_<source>_<ts>/episodes.hdf5` (`:221`; default `~/franka_data/real_traj`, `:172`).
- `residual/reach_residual.py`: `<out>/<ts>/` (`:301`); default `~/franka_data/reach_residual` (`run_residual.py:1135`, the `reach` subcommand).
- Observation dumps: `<--dump-obs-dir>/<ts>` (`run_residual.py:1220`, `run_reach.py:812`, `run_residual_openpi.py:184`).
- `results_json_to_hdf5.py`: converts in place under an existing run folder.

### Sysid (`sysid/*.py`; `sysid/multi-fast/` not read)
- `run_sysid.py`, `excite_panda.py`: `<--out-root, default ~/sysid/outputs>/<%Y%m%d_%H%M%S>_<tag>/run.json` (`run_sysid.py:1116`, `excite_panda.py:1001`), written before the arm moves (`_write_run_json`, `run_sysid.py:984`).
- `delta_sweep.py`, `joint_id.py`, `identify_bias.py`, `identify_payload.py`: `OUT_ROOT/<ts>_<kind>_<backend>/` or `--out` (`delta_sweep.py:541`, `joint_id.py:668`). Each writes its own json.
- `lerobot_to_hdf5.py`: `~/sysid/outputs/<recording name>/ee_pose/<name>.hdf5` (`:348`), no timestamp.
- `merge_episodes.py`, `tune.py`: output is a path argument (not traced further).
- Tracked in git: `sysid/outputs/20260716_211100_sim_rotation_only/run.json`, an old run committed into the repo, contrary to "data never lives in the repo".
- `sysid/SYSID.md:45` says everything writes to `~/sysid/outputs`, not `~/franka_data`.
- The fit side (`fit_sim_controller`, `logs/sysid_fit/<fit>` in `SYSID.md:208`) lives in the submodule. Not checked.

### Viz and packaging (`viz/`, `calibration/`)
- `package_real_eval.py <repo_id>`: `~/franka_data/analysis/<name>_real_eval_<YYYYmmdd>/` plus a zip (`:48,331`). It deletes an existing folder of the same name (`shutil.rmtree`, `:334`), so two runs on one day overwrite. It copies each chosen run's `manifest.json` and `episodes.jsonl` into `stats/<label>/` (`:343-347`) and writes `stats/runs.json`.
- `compare_residual_rollouts.py`, `compare_real_libero_demos.py`: `~/franka_data/analysis/<dataset>_rollouts/` and `..._vs_<sim task>/` (`compare_residual_rollouts.py:574`, `compare_real_libero_demos.py:531`). No timestamp, no manifest.
- `rollout_viz.py` (per-episode html) writes into the run folder; `rollout_report.py --out-dir`; `plot_episodes.py` writes next to the run or `--out`; `sysid_aggregate.py` into `<run_dir>`. Not traced in more detail.
- `calibration/check_camera_calibration.py`: `~/franka_data/calib_check/<ts>_<cams>.html` (`:119`); `capture_framos.py`: `~/franka_data/demo_images` (`:34`).

## Existing provenance records

| Record | Written by | Where | Fields | Read by |
|---|---|---|---|---|
| `manifest.json` (schema 1) | `RunRecord.write`, rewritten after each episode (`run_record.py:369-395`) | rollout run dir | `run{run_id,method,sweep,status,reason,started_at,updated_at,duration_s}`, `train_dataset`, `policy`, `parameters`, `environment{git{commit,branch,dirty,dirty_files},machine{host,user,python,executable,cwd,argv},rig,torque,tuning,...}`, `outputs`, `summary` | `viz/rollout_summary.py:36,53` (`rglob`), `package_real_eval.py:81` (`glob("*/manifest.json")`, one level), `rollout_report.py:116`, `rollout_viz.py:69,147`, `collect_rollout_report.sh:31`, `compare_residual_rollouts.py:74` (glob `*-multifast`), `libero_sim/evaluate.py`, `import_eval_distill.py` |
| `episodes.jsonl` | `RunRecord.add_episode` | rollout run dir | one row per episode | the same viewers, `package_real_eval` copies it |
| `pipeline.json` | `train_pipeline.write_state` | pipeline run dir | `dataset`, `dataset_root`, `name`, `parallel`, `created`, `recipe` fingerprint, `runner{pid,...}`, `stages.<s>{state,pid,started,ended,rc,wandb,log,attempts,error,from_run,...}` (`:573-587`) | `status`, `summary`, `retry`, `stop`, and `find_earlier` for reuse |
| `config.yaml` | `shutil.copy` of the user's yaml (`train_pipeline.py:572`) | pipeline run dir | the yaml as given (not the resolved defaults) | `cmd_run` re-reads it |
| `run.json` | `_write_run_json` (`run_sysid.py:984`) | sysid run dir | `status, timestamp, hostname, argv, args, traj_file, traj_file_sha256, episodes, derived_gains, constants` | sysid fit tools (not traced) |
| HDF5 `meta` attr | `episode_hdf5.write_episodes(root_attrs={"meta": ...})` (`real_reach_rollout.py:105`) | `episodes.hdf5` | `run_metadata`: `timestamp, arm, seed, fps, command` (= `" ".join(sys.argv)`), `git{franka_ws, multi_fast}` (SHAs only, no dirty flag), `osc`, `tuning`, `limits`, `delta`, workspace bounds (`:73-92`) | `viz/plot_episodes.py`, `EPISODE_HDF5.md` |
| HDF5 root attrs from converters | `policy/common.py:179-183` | `sail.hdf5`, `bspline.hdf5`, `sysid.hdf5` | `source_dataset` (resolved path), `source_repo_id`, `converter`, `converted_at` | `read_source_repo_id` (`run_record.py:114`) in the policy servers, `libero_sim/train.py`, `dataset.py` |
| sysid HDF5 attrs | `lerobot_to_hdf5.py:313-319` | `ee_pose` hdf5 | `source_dataset, robot_type, arm, fps, converter, created` | multi-fast fit (not read) |
| Policy server `meta` handshake | ZMQ reply to `{"meta": True}` (`sail_bridge/policy_server.py:282`, `bspline_bridge/policy_server.py:186`, `dp_bridge/policy_server.py:146`) | live, then stored in `manifest.policy.server` | capabilities plus `train_dataset` from the training hdf5's `source_repo_id`; the dp server falls back to `repo_id` (`:102`) | `rollout_common.resolve_train_dataset` |
| Training marker | `libero_sim/train.py:99-112` | policies dir | `steps, backend, dataset, checkpoint, recipe, finished_at` | `libero_sim/train.py` (skip finished) |
| Checkpoint identity | `run_record.file_provenance` (`:68-82`) | in `manifest.policy.checkpoint` | path, sha256, size, mtime | humans, `package_real_eval.checkpoints` |

Gaps in the existing records, shown above: no record lists which `config/*.yaml` files, or their hashes, were in force. The manifest does store the resolved `torque:` and `tuning:` values (`rollout_common.py:902-942`) but not the other config files. Recordings, pipelines (except the copied yaml and recipe fingerprint), sysid fits and analysis packages have no git commit. `real_reach` meta stores SHAs without a dirty flag.

## Readers that depend on the current paths

- `viz/rollout_summary.py`: `DEFAULT_ROOT` (`:30,210`), then `rglob("manifest.json")` and groups by `run.parent.relative_to(root)` (`:53-56`), so it needs `<root>/<task>/<run>/manifest.json` at any depth. A prefix argument is a path under the root (`:4-12`).
- `viz/package_real_eval.py`: `DEFAULT_ROOT / repo_id` then `glob("*/manifest.json")`, exactly one level (`:81,301`). Order and `--since` use the run folder name as a time sort key (`:81-84`, comment "run ids sort by time"), so the leading-timestamp name matters. `condition()` reads `manifest.run.method`, `parameters.speed_up_times`, `policy.residual_enabled`.
- `viz/rollout_report.py`, `rollout_viz.py`, `collect_rollout_report.sh`: `DEFAULT_ROOT` and `rglob`.
- `viz/compare_residual_rollouts.py:74`: `glob(<outputs_root>/*-multifast/manifest.json)`, so it assumes the `-multifast` suffix and a flat folder under `outputs/<repo>` (`:572`).
- `libero_sim/evaluate.py` and `train.py`: import `DEFAULT_ROOT`, `read_source_repo_id`; `evaluate` and `rollout_summary --sweep` find runs by `manifest.run.sweep`.
- `train_pipeline.py find_earlier`: scans `<root>/<dataset>/*` for `pipeline.json` and reuses stage directories by path. `link_stage` symlinks into `<earlier run>/<stage>`. Moving or renaming a pipeline run breaks the symlinks of later runs that reused it.
- `tillicum/sync.sh` and `fetch_policies.sh`: hardcode `~/franka_data/policies/<repo_id>/` and `baseline_prep/`; the slurm scripts hardcode the cluster mirror.
- Docs naming these paths: `rollouts/baselines/ROLLOUT.md:146-170`, `CLAUDE.md` (the "A rollout is one directory" paragraph), `TRAIN_AND_EVAL.md`, `policy/README.md`, `EPISODE_HDF5.md`, `sysid/SYSID.md`. `tests/check_layout.py:106` whitelists `franka_data/` as an external path, and `tests/check_doc_refs.py` checks doc references.

## On disk today (`~/franka_data`, three levels)

```
~/franka_data/
  outputs/HuskyMango/filter-10-29-basket/
      20261031_160628-multifast/   dataset/ episodes.jsonl manifest.json
      20261031_161804-multifast/   same
      20261031_162251-multifast/   same
  sysid/uncouple_sysid_20261130.zip
```
Not on this machine: `pipeline/`, `policies/`, `baseline_prep/`, `analysis/`, `real_reach/`, `real_traj/`, `reach_residual/`, `calib_check/`, `~/sysid/outputs`, `~/franka_ws`, `~/.cache/huggingface/lerobot`. Everything about those layouts above comes from code and docs, not from files.

## Things that are wrong or inconsistent

- `policy/training/*.sh` write to `../franka_data/policy/train/...` (relative path, `policy` not `policies`). Every other trainer uses `~/franka_data/policies/<dataset>/<method>/`. `CLAUDE.md` says the base lives under `~/franka_data/policies/<train-dataset>/<method>/<run>/`. These scripts contradict it.
- `package_real_eval` rmtrees an existing same-day folder (`:334`); `compare_*` overwrite with no date at all.
- `sysid/outputs/...run.json` is tracked in git; docs say data never goes in the repo.
- `sysid/*` and the rest of the stack use two roots (`~/sysid` and `~/franka_data`).

## Not checked

- `sysid/multi-fast/` (submodule, empty in this worktree), `policy/sail/`, `policy/bspline_policy/` (same).
- `lerobot-record`, `lerobot-train`, `lerobot-teleoperate` internals: where they would write if not given a root.
- `sysid/tune.py` and `merge_episodes.py` output paths; `sysid/specs`; `sysid/outputs` contents beyond one `run.json`'s keys.
- `viz/plot_episodes.py`, `residual_viz.py`, `visualize_episode.*`, `stitch_videos.py` output placement in detail.
- `rollouts/openpi_client_franka.py`, `rollouts/libero_sim/{collect_pi05,pi05,import_eval_distill}.py` beyond the grep hits; `tests/` writers.
- `Dockerfile` / container paths and `policy/cluster/*` beyond the grep lines cited.
- Whether `train_pipeline.py`'s `child_env` or `convert_cmd` forward any provenance to children.
