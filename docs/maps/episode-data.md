# Map: the data episode pages and summaries read — what each rollout path writes

Checked against: `85b9098` (origin/main, 2026-12-19). Covers: `EPISODE_HDF5.md`; `runs/` (`README.md`, `layout.py`, `manifest.py`, `run.py` function list); the writers `rollouts/real_reach_rollout.py`, `real_trajectory_rollout.py`, `residual/{run_residual,reach_residual,run_reach}.py`, `baselines/{run_record,force_log,rollout_common}.py`, `libero_sim/{rollout,evaluate,import_eval_distill}.py` (grep and the parts quoted); `sysid/multi-fast` at its pin `ea594f2`, read from a scratch clone of `github.com/ecai-uw/multi-fast` (the submodule is empty in this worktree); `rollouts/baselines/ROLLOUT.md` ("Where a run goes").

## The answer to "do sim and real already share a layout?"

Partly, and only for the reach task. There are three on-disk shapes for one rollout, and a rollout path writes one of them:

```
A. episode HDF5 run       <data>/rollouts/<rig>/<ts>-<label>/
                            manifest.json (no summary, no run.method)
                            episodes.hdf5      real, base frame, one group per episode
                            sim_replay.hdf5    sim, same layout, same episode names
                            episode_NNN.html   (reach_residual: episode_NNN_<variant>.html)
B. RunRecord run          <data>/rollouts/<train-dataset>/<ts>-<method>/
                            manifest.json (schema 2 + run/policy/parameters/environment/summary)
                            episodes.jsonl     one line per episode: verdict, wall_time_s, steps, ee_force_n ...
                            force_profiles.npz per-step force
                            dataset/           LeRobotDataset (real only; parquet + videos)
                            videos/*.mp4
                            chunks.npz         plans per episode (real SAIL / B-Spline only)
                            episode_NNN.html   (real; see below)
C. sim LIBERO run         same B folder, but only manifest, episodes.jsonl, force_profiles.npz, videos/
```

Per-step arm data is on disk for A (HDF5) and for real B (the LeRobot parquet: `observation.state` joints, `action` rows `[x y z qx qy qz qw gripper kp kd]`, read by `rollout_viz.py:71-100`). It is not on disk for C, and for a real residual (`run_residual`, method `multifast`) the richer per-step record (base and total chunk forecasts, gains) lives only in the in-memory `EpisodeRecorder` and ends up inside the HTML (`run_residual.py:1294`, `:1354`). `rollouts/residual/run_residual.py:1354` writes `episode_NNN.html` into the run folder, plus `*_policy_pcd.npz` and `*_latency.html` on request.

## Who writes what

| Path | Entry | Run folder | Files |
|---|---|---|---|
| Analytic reach base, real | `rollouts/real_reach_rollout.py` | A, `<rig>/<ts>-real_reach` (`:123-130`) | `episodes.hdf5` (`:98-106`), `episode_NNN.html` via `viz.plot_episodes.save_run_html` (`:153`) |
| Recorded dataset replayed, real | `rollouts/real_trajectory_rollout.py` | A, `<repo__id>/<ts>-real_traj_<source>` (`:43`) | `episodes.hdf5` |
| FAST residual on reach base, real | `run_residual.py --residual-policy x.zip` -> `reach_residual.run` | A, `<rig>/<ts>-reach_residual` (`reach_residual.py:14-15`) | `episodes.hdf5` (variants as separate groups), `episode_NNN_<variant>.html` via `residual_viz` (`:336`) |
| Reach sim replay | `sysid/multi-fast/scripts/reach/replay_goals_in_sim.py`, `rerun_policy_in_sim.py` | the same A folder | `sim_replay.hdf5`, then the render below |
| Real base dp and base+ZAP residual (point cloud `best.pt`) | `rollouts/residual/run_residual.py` | B, method `multifast` (`run_residual.py:1255-1282`) | `episodes.jsonl`, `force_profiles.npz`, `joint_saturation.npz` (`:988-992`), `dataset/`, `videos/`, `episode_NNN.html`; `policy.residual_enabled` tells base-only from residual (`:922`) |
| Real SAIL / B-Spline | `rollouts/baselines/{sail,bspline}_rollout.py` | B, methods `sail`, `bspline` | the B set plus `chunks.npz`; the page is rendered at run end by `viz.rollout_viz.render_after_run` |
| Sim LIBERO SAIL / B-Spline / dp | `rollouts/libero_sim/rollout.py` (loop run by `evaluate.py` per task; sweep id via `--sweep-id`) | C, `run.sweep` set (`rollout.py:605`) | `manifest.json`, `episodes.jsonl` (`SimEpisode`, `wall_time_s` is simulated seconds), `force_profiles.npz`, `videos/` |
| Sim LIBERO ZAP / pi05 | multi-fast's `eval_distill.py`, filed afterwards by `rollouts/libero_sim/import_eval_distill.py` | C, method `multifast` or `dp` | same as C, built from `comparison.json` (import, so no videos or force unless the JSON has them: not checked) |

## The episode HDF5 layout (reach)

Full text in `EPISODE_HDF5.md`. What a page needs: root `data/<episode>/` with `action`, `qpos`, `qvel`, `eef_pos`, `eef_quat` (xyzw), `eef_goal_pos`, `eef_goal_quat`, optional `kp`, `kd`, `gain_action`, `ee_force`, `cursor`, `t_sim`, `fault_count`, and a `curve/` group; attrs `fps`, `frame` (`base` or `base_sim`), `ee_convention`, `action_space`, `obs_timing` (`pre_action` or `post_period`, rows shifted by one between the two), `arm`, `success`. Real and sim files use the same names and shapes by design (`EPISODE_HDF5.md:3-6`), `source` attr says `arm`/`dataset`/`sim`, and `plot_episodes.load_sim_run` pairs them by episode name. The reader and writer is `utils/sysid/episode_hdf5.py` in the multi-fast submodule (numpy + h5py only), reached via `sysid.multifast.add_to_path()` (`sysid/multifast.py:11-29`). Constants: `REAL_FILE = "episodes.hdf5"`, `SIM_FILE = "sim_replay.hdf5"` (`episode_hdf5.py:35-36`). `read_episodes(path)` returns `(name, arrays, attrs, curve)`.

This layout is the closest thing to a shared episode format, but it is reach-task specific in two ways: `action` is 7-wide EE pose with `cursor`/`curve` fields, and nothing in a LIBERO run (C) or a point-cloud residual run (B) is in it.

## runs/ API a summary would read

(`runs/README.md`, `runs/layout.py`, `runs/manifest.py`)

- Path: `<data root>/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/`, always 3 levels under the root (`layout.py:1-8`). `runs.data_root()` (`layout.py:12`: override > `$FRANKA_DATA_ROOT` > `config/paths.yaml`), `runs.dataset_segment(id)` (`:33`, `org/name` -> `org__name`), `layout.newest_folder`. Kinds: `recordings, training, rollouts, sysid, eval, calibration` (`:10`). A run's subfolders (`dataset/`, stages) are not runs.
- `runs.read_manifest(path)` reads schema 1 or 2 and fills common fields (`manifest.py:60-92`): `status` (`running|done|failed|interrupted`; schema 1's `completed` -> `done`), `reason`, `created_at`, `updated_at`, `finished_at`, `git`, `machine`, `kind`, `label`, `run_id`, `dataset`. For schema 1 rollouts it also invents `kind = rollouts`, `label = run.method`.
- Common fields every schema 2 manifest has: `command{argv, cwd, entry, output_args, ...}`, `git{commit, branch, dirty ...}`, `config{path -> sha256}`, `inputs{datasets, checkpoints, files}`, `machine`, `moves_arm`, optional `parent`, `rerun_of`, `migrated` (`runs/README.md`).
- Rollout-only sections come from `RunRecord.write` (`run_record.py:217-234`): `run{method, sweep}`, `train_dataset`, `policy`, `parameters`, `environment`, `outputs`, `summary{episodes, successes, success_rate, verdicts, mean/median/min/max_time_to_success_s, total_*, aborted_episodes, ee_force_n}` (`:189-214`). Methods: `sail, bspline, multifast, pi05, dp` (`:51`).
- A summary can already list: `python -m runs list --kind rollouts` (`runs/cmd_list.py`). Listing in code is `glob("*/*/manifest.json")` under `<root>/rollouts` as every viz tool does today; there is no `runs.iter_runs` function in the package (`runs/__init__.py` re-exports not read in full; `grep` of `viz/` shows none used).
- Eval outputs are runs too: `runs.new_run("eval", dataset, label, ...)` / `attach_run(path, "eval", ...)` with `inputs=[(role, path)]` (`viz/_eval_out.py:20-32`, `runs/run.py:220, 274`).
- Not in the manifest: whether a run is sim or real. Today the tools infer it: `environment.physical_arm` present means real (`rollout_viz.py:149-151`); `environment.suite`/`task` present means LIBERO (`rollout_report.py` `suite_of :949`, `is_real :137`). Reach (A) manifests carry neither.

## The known gap: the multi-fast sim replays skip the comparison

Confirmed, with the exact lines, at multi-fast pin `ea594f2` (the commit this repo's gitlink names, `git ls-tree origin/main sysid/multi-fast`):

```
replay_goals_in_sim.py:505  episode_hdf5.plot_with_workstation(real["path"], dest)
rerun_policy_in_sim.py:350  episode_hdf5.plot_with_workstation(real_path, dest)
          -> utils/sysid/episode_hdf5.py:386-407 plot_with_workstation
               ws     = abspath(workstation or dirname(__file__)/../../..)   # :394
               python = ws/.venv/bin/python                                  # :396
               script = ws/scripts/plot_episodes.py                          # :397
               if python or script is missing: print "plot skipped ... run: <cmd>"; return 1   # :398-400
```

- `dirname(__file__)` is `<repo>/sysid/multi-fast/utils/sysid`. Three `..` give `<repo>/sysid`, not the repo root. There `.venv/bin/python` does not exist (the venv is `<repo>/.venv`, `CLAUDE.md` "Package layout") and `scripts/plot_episodes.py` does not exist (it is `viz/plot_episodes.py` here). So the check at `:398` fails, the function prints "plot skipped" with the command and returns 1. Both callers ignore the return value (`:505`, `:350`), so the skip is silent apart from that one printed line.
- Two things are wrong, not one: the number of `..` (3 should be 4: `utils/sysid` -> `utils` -> `multi-fast` -> `sysid` -> repo root) and the script path (`scripts/plot_episodes.py` should be `viz/plot_episodes.py`). Fixing only the `..` count leaves `script` pointing at a missing file. The docstrings in `replay_goals_in_sim.py:51`, `rerun_policy_in_sim.py:19-21,299` and `utils/sysid/gains.py:4` also say `scripts/plot_episodes.py`.
- The CLI it builds is `[python, script, real_path, "--sim", sim_path]`; `viz/plot_episodes.py` takes `run` and `--sim` (`plot_episodes.py:907, 913`), so the call shape still fits.
- Both callers pass no `workstation=` argument, so no repo-side change can reach it. There is no environment-variable override. Fix lives entirely in the submodule: a few lines in `episode_hdf5.py` plus doc strings, then a gitlink bump in this repo. The alternative that avoids a path guess is to make the function import `viz.plot_episodes` by repo root found from `sysid.multifast` (not possible from the submodule's own venv, which lacks `franka_config`; that is why it is a subprocess, `episode_hdf5.py:387-391`).
- The directory-layout plan recorded this and the user shipped it unfixed (`docs/plans/directory-layout/COMPLETION.md:74`, `PLAN.md:390`). It cannot be exercised on this machine: no h5py, no `.venv`. I did not run it.
- Consequence for a shared library: the same gain table and `errors.json` the sim replays should produce are `plot_episodes.save_run_html(..., sim_dir=, errors_path=)` (`plot_episodes.py:872`), which can be driven from the workstation venv by hand (`python viz/plot_episodes.py <run>`) today.

## Not checked

The actual multi-fast working copy used for replays (read a scratch clone at the pin, not the submodule in this tree); contents of `real_reach_rollout.py` and `reach_residual.py` bodies (only their docstrings, grep results and the lines quoted); whether `real_trajectory_rollout.py`'s `run.update(stopped=...)` is the only manifest write; `import_eval_distill.py` body; the contents of any real `~/franka_data` run folder (none on this machine); `runs/__init__.py` exports; whether any real run has `chunks.npz` older than a schema change; `rollouts/residual/run_reach.py` output layout beyond the lines grepped.
