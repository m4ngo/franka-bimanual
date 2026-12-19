---
slug: run-manifests
status: verifying
created: 2026-12-19
---

# Dated, reproducible output folders

**Idea:** `IDEA.md` — what this is for and why, in plain language. Read it first; it is
the north star this plan serves. Goal and Constraints live there, not here, so they don't
get buried as this file grows.

## Open Questions

Ordered by leverage; discussed one at a time. A settled question moves to the Decision
Log and is deleted from here.

## Watch List

Things noticed that need looking into — not yet decisions for the user. Written down the
moment they're spotted so they can't be forgotten, surfaced to the user one line at a
time as they appear, and emptied before Stage 1 exits.

Each item ends up settled by the agent (noted in the Log), promoted to an Open Question,
promoted to a Constraint or Accepted Risk, or waved off by the user.

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|
| 1 | `sysid/outputs/20260716_211100_sim_rotation_only/run.json` is tracked in git | Remove from repo as part of the sysid root move | no | Decision 15 |
| 2 | `policy/training/*.sh` write to a relative `../franka_data/policy/train/` | Fold into the training layout once Q1 settles | no | Decision 16 |

## Decision Log

Append-only. A reversal is a new entry superseding the old, never an edit.

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Mode: thorough | Chosen on the mode card | user |
| 2 | Sysid moves from `~/sysid/outputs` to the shared root | IDEA.md asks for one root | defaulted |
| 3 | The data root is one `config/` key read through `franka_config` | Repo rule: constants live in `config/` | defaulted |
| 4 | Build on `rollouts/baselines/run_record.py`; manifest stays stdlib-only | Only existing manifest; baseline venvs import it | defaulted |
| 5 | Layout is one folder per kind: `<root>/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/`, kinds `recordings`, `training`, `rollouts`, `sysid`, `eval`; readers change in the same change | Only layout where a path can be guessed | user |
| 6 | Old folders are moved once by a command: dry run by default, moves on confirm, writes a manifest from what it can recover | Keeps old runs in summaries without readers carrying two layouts | user |
| 7 | Each recording gets its own dated folder; resume continues the newest folder for that dataset and appends a session to its manifest; lookup by name picks the newest | Keeps recordings dated and resume working | user |
| 8 | Rerun lists every difference from the original and asks before running with today's code; arm runs always ask | User sees what differs and decides | user |
| 9 | Each run folder keeps a copy of the `config/` files in force, plus their hashes in the manifest | Needed to show what changed on rerun; the files are small | defaulted |
| 10 | Scope is every writer into `~/franka_data` on the workstation, side outputs included; Tillicum cluster-side runs and the multi-fast submodule are out; policies fetched from Tillicum get a manifest | Asked for every output folder | user |
| 11 | A sixth kind, `calibration`, holds camera calibration checks and captured calibration images | They fit none of the five kinds; the user chose to cover them | defaulted |
| 12 | Runs not about a dataset (arm sysid, reach rollouts, calibration) use the rig profile as the `<dataset>` segment | Keeps one fixed depth for the list tool and readers | defaulted |
| 13 | Shared code is a new top-level package `runs/` (stdlib-only); `rollouts/baselines/run_record.py` keeps the rollout-only helpers and imports from it; the tool is `python -m runs` | One home for the helper; baseline venvs already import from the repo root | defaulted |
| 14 | The data root is a new `paths.data_root` key in a new `config/paths.yaml`, read via `franka_config`; `runs` imports `franka_config` lazily and raises if a root is needed and it is missing | No silent default, matching `torque_config` | defaulted |
| 15 | Watch 1: the tracked `sysid/outputs/.../run.json` is deleted from the repo (the migrate command moves any local copy) | Data never lives in the repo | defaulted |
| 16 | Watch 2: `policy/training/*.sh` write `training/<dataset>/<ts>-<type>/` like every other trainer | Was a relative undated path contradicting the docs | defaulted |
| 17 | Overlap with 8d23c868b98b: keep the plan as it is; the new check goes at the top of `tests/` like today's, and whichever thread merges second moves it (into `tests/runs_tests/` with a `run_all.py` registry entry if theirs lands first). Shared work: the `tests/` layout, which that thread is doing (overlap card 0b55ea74-38b1-4f5e-9c45-3804fbff5e9d) | Clash is one file's location | user |
| 18 | `<dataset>` is one flattened segment (`org/name` → `org__name`) so every run sits exactly three levels below the root | Review round 1: `_safe_segment` kept `org/name` as two levels, so no fixed depth existed | review-round-1 |
| 19 | A recording's dataset lives in a `dataset/` subfolder of its run folder; shell wrappers use `python -m runs begin/end` | Review round 1: LeRobot creates the dataset root itself | review-round-1 |
| 20 | Status, times, git and machine live only at the manifest's top level; rollouts keep `run.method/sweep`; readers use `runs.read_manifest` | Review round 1: avoid two copies of status | review-round-1 |
| 21 | A writer given an output path inside another run writes a nested manifest with `parent`, not a new dated folder | Review round 1: pipeline children | review-round-1 |
| 22 | `migrate --add` moves a user-chosen recording folder; `baseline_prep/` and `policy/train/` are migrated too | Review round 2: those old locations had no path | review-round-2 |

## Spec

A plan with visible work lists its agreed mockups under “Mockups” (path, screen/state, size) instead of describing the look in prose.

The settled design, grown as decisions land. Bar: a fresh agent with no conversation
history can implement from this section alone — behavior, boundaries, edge cases,
non-goals, and concrete validation commands.

A Mermaid diagram of the flow belongs here, added by Stage 2 at approval — not while the
Spec is still churning. See `protocol/diagrams.md`.

### Diagram

```mermaid
flowchart LR
  W[Writer script or wrapper] -->|runs.new_run / begin| F["&lt;root&gt;/&lt;kind&gt;/&lt;dataset&gt;/&lt;ts&gt;-&lt;label&gt;/"]
  F --> M[manifest.json: command, git, config hashes, inputs, machine, status]
  F --> C[config/ copy and git.diff]
  F --> D[outputs: dataset/, episodes, checkpoints, nested runs]
  L[python -m runs list / show] -->|reads exactly 3 levels| M
  R[python -m runs rerun] -->|compares then asks| M
  R -->|repeats entry or argv into a new folder| F
  G[python -m runs migrate] -->|moves old outputs/, pipeline/, sysid ... once| F
  V[Readers: summaries, eval package, pipeline reuse] -->|runs.read_manifest| M
```

A writer creates a dated run folder and its manifest; `list`, `rerun` and the readers all go through the manifest, and `migrate` moves old folders into the same layout once. Nested runs and recording sessions are not drawn.

### S1. Layout

Every top-level run folder is `<root>/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/`: always exactly three levels below the root.

- `<root>` is the data root from `config/` (default `~/franka_data`).
- `<kind>` is one of `recordings`, `training`, `rollouts`, `sysid`, `eval`, `calibration` (decision 11).
- `<dataset>` is one path segment (decision 18): the dataset id with every `/` replaced by `__`, then each character outside `[A-Za-z0-9._-]` replaced by `-`, leading/trailing `.`/`-` stripped, `.` and `..` refused; empty becomes `unknown`. So `HuskyMango/filter-10-29-basket` becomes `HuskyMango__filter-10-29-basket`. It is the training dataset for training, rollouts and eval; the recorded repo id for recordings; the rig profile name for runs about no dataset (decision 12). This is `runs.dataset_segment()`; `_safe_segment` remains only as a re-export for old callers and is not used for new paths.
- `<label>` names what ran (for rollouts the method, as today), sanitised the same way.
- Today's `outputs/`, `pipeline/`, `policies/`, `policy/train/`, `baseline_prep/`, `analysis/`, `real_reach/`, `real_traj/`, `reach_residual/`, `calib_check/`, `demo_images/` and `~/sysid/outputs` stop being written. Every reader listed in S9 is updated in the same change.
- A run's own subfolders (a recorded `dataset/`, a pipeline's stage folders, nested runs per S13) sit inside it and are never listed as runs.

### S2. Moving existing folders

`python -m runs migrate` finds run folders in the old locations (S1's list; `outputs/` and `pipeline/` at their nested `<org>/<name>/<run>` depth) and moves each to its new path.

- Without `--confirm` it only prints old path -> new path for each folder and which manifest fields it could recover; it moves nothing.
- With `--confirm` it moves the folders and writes a manifest marked `migrated` (S7), filled from what exists: an existing `manifest.json`, `pipeline.json`, sysid `run.json`, HDF5 `meta` attrs, and the timestamp in the old folder name (else its mtime). Fields it cannot recover are written as `null` and listed in `migrated.unrecovered`, never guessed.
- `<dataset>` for a moved folder: the dataset id from its old path or record; else the rig profile from its record (`run.json`, HDF5 `meta.arm` mapped through `config/rig.yaml`); else `unknown`.
- An old run that is a single file (a `calib_check/<ts>_<cams>.html`) is moved into a new folder `<ts>-check/` holding that file.
- An existing schema-1 `manifest.json` is kept as is apart from adding the S7 common fields it lacks.
- Training-pipeline symlinks that pointed into a moved folder are rewritten to the new path.
- `baseline_prep/<...>/` folders move to `training/<ds>/<ts>-prep/` and `policy/train/<type>_<repo>/` to `training/<ds>/<ts>-<type>/`, `<ts>` from the folder's mtime, `<ds>` from the stamped `source_repo_id` or the folder name.
- Recordings were written to folders the user chose, which `migrate` cannot find. `migrate --add <path> --kind recordings --dataset <repo id>` moves one named folder: the LeRobot dataset at `<path>` becomes `recordings/<ds>/<ts>-record/dataset/`, `<ts>` from its mtime. Dry run and `--confirm` work as above. Anything not moved stays where it is.
- It never overwrites: a target path that exists is reported and that folder skipped.

### S3. Recordings

- A new recording is a run folder `<root>/recordings/<ds>/<YYYYmmdd_HHMMSS>-record/` holding `manifest.json`; the LeRobot dataset itself is its `dataset/` subfolder, which `lerobot-record` / `LeRobotDataset.create` creates (it must not exist beforehand). This matches the rollout run folders, which already keep their dataset in `dataset/`.
- The record wrappers stop taking an output folder. New usage: `record_data.sh <repo_id> <n_eps> <task> <resume>` (likewise `ee_record_data.sh`, `rollout_policy.sh` with its own other arguments unchanged and the output folder argument removed); the `*_homed*.sh` wrappers and `lerobot_record_homed*.py` drop `--output-dir` the same way and gain `--root` only for tests. Every in-repo caller and doc of these scripts is updated.
- Every record wrapper first exports `FRANKA_RUN_ENTRY` (its own `$0 "$@"`, shell-quoted) and `FRANKA_RUN_ENTRY_PID=$$`. A wrapper with a `<resume>` argument also exports `FRANKA_RUN_RESUME_ARG=<n>=false`, `<n>` being that argument's position after this change, counting the script itself as 0 (so `$4` is 4) (4 in `record_data.sh`, `ee_record_data.sh`, `record_data_homed.sh`, `single_arm_record_data_homed.sh`). `rollout_policy.sh`, `rollout_policy_homed.sh` and `single_arm_rollout_policy_homed.sh` have no resume argument and export none.
- Wrappers that call `lerobot-record` directly (`record_data.sh`, `ee_record_data.sh`, `rollout_policy.sh`) create the run with the S8 CLI: `run_dir=$(python -m runs begin --kind recordings --dataset "$1" --label record --moves-arm [--resume])` (with `--resume` when their resume argument is `true`), pass `--dataset.root="$run_dir/dataset"`, and set `trap 'python -m runs end "$run_dir" --status-from-exit $?' EXIT`. These wrappers already run under `set -euo pipefail`; a failing `begin` (for example `--resume` with no earlier recording) must abort the wrapper before `lerobot-record` starts, and the wrapper also exits with an error if `run_dir` is empty.
- Wrappers that call a Python recorder (`record_data_homed.sh`, `single_arm_record_data_homed.sh`, `rollout_policy_homed.sh`, `single_arm_rollout_policy_homed.sh`) do not call `begin`; the recorder (`lerobot_record_homed*.py`) creates the run itself with `runs.new_run` / `runs.resume_run` and passes `<run>/dataset` to `LeRobotDataset.create` / `.resume`. It is the wrapper's direct child, so the normal `entry` rule (S7) applies. One recording therefore always has exactly one manifest.
- `begin` and `end` are bookkeeping for the wrapper, not the run: the session's `command` is the wrapper's, and `resume_args` comes from `FRANKA_RUN_RESUME_ARG`. `begin` takes `entry` from `FRANKA_RUN_ENTRY` with no parent-pid check, records `command.pid` as `FRANKA_RUN_ENTRY_PID` (the wrapper, which lives for the whole recording), and sets `argv`/`executable` to `null`. It refuses to run if `FRANKA_RUN_ENTRY` is unset.
- With resume on, `begin --resume` / `runs.resume_run` returns the newest `*-record` folder for that dataset (newest by the timestamp in its name; replay, filter and strip folders are never chosen) and fails with a clear message if there is none.
- The manifest has a `sessions` list, one entry per recording session: `started_at`, `finished_at`, `status`, `command` (S7 shape), `git`, `episodes_before`, `episodes_after` (read from `dataset/meta/info.json` at begin and at end; `null` when absent). The top-level `status` is that of the latest session.
- `lerobot_source.resolve_root`, given a repo id, also tries `<root>/recordings/<dataset_segment(id)>/*/dataset` and returns the newest that has `meta/info.json`. An explicit path still wins; the existing search order is otherwise kept.

### S4. Rerun

`python -m runs rerun <run folder> [--yes]` repeats a run into a new dated folder of the same kind.

- Which command: `command.entry` when present (the shell wrapper the user ran), else `command.executable` with `command.argv`. Run from `command.cwd` if it exists, else the repo root. For a recording, the first session's command with each `command.resume_args` entry applied (S7), so resume is off and the rerun is a new recording.
- Output paths: writers record in `command.output_args` the argv items that named the output location (a flag and its value, or a positional); rerun removes them so the new run gets a fresh dated folder. A run made with no recorded command (a migrated one with `command: null`) is refused with a message saying so.
- Pipeline runs: rerun passes the run folder's `config.yaml` copy (the yaml as used), and lists a diff against the yaml's original path if that file changed.
- Before running it lists every difference between the recorded state and now: the current commit differs; the recorded run or today's tree had uncommitted changes; a `config/` file differs from the copy kept in the run folder (with a short unified diff); an input dataset or checkpoint is missing or its fingerprint/hash differs.
- It then asks for confirmation and runs with today's code and config. It never swaps in the old `config/` files.
- If `moves_arm` is true it always asks, even with no differences, and `--yes` does not skip that. `--yes` skips the question for other runs.
- The new run's manifest records `rerun_of` with the original folder (passed to the child as `FRANKA_RUN_RERUN_OF`).

### S5. Which writers, and where they go

Every writer below creates its folder through the `runs` helper (S6) and writes a manifest (S7). `<ds>` is the safe dataset segment, `<rig>` the rig profile (decision 12).

| Writer | New folder |
|---|---|
| `operate/record_data.sh`, `ee_record_data.sh`, `rollout_policy.sh`, `record_data_homed.sh`, `single_arm_record_data_homed.sh`, `rollout_policy_homed.sh`, `single_arm_rollout_policy_homed.sh`, `operate/lerobot_record_homed*.py` | `recordings/<ds>/<ts>-record/`, dataset in `dataset/` (S3) |
| `rollouts/replay_dataset.py`, `operate/filter_noop_actions.py`, `operate/strip_depth.py` | `recordings/<target ds>/<ts>-<replay\|filter\|strip>/`, dataset in `dataset/`, when no explicit target path is given |
| `policy/train_pipeline.py` | `training/<ds>/<ts>-<name>/` (the yaml `root:` key now means the data root and defaults to it) |
| `policy/sail_bridge/train.py`, `policy/bspline_bridge/train.py`, `rollouts/libero_sim/train.py` | `training/<ds>/<ts>-<method>/` (the upstream code's own nested folders stay inside) |
| `policy/training/*.sh` | `training/<ds>/<ts>-<type>/` (absolute, from the data root) |
| `policy/prepare_baseline_datasets.py`, `rollouts/libero_sim/dataset.py` | `training/<ds>/<ts>-prep/` when `--out-dir` is not given |
| `policy/tillicum/fetch_policies.sh` / `sync.sh fetch` | `training/<ds>/<ts>-tillicum/`, with a manifest of kind `training`, `origin: tillicum` and the cluster path; `send_datasets.sh` reads from the new prep folders. Cluster-side paths are unchanged |
| `rollouts/baselines/{sail,bspline}_rollout.py`, `rollouts/residual/run_residual.py`, `rollouts/libero_sim/rollout.py`, `import_eval_distill.py` | `rollouts/<train ds>/<ts>-<method>/` (as today, new root) |
| `rollouts/real_reach_rollout.py` | `rollouts/<rig>/<ts>-real_reach/` |
| `rollouts/real_trajectory_rollout.py` | `rollouts/<ds>/<ts>-real_traj_<source>/` |
| `rollouts/residual/reach_residual.py` (via `run_residual.py reach`) | `rollouts/<rig>/<ts>-reach_residual/` |
| Observation dumps (`--dump-obs-dir` in `run_residual.py`, `run_reach.py`, `run_residual_openpi.py`) | default `obs_dump/` inside the run folder; an explicit flag still wins |
| `sysid/run_sysid.py`, `excite_panda.py`, `delta_sweep.py`, `joint_id.py`, `identify_bias.py`, `identify_payload.py`, `tune.py` | `sysid/<rig or ds>/<ts>-<tag or tool>/`; the existing `run.json` stays beside the manifest |
| `sysid/lerobot_to_hdf5.py`, `sysid/merge_episodes.py` | `sysid/<ds>/<ts>-ee_pose/`, `sysid/<ds>/<ts>-merge/` when no output path is given |
| `viz/package_real_eval.py` | `eval/<ds>/<ts>-real_eval/` plus its zip beside it; never deletes an existing folder |
| `viz/compare_residual_rollouts.py`, `viz/compare_real_libero_demos.py`, `viz/rollout_report.py` (default `--out-dir`) | `eval/<ds>/<ts>-<tool>/` |
| `calibration/check_camera_calibration.py`, `calibration/capture_framos.py` | `calibration/<rig>/<ts>-<check\|capture>/` |

`moves_arm` is set from the mode actually used, not the script: true when the run commands the real arm (every `*-record` recording made by a record wrapper or recorder; `filter_noop_actions.py` and `strip_depth.py` do not touch the arm and are false; `replay_dataset.py`; `real_reach_rollout.py`; `real_trajectory_rollout.py --source arm`; `run_residual.py` and the SAIL/B-Spline rollouts against the real robot; the arm sysid tools `run_sysid.py`, `excite_panda.py`, `delta_sweep.py`, `joint_id.py`, `identify_bias.py`, `identify_payload.py` and `tune.py` with a real-arm backend); false for sim and dataset-only modes and for every other writer.

Writers that put files inside an existing run folder (`rollout_viz.py`, `plot_episodes.py`, `sysid_aggregate.py`, `results_json_to_hdf5.py`) keep doing so and create no new folder. Any explicit output-path flag a writer has today still wins; the folder it names gets a manifest too (S13 covers one named inside another run). The writer list is the scope; a writer found during the build that is not listed is reported in the Log and left as it is.

### S6. The `runs` package

A new top-level package `runs/`, standard library only at import time.

- Install: `runs*` is added to `[tool.setuptools.packages.find] include` in `pyproject.toml`. The SAIL and B-Spline venvs reach it the way they reach `rollouts` today: `policy/setup_baseline_envs.sh` writes a `.pth` with the repo root (`workspace_pth`), so nothing changes there.
- `runs.data_root()` returns the root from `franka_config` (`paths.data_root`, `~` expanded). `FRANKA_DATA_ROOT` in the environment overrides it and is checked first (used by tests). If neither is available it raises with a message naming the missing package. It is only called when a path is needed, never at import.
- Every module-level root constant in the writers and readers (`DEFAULT_ROOT` in `run_record.py`, `train_pipeline.py`, `train_common.py`, `package_real_eval.py`, `rollout_summary.py`, `rollout_report.py`, `libero_sim/evaluate.py`, and the literals listed in docs/maps/run-outputs.md) becomes a call made when the path is needed, so importing those modules never needs `franka_config`.
- `runs.new_run(kind, dataset, label, *, moves_arm, inputs=(), output_args=(), root=None) -> Run` creates the S1 folder with `exist_ok=False`, retrying a same-second collision the way `RunDir` does today, writes the initial manifest with `status: running`, and returns a `Run` with `.path`, `.manifest`, `.add_input(...)`, `.update(**fields)`, `.finish(status, reason=None)`. `runs.resume_run(kind, dataset, label)` returns a `Run` on the newest existing folder and appends a session (S3). `runs.attach_run(path, ...)` is S13.
- `Run` is a context manager. On leaving the block: normal exit, `SystemExit` with code 0 or `None` → `done`; `SystemExit` with another code or any other exception → `failed` with the exception text in `reason`; `KeyboardInterrupt` → `interrupted`. The exception is re-raised. A process killed by a signal leaves `running`, which `list` reports as `interrupted?` (S8). No signal handlers are installed.
- Every manifest write is atomic (temp file then rename), as `run_record` does today.
- `runs.read_manifest(path) -> dict` returns any manifest (schema 1 or 2, migrated or not) normalised to schema 2's common fields (S7); schema-1 `run.status/reason/started_at/updated_at`, `environment.git` and `environment.machine` map to the top-level fields. Every reader in S9 reads common fields through it.
- `rollouts/baselines/run_record.py` keeps `RunRecord`, episode rows, `force_summary`, `osc_text`, `resolve_train_dataset`, `read_source_repo_id`. Its `RunDir` and generic helpers (`git_state`, `machine_state`, `sha256`, `file_provenance`, `describe_lerobot_dataset`, `_safe_segment`, `stamp`) move to `runs` and are re-exported from `run_record` so existing imports keep working. `RunRecord` writes schema 2 through `runs` (below).

### S7. The manifest

Every run folder holds `manifest.json` (schema 2). Common fields, all kinds, at the top level:

- `schema: 2`, `kind`, `dataset`, `label`, `run_id` (the folder name), `status` (`running`, `done`, `failed`, `interrupted`), `reason`, `created_at`, `updated_at`, `finished_at` (ISO-8601).
- `command`: `argv`, `cwd`, `executable`, `python`, `pid`, `output_args` (S4), `resume_args`, and `entry`.
- `command.entry` is the outer command the user typed: each shell wrapper exports `FRANKA_RUN_ENTRY` (its own `$0 "$@"`, shell-quoted) and `FRANKA_RUN_ENTRY_PID=$$` before calling Python; `runs` records `entry` only when `FRANKA_RUN_ENTRY_PID` equals the Python process's parent pid (`os.getppid()`), so grandchildren (pipeline stages, sweep children) never inherit it. Absent otherwise. (`runs begin` is the one exception, S3.)
- `command.resume_args` (recordings only; absent for runs with no resume setting): a list of `{index, off}`. `index` is a position in the token list rerun runs: `entry` split with `shlex.split` (the program is index 0), or, when there is no `entry`, `argv` alone (`argv[0]` is index 0; the executable is not counted). Rerun replaces that token with `off`, or removes it when `off` is `null`. Sources: `FRANKA_RUN_RESUME_ARG` when `entry` is recorded; otherwise the Python recorder's own flag, `--resume <value>` giving the value's position with `off: "false"` and a bare `--resume` the flag's position with `off: null`.
- `git`: `commit`, `branch`, `dirty`, `dirty_files`, plus the commits of the submodules `sysid/multi-fast`, `policy/sail`, `policy/bspline_policy` when checked out. When dirty, `git diff HEAD` is saved as `git.diff` in the run folder (skipped with a note in `git.diff_skipped` if over 5 MB).
- `config`: for each file under `config/` (`*.yaml` and `home_poses/*.json`), its relative path and sha256. A copy of those files is saved under `config/` in the run folder.
- `inputs`: list of `{role, path, kind}`, `kind` one of `dataset`, `checkpoint`, `file`. Checkpoints and files carry `sha256`, `size`, `mtime` (`file_provenance`). Datasets carry the `describe_lerobot_dataset` fields plus `fingerprint`: sha256 over the `meta/` files' contents and each data file's relative path and size (video data is not hashed).
- `machine`: `host`, `user`.
- `moves_arm`: true for anything that commands the arm (recordings, real rollouts, arm sysid, replay on the arm); false otherwise.
- `parent`: the enclosing run folder for a nested run (S13); absent otherwise.
- `rerun_of`: the original folder, when made by rerun.
- `migrated`: only on manifests written or completed by `migrate` (S2): `{from, at, unrecovered}`.
- Kind-specific fields sit beside these. Rollouts keep `run: {method, sweep}` (the two rollout-only fields readers use) and today's `train_dataset`, `policy`, `parameters`, `environment.rig/torque/tuning`, `outputs`, `summary`. The status, reason and times live only at the top level; `RunRecord` stops writing `run.status/reason/started_at/updated_at/duration_s` and `environment.git/machine`, and readers get them through `runs.read_manifest`. Recordings have `sessions` (S3). Training pipelines keep `pipeline.json` as their state file and the manifest names it in `outputs`.

Schema-1 manifests on disk stay readable by every reader through `runs.read_manifest`.

### S8. `python -m runs`

- `list [--kind K] [--dataset D] [--since YYYY-MM-DD] [--status S] [--limit N]`: one line per run, newest first: time, kind, dataset, label, status, short commit with `+dirty`, path. It reads `<root>/<kind>/<dataset>/<run>/` (exactly three levels; nested runs are not listed). A folder with no manifest shows as `no manifest`. A `running` run whose `machine.host` is this machine and whose `command.pid` is not alive shows as `interrupted?`.
- `show <run folder>`: the manifest in readable form, nested runs listed under it.
- `rerun <run folder> [--yes]`: S4.
- `migrate [--confirm]`: S2.
- `begin --kind K --dataset D --label L [--moves-arm] [--resume]` prints the new (or resumed) run folder's path and nothing else on stdout; `end <run folder> --status-from-exit <code>` finishes the latest session (code 0 → `done`, 130 → `interrupted`, else `failed`). For shell wrappers (S3).
- `--root` on every subcommand overrides the data root.

### S9. Readers

Updated in the same change to the new layout, each reading schema 1 and 2:

- `viz/rollout_summary.py`, `viz/rollout_report.py`, `viz/rollout_viz.py`, `viz/collect_rollout_report.sh`: root `data_root()/rollouts`.
- `viz/package_real_eval.py`: reads `rollouts/<dataset_segment(repo_id)>/*/manifest.json`, orders by the timestamp in the folder name as today.
- `viz/compare_residual_rollouts.py`: `rollouts/<dataset_segment(id)>/*-multifast/manifest.json`.
- `viz/rollout_summary.py`'s prefix argument becomes a kind-relative dataset segment (or a repo id, converted with `dataset_segment`).
- Every reader of status, times, git or machine uses `runs.read_manifest` (S6).
- `rollouts/libero_sim/evaluate.py` and `train.py`: new roots.
- `policy/train_pipeline.py` `find_earlier`: scans `training/<dataset_segment(id)>/*/pipeline.json` only.
- `lerobot_source.resolve_root`: S3.
- `tests/check_layout.py`: its external-path allowance still covers the data root.

### S13. Nested runs

A writer started with an explicit output path that lies inside an existing run folder (a pipeline's stage folder, a rollout's prep folder) is a nested run.

- It calls `runs.attach_run(path, kind, label, ...)` instead of `new_run`: it writes `manifest.json` in that folder with the S7 fields and `parent` set to the nearest enclosing folder that has a manifest. It creates no dated folder of its own.
- `new_run` exports `FRANKA_RUN_PARENT=<its folder>` into `os.environ`. Only `attach_run` reads it, and only when the attached path lies inside that folder; `new_run` ignores it, so a sweep child still makes a top-level run with no `parent`.
- `FRANKA_RUN_RERUN_OF` (S4) is read and removed from `os.environ` by the first `new_run`, `attach_run` or `begin` in a process, so only the run rerun started records `rerun_of`; its grandchildren do not.
- Writers that today spawn a writer without an explicit path (`libero_sim/evaluate.py` sweeps running `rollout.py`) keep doing so: each child makes its own top-level dated run, tied by `run.sweep` as today.
- `list` never shows nested runs; `show` on the parent lists them.

### S10. Docs

Update the paths in `CLAUDE.md` (the "A rollout is one directory" paragraph and the scripts table rows that name output paths), `rollouts/baselines/ROLLOUT.md`, `TRAIN_AND_EVAL.md`, `policy/README.md`, `EPISODE_HDF5.md`, `sysid/SYSID.md`, `config/README.md` (the new `paths.yaml`), `ENTRYPOINTS.md` (add `python -m runs`), and `README.md`'s record and rollout wrapper usage lines and examples (the `<output_dir>` argument removed, `~/franka_data` example paths changed to the new layout). `RIGHT_ARM_RIG_HANDOFF.md` is a dated handoff note and is left as is. One short section in `config/README.md` or a new `runs/README.md` describes the layout, the manifest fields and the tool. No other doc rewrites (a later part of the package rewrites the docs).

### S11. Not in this change

The shared visualizations; anything inside `sysid/multi-fast`, `policy/sail`, `policy/bspline_policy`; LeRobot's own CLIs; cluster-side paths on Tillicum; deleting old folders (the move command only moves).

### S12. Validation

- `python tests/check_runs_offline.py` (new, stdlib plus what the repo already installs, no robot). With `FRANKA_DATA_ROOT` set to a temp folder it checks: folder naming and same-second collision; the manifest has every S7 field; `status` becomes `done`, `failed` and `interrupted` on the three exits; dirty-tree `git.diff`; config copy and hashes; dataset fingerprint changes when a data file's size changes; `list` ordering, filters and `interrupted?`; `rerun` lists a changed config file, a missing checkpoint and a newer commit, asks before running, always asks for `moves_arm`, and `--yes` runs a non-arm run; `migrate` dry run moves nothing and `--confirm` moves a fake old `outputs/`, `pipeline/` (with a reuse symlink, rewritten) and `~/sysid/outputs`-style tree, skips a taken target, and marks unrecovered fields unknown; recording resume picks the newest `*-record` folder (ignoring a newer `*-filter` one) and fails with none; a wrapper-style `begin` records the wrapper pid, `entry` and `resume_args` from the environment, `begin --moves-arm` sets `moves_arm` and a filter-style run without it does not, and a recording rerun turns resume off; `begin`/`end` from a shell script write a session with episode counts; `resolve_root` returns the newest recording's `dataset/`; `dataset_segment` flattens `org/name`; `read_manifest` normalises a schema-1 rollout manifest; `entry` is recorded for a direct child of a wrapper and not for a grandchild; rerun drops `output_args` and refuses a run with no command; a nested run (S13) is not listed and `show` lists it.
- `python tests/check_baseline_rollout_offline.py`, `python tests/check_residual_executor_offline.py`, `python tests/check_real_reach_offline.py`, `python tests/check_reach_compare_offline.py`, `python tests/check_libero_sim_rollout.py` pass (rollout writers and readers).
- `python tests/check_layout.py` and `python tests/check_doc_refs.py` pass.
- `bash -n` on every changed shell script.
- `python -m compileall -q runs rollouts policy sysid viz operate calibration` succeeds.
- `git ls-files sysid/outputs` prints nothing.
- `python -I -c "import sys; sys.path[:0]=['.']; sys.modules['franka_config']=None; from rollouts.baselines.run_record import read_source_repo_id; import runs"` succeeds from the repo root (what the baseline venvs need).
- `bash -c 'cd /tmp && FRANKA_DATA_ROOT=$(mktemp -d) python -m runs list'` exits 0.
- `grep -rnE 'Path\.home\(\) */ *"franka_data"|~/sysid/outputs|franka_data/(outputs|pipeline|policies|policy/train|baseline_prep|analysis|real_reach|real_traj|reach_residual|calib_check|demo_images)' --include=*.py --include=*.sh --exclude-dir=cluster runs rollouts policy sysid viz operate calibration robot | grep -vE 'CLUSTER_HOME|/gpfs|franka_home'` prints nothing (cluster-side paths are out of scope, S11) outside `runs/` migration code (comments and docstrings included: update them).
- The same pattern over `*.md` (excluding `docs/plans/` and `docs/maps/`) prints nothing except where a doc describes the old layout for `migrate`.

## Accepted Risks

Real issues consciously not fixed, each with the reason. Part of the spec, not review
scaffolding — an implementer should read these, and later review rounds must not
re-raise them. Rare paths per `protocol/app/realism.md` land here in every mode, with round
`review-round-N`, `verification-N` or `lead-check`.

| Risk | Why accepted | Round |
|------|--------------|-------|

## Check Once Built

Review findings only the built code can settle, per `protocol/app/realism.md`. Verifiers
check each row against the build; a listed row is settled for later review rounds and
stays as review history.

| # | What to check | Round |
|---|---------------|-------|

## Review Rounds

### Round 1 — 2026-12-19

**Lanes:** claude (one reviewer, both lenses); cross-family: no.

Written for every round, including one where the table below stays empty. The table gets a row
per finding, so a clean round would otherwise leave no record of which gate ran — which is the
round where knowing it matters most.

<!-- Round 2+: list what changed since the previous round; that list scopes the reviewers. -->

**Changed since Round N-1:** n/a (first round — whole Spec in scope)

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| both | blocking | `<dataset>` from `_safe_segment` is one or two levels, so no fixed depth | upheld | S1 flattened segment, decision 18; S2, S8, S9 updated |
| both | blocking | Recording dataset vs manifest in the same folder; LeRobot creates its root | upheld | S3 `dataset/` subfolder, decision 19 |
| both | major | Shell record wrappers have no way to write a manifest; positional args shift | upheld | S3 + S8 `begin`/`end`, new usage |
| both | major | Rollout manifest shape vs readers of `run.*` / `environment.git` | upheld | S6 `read_manifest`, S7, decision 20 |
| both | major | Rerun: which command, output-path flags, pipeline yaml, migrated runs | upheld | S4 rewritten, `output_args` in S7 |
| both | major | Nested writers (pipeline children) and inherited `FRANKA_RUN_ENTRY` | upheld | S13, decision 21; `entry` parent-pid rule in S7 |
| both | major | `runs` not in `pyproject.toml` include; baseline-venv route unstated | upheld | S6 install bullet; S12 isolated import check |
| both | minor | Other module-level `DEFAULT_ROOT`s must become lazy | upheld | S6 bullet |
| both | minor | `SystemExit` / signal status mapping | upheld | S6 context-manager bullet |
| both | minor | Migrate: dataset segment for runs with no dataset; single-file runs | upheld | S2 bullets |
| both | minor | Open-ended scope from unlisted writers | upheld | S5: unlisted writers reported and left as they are |
| both | minor | S12 grep vs comments; docs unchecked | upheld | S12 grep covers comments, plus a docs grep |

Reported severity is the reviewer's opinion; the lead verdict
(`upheld`/`downgraded`/`declined`/`accepted-risk`/`check-once-built`/`user-decision`) is what gates the
exit. Downgrades and declines cite evidence.

### Round 2 — 2026-12-19

**Lanes:** claude (one reviewer, both lenses); cross-family: no.

**Changed since Round 1:** S1 (flattened one-segment `<dataset>`, fixed three-level depth); S2 (dataset fallback, single-file runs, schema-1 handling); S3 rewritten (`dataset/` subfolder, new wrapper usage, `runs begin/end`, sessions fields, `resolve_root`); S4 rewritten (which command, `output_args`, pipeline yaml copy, no-command refusal); S5 recording rows and last paragraph; S6 (install, lazy roots, exit-status mapping, `read_manifest`, `resume_run`/`attach_run`); S7 (`entry` parent-pid rule, `output_args`, `parent`, `migrated` shape, rollout `run` block trimmed); S8 (`begin`/`end`, depth); S9 (segment globs, `read_manifest`); new S13 nested runs; S12 new checks. Decisions 18-21.

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| both | major | Wrapper recordings show `interrupted?` while running (begin's pid is dead) | upheld | S3: `begin` records the wrapper pid |
| both | major | `begin` in `$(...)` fails the parent-pid `entry` rule; rerun would rerun `begin` | upheld | S3 `begin` bullet, S7 exception |
| both | major | Recording rerun cannot turn resume off | upheld | S7 `resume_args`, S3 `--resume-arg`, S4 |
| both | minor | Resume / `resolve_root` could pick a filter/strip folder | upheld | S3: `*-record` only |
| both | minor | Inherited `FRANKA_RUN_PARENT` / `FRANKA_RUN_RERUN_OF` | upheld | S13 bullets |
| both | minor | `baseline_prep/`, `policy/train/`, user-chosen recordings not migrated | upheld | S1, S2, decision 22, S12 grep |
| both | minor | Which writers set `moves_arm` | upheld | S5 `moves_arm` paragraph |

### Round 3 — 2026-12-19

**Lanes:** claude (one reviewer, both lenses); cross-family: no.

**Changed since Round 2:** S1 stop-writing list; S2 (`baseline_prep/`, `policy/train/`, `migrate --add`); S3 (wrapper exports, `begin` command/pid/entry rule, `--resume-arg`, resume picks `*-record`); S4 recording rerun; S5 `moves_arm` paragraph; S7 `resume_args` and `begin` exception; S13 environment variables; S12 grep and checks. Decision 22.

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| both | major | S12 grep cannot pass: cluster-side files S11 keeps contain the patterns | upheld | S12 grep excludes `policy/cluster` and cluster-side lines |
| both | minor | Which wrappers have a resume argument; flag vs value forms | upheld | S3 exports per wrapper; S7 `resume_args` sources |
| both | minor | Homed wrappers would get two manifests (begin plus Python recorder) | upheld | S3 split: lerobot-record wrappers use `begin`, Python-recorder wrappers only export |
| both | minor | `moves_arm` for filter/strip runs ambiguous; untested | upheld | S5 wording; S12 check of the flag |

### Round 4 — 2026-12-19

**Lanes:** claude (one reviewer, both lenses); cross-family: no. Budget reset by the user ("Keep going").

**Changed since Round 3:** S3 wrapper bullets split (lerobot-record wrappers use `begin`/`end`; Python-recorder wrappers only export; `FRANKA_RUN_RESUME_ARG` per wrapper); S7 `resume_args` sources; S5 `moves_arm` wording; S12 grep exclusions and `moves_arm` check.

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| both | major | `operate/rollout_policy_homed.sh` missing from the wrapper lists; it would break | upheld | Added to S3 and S5 (checked: no other `operate` wrapper passes an output folder) |
| both | minor | S7 `resume_args` bullet garbled | upheld | Split into its own bullet |
| both | minor | `resume_args` index base and `entry` tokenising unstated | upheld | S3 counts the script as 0; S7 `shlex.split` and index rule |
| both | minor | Failed `begin` must abort the wrapper | upheld | S3 sentence |

### Round 5 — 2026-12-19

**Lanes:** claude (one reviewer, both lenses); cross-family: no.

**Changed since Round 4:** S3 (`rollout_policy_homed.sh` added; `begin` failure aborts; resume position counts the script as 0); S5 recordings row; S7 `resume_args` bullet rewritten.

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| both | minor | `README.md` wrapper usage missing from S10 | upheld | Added to S10 |
| both | minor | `resume_args` index base without `entry` | upheld | S7: counts within `argv` alone |

Clean: no blocking or major finding.

## Prior Work

Parts of the Spec already built before this plan reached Stage 3 — adopted from outside
with work already done, or left behind by an implementation run that died partway.

Stage 3 does not re-implement `pre-existing` items and does not touch their code. Stage 4
verifies them exactly as rigorously as everything else: this code has never been through
the gate, so skipping it would leave the least-trustworthy part of the change as the only
part nobody checked.

Ambiguous evidence means **not done**. A wrong "done" is a silent hole; a wrong "not done"
costs a worker one look.

| Spec item | State | Evidence (file:line) | Confidence |
|-----------|-------|----------------------|------------|
|           | pre-existing / partial | | high / low |

`partial` items are implemented by Stage 3 — the brief names what exists so the worker
completes it instead of restarting it.

## Implementation Tasks

Filled by Stage 3. One row per worker brief.

| # | Objective | Ownership boundary | Lane | Session id | Validation | Status |
|---|-----------|--------------------|------|-----------|------------|--------|
| T1 | `tricky` Config root, `runs` core package, run_record refactor, core checks (S1, S6, S7, S13) | config/paths.yaml, config/franka_config, pyproject.toml, runs/ core modules + `__main__`, rollouts/baselines/run_record.py, tests/check_runs_offline.py + `_runs_check_core.py` | standard / claude-sonnet-5-5 | wc-a368325c7f97-worker | `$PY tests/check_runs_offline.py` | done |
| T2 | CLI `list`, `show`, `begin`/`end` (S8, S3 begin/end) | runs/cmd_list.py, cmd_show.py, cmd_begin.py, tests/_runs_check_cli.py | standard | wc-a368325c7f97-worker-3 | `$PY tests/check_runs_offline.py` | done |
| T3 | `rerun` (S4) | runs/cmd_rerun.py (+ runs/rerun.py), tests/_runs_check_rerun.py | standard | wc-a368325c7f97-worker-4 | `$PY tests/check_runs_offline.py` | done |
| T4 | `migrate` (S2) | runs/cmd_migrate.py (+ runs/migrate.py), tests/_runs_check_migrate.py | standard | wc-a368325c7f97-worker-5 | `$PY tests/check_runs_offline.py` | done |
| T5 | Recordings: wrappers, recorders, replay/filter/strip, resolve_root (S3, S5 recordings rows) | operate/*record*.sh, operate/rollout_policy*.sh, operate/lerobot_record_homed*.py, rollouts/replay_dataset.py, operate/filter_noop_actions.py, operate/strip_depth.py, robot/.../lerobot_source.py, tests/_runs_check_recordings.py | standard | wc-a368325c7f97-worker-6 | `$PY tests/check_runs_offline.py`, `bash -n` | done |
| T6 | Training writers (S5 training rows, S9 find_earlier) | policy/train_pipeline.py, train_common.py, sail_bridge/train.py, bspline_bridge/train.py, policy/training/*.sh, prepare_baseline_datasets.py, policy/tillicum/*, rollouts/libero_sim/{train,dataset}.py | standard | wc-a368325c7f97-worker-7 | `$PY -m compileall`, `bash -n` | done |
| T7 | Rollout writers (S5 rollouts rows, obs dumps, S13 sweeps) | rollouts/baselines/* (except run_record.py), rollouts/residual/*, rollouts/real_*_rollout.py, rollouts/libero_sim/{rollout,evaluate,import_eval_distill}.py | standard | wc-a368325c7f97-worker-8 | `$PY -m compileall` | done |
| T8 | Viz readers and eval writers (S5 eval rows, S9 readers) | viz/*, tests/check_layout.py | standard | wc-a368325c7f97-worker-9 | `$PY -m compileall`, `bash -n` | done |
| T9 | Sysid and calibration writers; delete tracked sysid/outputs run.json (S5, decision 15) | sysid/*.py (not multi-fast), sysid/outputs, calibration/*.py | standard | wc-a368325c7f97-worker-10 | `$PY -m compileall` | done |
| R1 | Remediation 1: baseline/libero rollouts finish the run on setup failure | sail_rollout.py, bspline_rollout.py, libero_sim/rollout.py, tests/_runs_check_rollouts.py | standard / claude-sonnet-5-5 | wc-a368325c7f97-worker-12 | `$PY tests/check_runs_offline.py` | done |
| R2 | Remediation 1: manifest for explicit --out-dir in viz tools | viz/_eval_out.py + 3 callers, tests/_runs_check_viz.py | standard / claude-sonnet-5-5 | wc-a368325c7f97-worker-13 | `$PY tests/check_runs_offline.py` | done |
| T11 | Docs follow-up after the code landed (S12 md grep, doc_refs, reconcile) | the docs named in T10 plus the five other .md files with old paths | standard / claude-sonnet-5-5 | wc-a368325c7f97-worker-11 | S12 md grep, check_doc_refs vs baseline | done |
| T10 | Docs (S10) | the .md files named in S10, runs/README.md | standard / claude-sonnet-5-5 | wc-a368325c7f97-worker-2 | grep in S12 | done |

Session id = the `thread_id` of a `codex exec` lane, so remediation can resume it.

## Log

Free-form running notes: deviations discovered mid-implementation, scope events,
anything a future session needs that fits nowhere above.

- 2026-12-19 - Build started. Scratch venv (py3.12, lerobot v0.5.1, numpy, h5py, zmq, rpyc, ...) at the sub-lead scratchpad; the four lerobot-dependent rollout checks need the empty submodules (policy/sail, sysid/multi-fast) and are could-not-run here; verifiers run `git submodule update --init` in a throwaway copy first (lead's instruction). check_doc_refs baseline: 34 problems on main (saved in scratchpad docrefs_baseline.txt); only new problems are gaps. check_libero_sim_rollout.py needs --task and the sim submodule: could-not-run.
- 2026-12-19 - Tests layout: tests/check_runs_offline.py loads sibling tests/_runs_check_*.py modules (one per task) so tasks never edit one file; recorded as a choice of the sub-lead.
- 2026-12-19 - T10 accepted (band: bigger-scout): docs updated. Choice: T10, ROLLOUT.md/policy README: checkpoint examples written as training/<ds>/<ts>-sail/.../models/... (Spec silent on nesting). Choice: T10, TRAIN_AND_EVAL.md: newest folder found with ls -dt; tillicum tree internals and "train_logs" note are the worker's reading, to be reconciled with fetch_policies.sh after T6. Choice: T10, ENTRYPOINTS.md: measure_joint_friction/measure_vibration listed under sysid (not in S5); libero_sim/train row uses <suite>/<backend>. Choice: T10, ROLLOUT.md: kept --outputs-root sentence (verify flag survives T7). Open: S12 md grep still hits LIBERO_SIM.md, NEW_DIFFUSION_POLICY_ARCH.md, REACH_PORT.md, policy/BSPLINE_POLICY.md; a final docs follow-up task covers them after the code tasks land.
- 2026-12-19 - T1 accepted (band: self, read runs/layout.py and runs/run.py; ran check_runs_offline, compileall, isolated import, check_layout). Sub-lead fixed two bare `home_poses/` tokens that check_layout flagged (runs/provenance.py docstring, tests/_runs_check_core.py) and resolved a config/README.md merge conflict with T10 (kept T10's text). Choices: T1, config/paths.yaml flat `data_root:`; runs.data_root(override); git.submodules {path: sha}; manifest `dataset` is the raw id; `config` is {relpath: sha256}, nested runs hash only (no config copy/git.diff); RunDir gains kind_dir/moves_arm; RunRecord makes its manifest at RunDir construction; completed -> done, `schema` replaces `schema_version`; resume_args auto-detected from argv for recordings; resume_run on a no-sessions manifest builds session 0; attach_run on an existing manifest merges; `--root` added by the dispatcher; sessions carry `reason`.
- 2026-12-19 - T2 accepted (band: bigger-scout). Scout found `list` used the first session's pid for a resumed recording (false `interrupted?`); sub-lead fixed runs/cmd_list.py to use the latest session's command pid. Test-strength notes (weak pid/entry assertion, env pop in begin-refusal case) left for the verifier. Choices: T2, list --since uses folder-name timestamp, --dataset via dataset_segment, --status interrupted also matches interrupted?, two-space columns, only KINDS scanned, unreadable manifest shows `no manifest`, PermissionError counts alive; end reason `exit code N`; begin --resume --moves-arm sets moves_arm; show accepts a manifest.json path.
- 2026-12-19 - T3 accepted (band: bigger-scout). Untested in T3's check (left for verifier): recordings `sessions[0].command` branch, fingerprint/sha mismatch, recorded-dirty. Choices: T3, resume indexes applied highest first then output_args removed; output_args removal prefers a contiguous run then first occurrence; only y/yes accepts, decline/EOF exits 1; OSError on start returns 127; config compare also reports added/removed files; a vanished pipeline yaml is a note and the run's copy is used; diffs cut to 20 lines; child gets today's environment plus FRANKA_RUN_RERUN_OF; pipeline = training run with config.yaml.
- 2026-12-19 - T5 accepted (band: self; read the wrappers, lerobot_source, recorder helper and the recorder diff head; ran check_runs_offline (4 modules ok), bash -n, compileall). Sub-lead renamed runs/rerun.py to runs/rerun_plan.py because tests/check_layout.py flags a sibling module named `rerun` (viz imports the rerun SDK). Choices: T5, new operate/lerobot_record_homed_run.py shared helper (open_recording_run); lerobot_source.DatasetRun helper for replay/filter/strip; resolve_root's recordings lookup takes any label (record/replay/filter/strip) by newest timestamp, per S3 text `*/dataset`; recorders create the run as late as possible (after arm/camera setup) so a failed setup leaves nothing to resume.
- 2026-12-19 - T4 accepted (band: self; read runs/migrate.py in full; ran check_runs_offline 5 modules ok, check_layout, compileall). Choices: T4, areas recognised by shape; made-up names take the next free second, existing-style names are skipped when taken; schema-1 manifests keep `schema: 1` plus added common fields and `migrated`; command never rebuilt from old argv (stays null); inputs `[]` but listed unrecovered; `migrated.unrewritten` only when pipeline.json strings cannot be safely rewritten; --add moves only that folder with sessions [] ; calib_check/demo_images go to calibration/unknown; rig from HDF5 arm via franka_config else unknown; empty old parent folders left in place.
- 2026-12-19 - T8 accepted (band: bigger-scout). Choices: T8, new viz/_eval_out.py helper; rollout_summary treats an existing <segment>/<run> task path as one run, else dataset_segment; scan is top-level `*/*/manifest.json` only; rollout_report default eval dataset = first run's training dataset; existing --out refused; explicit --out gets attach_run, explicit --out-dir on report/compare tools gets no manifest (S5 says the folder it names gets a manifest too: left for the verifier to judge); two check_layout allowances for T1 files (since T1's tokens were later reworded they may be dead entries); package_real_eval returns nonzero without marking the manifest failed. Note: worker reported creating then deleting a stray eval folder under ~/franka_data during a test; sub-lead confirmed ~/franka_data holds only outputs/ and sysid/ as before.
- 2026-12-19 - Process note: `wc.js git commit --paths` takes ONE path per call; passing several silently commits only the first. T9 sent back for a fix (runs opened before setup/connect inside the try left status running).
- 2026-12-19 - T9 accepted (band: bigger-scout, one rework). Rework: runs left `running` after a failed connect; fixed with an atexit/excepthook guard in sysid/run_folder.py (choice: guard instead of moving setup inside the try). Choices: T9, new shared sysid/run_folder.py helper; dataset segment = rig profile for arm tools (run_sysid/excite_panda use fixed _PROFILE, not --profile); labels deltasweep_<backend>, jointid_<backend>, bias, payload, tune, `-` separator replaces `_`; explicit --out/--out-root folders get attach_run, explicit output FILES (lerobot_to_hdf5 --out, merge_episodes output, check_camera_calibration --out) get no manifest; merge_episodes `--new-run` spells 'no output path'; lerobot_to_hdf5 writes the file directly in <ts>-ee_pose/; tune writes best knobs into the manifest; runs open after the proceed? prompt; calibration moves_arm false. Untestable here: run_sysid, excite_panda, lerobot_to_hdf5, merge_episodes, check_camera_calibration only compiled (missing plotly, multi-fast).
- 2026-12-19 - T7 accepted (band: bigger-scout, one rework: baselines moves_arm false under --dry-run; run_residual finishes failed on setup errors; libero rollout validates before creating the run). Choices: T7, bare --dump-obs-dir makes a run folder in run_reach/run_residual_openpi and is recorded in output_args (a rerun will not dump); `--out` means the rollouts folder (<out>/<rig>/<ts>-<label>); real_traj label real_traj_<source> without ep prefix; evaluate.py --resume moves unfinished runs to <rollouts root>_unfinished (outside S1 layout, kept); _output_args duplicated in three files; real_traj records the dataset as input plus a `stopped` field; launchers export FRANKA_RUN_ENTRY with `$0 "$@"`. tests/check_baseline_rollout_offline.py and check_libero_sim_rollout.py updated to schema 2 but could not run here (empty submodules).
- 2026-12-19 - T6 accepted (band: bigger-scout, one rework: cluster jobs keep the old cluster layout via FRANKA_POLICIES_ROOT in train_libero.slurm/eval_libero.slurm, explicit output dirs never need franka_config; manifest command.pid points at the detached pipeline runner). Sub-lead added `COPY runs/ runs/` to policy/tillicum/Dockerfile and Dockerfile.eval (images copy only policy/ and rollouts/ and now import runs). Choices: T6, begin_training attaches a nested manifest at <out>/<name> for explicit --output-dir or --resume (a plain resume nests instead of adding a session); manifest `outputs` is a dict of absolute paths; pipeline runner owns the final manifest status once launched; policies_dir removed without a shim; libero_sim/dataset.py takes the dataset segment from the id prefix; training script label is the policy type; sync.sh ships runs/*.py to the cluster; cluster train_logs fetched into <run>/cluster_logs/; diffusion stage has no nested manifest. Known: a runner or script killed by SIGTERM/SIGKILL leaves `running` (accepted S6 behaviour).
- 2026-12-19 - T11 accepted (band: bigger-scout; scout found two doc nits in runs/README.md: `--resume` wording is label-dependent and `migrate --add --kind` only help-restricted; left). Choices: T11, prep_of/base_of shell helpers in LIBERO_SIM.md use `runs list`; cluster paths in docs written through $CLUSTER_DATA. All tasks done; status verifying.
- 2026-12-19 - Verification attempt 1 (one verifier, claude): FAIL, 2 gaps (sail/bspline rollouts leave `running` on setup failure; explicit --out-dir of three viz tools gets no manifest). No rare paths. Verifier results: all S12 commands that can run here pass; check_doc_refs 1 problem (nested-submodule clone failure), baseline 34; check_baseline_rollout_offline passes up to h264_nvenc encode (no libcuda), check_residual_executor_offline needs stable_baselines3 (nested submodule), check_libero_sim_rollout needs sim venv: could-not-run. REMEDIATION-1.md written.
- 2026-12-19 - R2 accepted (band: scout; read the diff). Sub-lead changed output_args to ("--out-dir", path) so rerun drops the flag with its value. Choice: R2, explicit --out-dir run is kind eval, moves_arm false, dataset/label as the caller gives.
- 2026-12-19 - R1 accepted (band: bigger-scout; read the full rollouts diff). Choice: R1, shared rollout_common.setup_guard context manager (failed/interrupted then re-raise) used by sail and bspline; libero_sim/rollout.py uses an inline try over its setup.
- 2026-12-19 - Verification attempt 2: PASS at 3a455f0. 0 rare paths accepted. No test picker in this project, so no pre-push full run. Could-not-run (environment, same on main): check_baseline_rollout_offline past the h264_nvenc encode step (no libcuda), check_residual_executor_offline (stable_baselines3), check_libero_sim_rollout (libero); check_doc_refs 1 problem within the 34 baseline.
