# runs

One layout and one record for everything this repo writes: recordings, training,
rollouts, sysid, evaluation reports and calibration.

## Layout

```
<data root>/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/
```

Always three levels below the root.

- `<data root>` is `paths.data_root` in `config/paths.yaml` (default `~/franka_data`).
  `runs.data_root()` reads it; `FRANKA_DATA_ROOT` in the environment overrides it.
- `<kind>` is `recordings`, `training`, `rollouts`, `sysid`, `eval` or `calibration`.
- `<dataset>` is the dataset id with `/` written `__` and other odd characters
  written `-` (`HuskyMango/filter-10-29-basket` is `HuskyMango__filter-10-29-basket`),
  from `runs.dataset_segment()`. Runs about no dataset use the rig profile name.
- `<label>` says what ran: the method for a rollout, `record`, `prep`, the pipeline
  name, a tool name.

A run's own subfolders (`dataset/`, a pipeline's stages, nested runs) are not runs.
Writers create folders with `runs.new_run(...)`, never by joining paths.

## manifest.json

Schema 2, in every run folder. Read it with `runs.read_manifest(path)`, which also
reads older schema 1 files.

- `schema`, `kind`, `dataset`, `label`, `run_id`
- `status` (`running`, `done`, `failed`, `interrupted`), `reason`, `created_at`, `updated_at`, `finished_at`
- `command`: `argv`, `cwd`, `executable`, `python`, `pid`, `entry` (the wrapper script line the user typed), `output_args`, `resume_args`
- `git`: commit, branch, dirty files, submodule commits; a dirty tree also saves `git.diff` in the folder
- `config`: path and sha256 of every `config/` file; a copy sits under `config/` in the folder
- `inputs`: datasets (with a fingerprint), checkpoints and files, with hashes
- `machine`: host and user
- `moves_arm`: true when the run commands the real arm
- `run.domain`: `sim` or `real` (rollouts); `runs.domain_of(manifest, run_dir)` falls back for older runs
- `parent`, `rerun_of`, `migrated`: only when they apply

Kinds add their own fields: rollouts keep `run.method`, `parameters`, `summary`;
recordings have a `sessions` list (one entry per start or resume, with episode counts).

`runs.iter_runs(kind, dataset=None, kind_dir=None)` yields `(path, manifest)` for every run of a kind, oldest first.

## The tool

```
python -m runs list [--kind K] [--dataset D] [--since YYYY-MM-DD] [--status S] [--limit N]
python -m runs show <run folder>
python -m runs rerun <run folder> [--yes]
python -m runs migrate [--confirm] [--sysid-root DIR] [--add PATH --kind recordings --dataset ID]
python -m runs begin --kind K --dataset D --label L [--moves-arm] [--resume]   # prints the run folder
python -m runs end <run folder> --status-from-exit CODE
```

- `list` prints one line per run, newest first. A run still `running` whose process is gone shows `interrupted?`.
- `show` prints the manifest and any nested runs.
- `rerun` repeats the recorded command into a new dated folder. It first lists what
  changed since: the commit, uncommitted changes, `config/` files, missing or changed inputs.
  It always asks before a run with `moves_arm` true; `--yes` skips the question for other runs.
  It uses today's code and config, never the old ones.
- `migrate` moves folders from the old layout (`outputs/`, `pipeline/`, `policies/`, `~/sysid/outputs` and the rest) to the new one.
  Without `--confirm` it only prints what it would move. It never overwrites.
  `--sysid-root` names the old sysid folder (default `~/sysid/outputs`); `--add PATH` moves one
  loose recording folder, with `--kind recordings` and its `--dataset` repo id.
- `begin` and `end` are for shell wrappers: `begin` creates the run (or, with `--resume`, a new
  session in the newest `*-record` run) and prints its folder; `end` sets `status` from the wrapper's
  exit code (0 `done`, 130 `interrupted`, else `failed`).
- `--root` on any command overrides the data root.
