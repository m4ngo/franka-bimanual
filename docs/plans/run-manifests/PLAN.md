---
slug: run-manifests
status: planning   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-19
---

# Dated, reproducible output folders

**Idea:** `IDEA.md` — what this is for and why, in plain language. Read it first; it is
the north star this plan serves. Goal and Constraints live there, not here, so they don't
get buried as this file grows.

## Open Questions

Ordered by leverage; discussed one at a time. A settled question moves to the Decision
Log and is deleted from here.

### Overlap with 8d23c868b98b (One test suite for every layer): it moves the offline checks in `tests/` into per-layer folders and adds one run-everything command; this plan adds `tests/check_runs_offline.py` and edits `tests/check_layout.py`, and S12 names `tests/check_*.py` paths that may move.
  - Peer lead (2026-12-19): their plan is approved and building. Checks move with `git mv` to `tests/<layer>_tests/` (`repo_tests` has check_layout/check_doc_refs, `rollouts_tests` the rollout checks); a new `tests/run_all.py` registry fails on any unregistered `check_*`/`test_*` file there. A runs check would go in `tests/runs_tests/` plus one registry entry. Whichever merges second rebases paths.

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

## Spec

A plan with visible work lists its agreed mockups under “Mockups” (path, screen/state, size) instead of describing the look in prose.

The settled design, grown as decisions land. Bar: a fresh agent with no conversation
history can implement from this section alone — behavior, boundaries, edge cases,
non-goals, and concrete validation commands.

A Mermaid diagram of the flow belongs here, added by Stage 2 at approval — not while the
Spec is still churning. See `protocol/diagrams.md`.

### S1. Layout

Every run folder is `<root>/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/`.

- `<root>` is the data root from `config/` (default `~/franka_data`).
- `<kind>` is one of `recordings`, `training`, `rollouts`, `sysid`, `eval`, `calibration` (decision 11).
- `<dataset>` is the safe form of the dataset the run is about (the training dataset for training, rollouts and eval; the recorded repo id for recordings), using the existing `_safe_segment`.
- `<label>` names what ran (for rollouts the method, as today).
- Today's `outputs/`, `pipeline/`, `policies/`, `analysis/`, `real_reach/`, `real_traj/`, `reach_residual/`, `calib_check/` and `~/sysid/outputs` stop being written. Every reader listed in MAP.md is updated in the same change.

### S2. Moving existing folders

A one-time move command finds run folders in the old locations (S1's list) and moves each to its new path.

- Without a confirm flag it only prints old path -> new path for each folder and what manifest fields it could recover; it moves nothing.
- With the confirm flag it moves the folders and writes a manifest marked as migrated, filled from what exists (an existing `manifest.json`, `pipeline.json`, sysid `run.json`, HDF5 `meta` attrs, folder timestamps). Fields it cannot recover are recorded as unknown, never guessed.
- Training-pipeline symlinks that pointed into a moved folder are rewritten to the new path.
- It never overwrites an existing folder at the target path; such a folder is reported and skipped.

### S3. Recordings

- A new recording writes `<root>/recordings/<dataset>/<YYYYmmdd_HHMMSS>-record/`. The record wrappers (`operate/record_data.sh`, `ee_record_data.sh`, `rollout_policy.sh`, the `*_homed*` scripts and `lerobot_record_homed*.py`) compute this path instead of taking a folder from the user.
- With resume on, the recording continues into the newest folder for that dataset (newest by the timestamp in its name); it fails with a clear message if there is none. The manifest gains one entry in a `sessions` list per recording session (start and end time, command, git state, episodes added).
- `lerobot_source.resolve_root`, given a repo id or its last segment, also searches `<root>/recordings/<dataset>/` and returns the newest folder. An explicit path still wins.

### S4. Rerun

`rerun <run folder>` reads the manifest and repeats its command into a new dated folder of the same kind.

- Before running it compares the recorded state with now and lists every difference: the current commit differs from the recorded one; the recorded run or today's tree had uncommitted changes; a `config/` file differs from the copy kept in the run folder (with a short diff); an input dataset or checkpoint is missing or its hash differs.
- It then asks for confirmation and runs with today's code and config. It never swaps in the old config silently.
- If the run moved the arm (recorded in the manifest), it always asks, even with no differences.
- A `--yes` flag skips the question only for runs that did not move the arm.
- The new run's manifest records `rerun_of` with the original folder.

### S5. Which writers, and where they go

Every writer below creates its folder through the `runs` helper (S6) and writes a manifest (S7). `<ds>` is the safe dataset segment, `<rig>` the rig profile (decision 12).

| Writer | New folder |
|---|---|
| `operate/record_data.sh`, `ee_record_data.sh`, `rollout_policy.sh`, `record_data_homed.sh`, `single_arm_record_data_homed.sh`, `single_arm_rollout_policy_homed.sh`, `operate/lerobot_record_homed*.py` | `recordings/<ds>/<ts>-record/` (S3) |
| `rollouts/replay_dataset.py`, `operate/filter_noop_actions.py`, `operate/strip_depth.py` | `recordings/<target ds>/<ts>-<replay\|filter\|strip>/` when no explicit target path is given |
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

Writers that put files inside an existing run folder (`rollout_viz.py`, `plot_episodes.py`, `sysid_aggregate.py`, `results_json_to_hdf5.py`) keep doing so and create no new folder. Any explicit output-path flag a writer has today still wins; the folder it names gets a manifest too. The writer list is the scope; a writer found during the build that is not listed is reported in the Log and handled the same way.

### S6. The `runs` package

A new top-level package `runs/` (installed with the repo root), standard library only at import time.

- `runs.data_root()` returns the root from `franka_config` (`paths.data_root`, `~` expanded). If `franka_config` cannot be imported it raises with a message naming the missing package. `FRANKA_DATA_ROOT` in the environment overrides it (used by tests).
- `runs.new_run(kind, dataset, label, *, moves_arm, inputs=(), root=None) -> Run` creates `<root>/<kind>/<safe dataset>/<YYYYmmdd_HHMMSS>-<safe label>/` with `exist_ok=False`, retrying a same-second collision the way `RunDir` does today, writes the initial manifest with `status: running`, and returns a `Run` with `.path`, `.manifest`, `.add_input(...)`, `.update(**fields)`, `.finish(status, reason=None)`.
- `Run` is a context manager: leaving the block normally writes `status: done`, an exception writes `status: failed` with the exception text, then re-raises. `KeyboardInterrupt` writes `status: interrupted`.
- Every manifest write is atomic (temp file then rename), as `run_record` does today.
- `rollouts/baselines/run_record.py` keeps `RunRecord`, episode rows, `force_summary`, `osc_text`, `resolve_train_dataset`, `read_source_repo_id`; its `RunDir` and generic helpers (`git_state`, `machine_state`, `sha256`, `file_provenance`, `describe_lerobot_dataset`, `_safe_segment`, `stamp`) move to `runs` and are re-exported from `run_record` so existing imports keep working. `DEFAULT_ROOT` there becomes `data_root() / "rollouts"`, evaluated when called rather than at import, so the policy servers (which only import `read_source_repo_id`) never need `franka_config`.

### S7. The manifest

Every run folder holds `manifest.json` (schema 2). Common fields, all kinds:

- `schema: 2`, `kind`, `dataset`, `label`, `run_id` (the folder name), `status` (`running`, `done`, `failed`, `interrupted`), `reason`, `created_at`, `updated_at`, `finished_at` (ISO-8601).
- `command`: `argv`, `cwd`, `executable`, `python`, and `entry` (the outer command the user typed: shell wrappers export `FRANKA_RUN_ENTRY` with their own invocation before calling Python; absent when Python was called directly). `pid`.
- `git`: `commit`, `branch`, `dirty`, `dirty_files`, plus the submodule commits (`sysid/multi-fast`, `policy/sail`, `policy/bspline_policy`) when checked out. When dirty, the output of `git diff HEAD` is saved as `git.diff` in the run folder (skipped with a note if over 5 MB).
- `config`: for each file under `config/` (yaml and `home_poses/*.json`), its relative path and sha256. A copy of those files is saved under `config/` in the run folder.
- `inputs`: list of `{role, path, kind}` where `kind` is `dataset`, `checkpoint` or `file`. Checkpoints and files carry `sha256`, `size`, `mtime` (`file_provenance`). Datasets carry `describe_lerobot_dataset` fields plus a `fingerprint`: sha256 over the `meta/` files' contents and each data file's relative path and size (no hashing of video data).
- `machine`: `host`, `user`.
- `moves_arm`: true for anything that commands the arm (recordings, real rollouts, arm sysid, replay on the arm); false otherwise.
- `rerun_of`: the original folder's path, when made by rerun.
- `migrated`: present only on manifests written by the move command (S2), with the old path and which fields were recovered.
- Kind-specific fields sit beside these: rollouts keep today's `train_dataset`, `policy`, `parameters`, `environment.rig/torque/tuning`, `outputs`, `summary`; recordings have `sessions` (S3); training pipelines keep `pipeline.json` as their state file and the manifest points to it.

Today's schema-1 rollout manifests are read by every reader as before (the move command does not rewrite them; it adds only the missing common fields).

### S8. `python -m runs`

- `list [--kind K] [--dataset D] [--since YYYY-MM-DD] [--status S] [--limit N]`: one line per run, newest first: time, kind, dataset, label, status, short commit with `+dirty`, path. Reads `<root>/<kind>/<dataset>/*/manifest.json` at exactly that depth. A folder with no manifest shows as `no manifest`. A `running` run whose `host` is this machine and whose `pid` is not alive shows as `interrupted?`.
- `show <run folder>`: prints the manifest in readable form.
- `rerun <run folder> [--yes]`: S4.
- `migrate [--confirm]`: S2.
- `--root` on every subcommand overrides the data root.

### S9. Readers

Updated in the same change to the new layout, each reading schema 1 and 2:

- `viz/rollout_summary.py`, `viz/rollout_report.py`, `viz/rollout_viz.py`, `viz/collect_rollout_report.sh`: root `data_root()/rollouts`.
- `viz/package_real_eval.py`: reads `rollouts/<ds>/*/manifest.json`, orders by the timestamp in the folder name as today.
- `viz/compare_residual_rollouts.py`: `rollouts/<ds>/*-multifast/manifest.json`.
- `rollouts/libero_sim/evaluate.py` and `train.py`: new roots.
- `policy/train_pipeline.py` `find_earlier`: scans `training/<ds>/*/pipeline.json` only.
- `lerobot_source.resolve_root`: S3.
- `tests/check_layout.py`: its external-path allowance still covers the data root.

### S10. Docs

Update the paths in `CLAUDE.md` (the "A rollout is one directory" paragraph and the scripts table rows that name output paths), `rollouts/baselines/ROLLOUT.md`, `TRAIN_AND_EVAL.md`, `policy/README.md`, `EPISODE_HDF5.md`, `sysid/SYSID.md`, `config/README.md` (the new `paths.yaml`), and `ENTRYPOINTS.md` (add `python -m runs`). One short section in `config/README.md` or a new `runs/README.md` describes the layout, the manifest fields and the tool. No other doc rewrites (a later part of the package rewrites the docs).

### S11. Not in this change

The shared visualizations; anything inside `sysid/multi-fast`, `policy/sail`, `policy/bspline_policy`; LeRobot's own CLIs; cluster-side paths on Tillicum; deleting old folders (the move command only moves).

### S12. Validation

- `python tests/check_runs_offline.py` (new, stdlib plus what the repo already installs, no robot). With `FRANKA_DATA_ROOT` set to a temp folder it checks: folder naming and same-second collision; the manifest has every S7 field; `status` becomes `done`, `failed` and `interrupted` on the three exits; dirty-tree `git.diff`; config copy and hashes; dataset fingerprint changes when a data file's size changes; `list` ordering, filters and `interrupted?`; `rerun` lists a changed config file, a missing checkpoint and a newer commit, asks before running, always asks for `moves_arm`, and `--yes` runs a non-arm run; `migrate` dry run moves nothing and `--confirm` moves a fake old `outputs/`, `pipeline/` (with a reuse symlink, rewritten) and `~/sysid/outputs`-style tree, skips a taken target, and marks unrecovered fields unknown; recording resume picks the newest folder and fails with none; `resolve_root` returns the newest recording folder.
- `python tests/check_baseline_rollout_offline.py`, `python tests/check_residual_executor_offline.py`, `python tests/check_real_reach_offline.py`, `python tests/check_reach_compare_offline.py`, `python tests/check_libero_sim_rollout.py` pass (rollout writers and readers).
- `python tests/check_layout.py` and `python tests/check_doc_refs.py` pass.
- `bash -n` on every changed shell script.
- `python -m compileall -q runs rollouts policy sysid viz operate calibration` succeeds.
- `git ls-files sysid/outputs` prints nothing.
- `grep -rnE 'Path\.home\(\) */ *"franka_data"|~/sysid/outputs|franka_data/(outputs|pipeline|policies|analysis|real_reach|real_traj|reach_residual|calib_check)' --include=*.py --include=*.sh runs rollouts policy sysid viz operate calibration robot` prints nothing outside `runs/` migration code.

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

### Round 1 — <date>

**Lanes:** <family / model>; <family / model>; cross-family: <yes|no>.

Written for every round, including one where the table below stays empty. The table gets a row
per finding, so a clean round would otherwise leave no record of which gate ran — which is the
round where knowing it matters most.

<!-- Round 2+: list what changed since the previous round; that list scopes the reviewers. -->

**Changed since Round N-1:** n/a (first round — whole Spec in scope)

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|

Reported severity is the reviewer's opinion; the lead verdict
(`upheld`/`downgraded`/`declined`/`accepted-risk`/`check-once-built`/`user-decision`) is what gates the
exit. Downgrades and declines cite evidence.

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

Session id = the `thread_id` of a `codex exec` lane, so remediation can resume it.

## Log

Free-form running notes: deviations discovered mid-implementation, scope events,
anything a future session needs that fits nowhere above.
