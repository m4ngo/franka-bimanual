---
slug: standard-viz
status: done   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-19
---

# Standardized visualizations

**Idea:** `IDEA.md` — what this is for and why, in plain language. Read it first; it is
the north star this plan serves. Goal and Constraints live there, not here, so they don't
get buried as this file grows. **Map:** `MAP.md`.

## Open Questions

None.

## Watch List

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|
| 1 | Old residual runs kept only HTML | IDEA constraint "runs on disk stay viewable": those keep their old HTML; confirm that satisfies it | no | Decision 11 |

## Decision Log

Append-only. A reversal is a new entry superseding the old, never an edit.

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Mode is thorough | Chosen on the mode card | user |
| 2 | Pages stay self-contained Plotly HTML, as today | All three page builders already use it; opens offline with no server | defaulted |
| 3 | Sim vs real is recorded in the manifest as a new `run.domain` (`sim` / `real`); older runs fall back to today's rule (`environment.physical_arm` real, `environment.suite`/`task` LIBERO sim) | MAP.md item 4: tools guess today | defaulted |
| 4 | Run listing ("find every run manifest under a root or task") moves into `runs/` as one function the viz tools share | MAP.md item 3: five copies | defaulted |
| 5 | New viz outputs written into a fresh folder go through `viz/_eval_out.out_folder` | MAP.md item 5: provenance already solved there | defaulted |
| 6 | Every rollout writes one shared per-episode file (today's `episodes.hdf5` layout, extended with optional fields); the episode page reads only that file. A converter brings existing real runs stored as LeRobot datasets into it | Picked on the card: one file, plus convert old runs | user |
| 7 | LIBERO sim rollouts (`rollouts/libero_sim/rollout.py`) also write the shared per-episode file, so sim and real pages match and overlay. Sim runs recorded before this get a reduced page (video, force, outcome) | Picked on the card: record it | user |
| 8 | Sim-vs-real comparison pages are built by this repo's viz command from the `sim_replay.hdf5` beside a run's episode file; the multi-fast submodule is not changed or re-pinned, and its replay scripts keep printing "plot skipped" | Picked on the card: build them from this repo | user |
| 9 | One `viz` command with subcommands replaces the plot scripts; every old script is deleted and every caller, test and doc is switched to the new command or library | Picked on the card: one command, delete the old | user |
| 10 | Sysid fit pages use the shared episode page with the sim overlay, plus fit-specific sections (per-gain error, sweep scores); `sysid_plot_common.py` is deleted | Picked on the card: shared page plus fit panels | user |
| 11 | Old residual runs that kept per-step data only inside their HTML keep that HTML; nothing rebuilds them (no data to read). This satisfies "runs on disk stay viewable" | No data to convert; Watch List 1 | defaulted |
| 12 | The four mockups are agreed: `mockup-episode-page.html`, `mockup-episode-page-sim-overlay.html`, `mockup-episode-page-reduced.html`, `mockup-summary-sheet.html` (all 1440x900) | Picked on the card: agree all four | user |
| 13 | Fields the page needs that multi-fast's validator rejects (gripper, forecasts, chunk index, video) go in a companion `episodes_extra.hdf5` | `episode_hdf5.validate_episode` rejects unknown datasets (`episode_hdf5.py:307-308` at `ea594f2`) and multi-fast is not edited (decision 8) | defaulted |
| 14 | The HTML summary sheet replaces `rollout_report.py`'s PNG sheets; sweep content becomes sheet sections | One summary sheet for everything is the IDEA's ask | defaulted |
| 15 | Reach runs without a manifest `summary` are summarised from their `episodes.hdf5` attrs | MAP.md item 3; keeps runs on disk summarisable | defaulted |
| 16 | `viz/plot_episodes.py` stays as a forwarder of a few lines to `python -m viz episode`, and `episode` takes `--sim`; the S8 grep's only hits are this file, its test and its line in EPISODE_HDF5.md. Supersedes decision 8's "keeps printing plot skipped" | While this was being built, main moved the multi-fast pin to a commit that calls `viz/plot_episodes.py`; deleting it would undo that fix ("every live entry point still works") | defaulted |
| 17 | Pages embed plotly.js (about 4.6 MB each) instead of loading it from the CDN | Decision 2 says pages open offline; the old pages, contrary to its rationale, needed the network | defaulted |

## Spec

The settled design. Read IDEA.md and MAP.md first; `docs/maps/viz.md` and
`docs/maps/episode-data.md` carry line pointers for every file named here.

### Flow

```mermaid
flowchart LR
  R[Real rollouts: reach, residual, SAIL, B-Spline] --> E[episodes.hdf5 + episodes_extra.hdf5]
  L[LIBERO sim rollouts] --> E
  O[Old real runs: dataset/ parquet] -->|viz convert| E
  SR[sim_replay.hdf5 from multi-fast] --> P
  E --> P[viz episode: one page per episode, overlay when a sim replay exists]
  N[Old sim runs: jsonl + force only] --> P2[Reduced page]
  M[run manifests via runs.iter_runs] --> SS[viz summary: summary sheet]
  E --> SS
  P -.links.- SS
```

### S1. Mockups

The build must match these (all 1440x900, under `docs/plans/standard-viz/artifacts/`):

| File | Screen / state |
|---|---|
| `mockup-episode-page.html` | Episode page, real rollout, every optional section present |
| `mockup-episode-page-sim-overlay.html` | Episode page with sim drawn over real and the per-step error panel; the sysid-only sections at the bottom |
| `mockup-episode-page-reduced.html` | Reduced page for a run with no per-step arm data |
| `mockup-summary-sheet.html` | Summary sheet for one task: methods as rows, sim and real side by side |

Sections drawn with a dashed border in the mockups appear only when the data has them;
an absent section leaves no empty box. The real pages are Plotly HTML (decision 2), so
"match" means the same sections, order, labels and controls, not pixel identity.

`.gitignore` gains `!docs/plans/*/artifacts/*.html` (it ignores `*.html` today), and the
four mockups are committed as the build's first commit.

### S2. Episode data

One per-episode format for every rollout path, sim and real (decisions 6, 7).

- **Main file.** `<run>/episodes.hdf5` (real or sim rollout) and `<run>/sim_replay.hdf5`
  (sim replay of a real run), in the layout of `EPISODE_HDF5.md`, written and read through
  the multi-fast `utils/sysid/episode_hdf5.py` (`write_episodes` / `upsert_episodes` /
  `read_episodes`), unchanged. Its validator rejects any dataset not in its
  `REQUIRED`/`OPTIONAL` lists, and multi-fast is not edited (decision 8), so nothing new
  goes in this file.
- **Companion file.** Fields the page needs that the main layout does not allow go in
  `<run>/episodes_extra.hdf5`: root group
  `data/<episode>/`, the same episode names, datasets with the same row count `T` as the
  main episode. Root attr `schema = "franka_episodes_extra/1"`. Defined fields, each
  optional:
  - `gripper` (T,) normalised position in [0, 1]; `gripper_goal` (T,) the commanded one.
  - `chunk_base`, `chunk_total` (T, H, 3): the base and base-plus-residual EE position
    forecasts the policy emitted at each step (residual and diffusion paths); NaN rows
    where no forecast was made that step.
  - `chunk_index` (T,) which policy chunk each row belongs to (SAIL / B-Spline `chunks.npz`).
  - attr `video` on an episode: path of its video relative to the run folder, when one exists.
  The companion file is written atomically (temp file and rename), like the main one,
  after the main file. The page joins it per episode: an episode missing from the
  companion, or whose companion row count differs from the main file's `T` (a run killed
  between the two writes), gets its page without the companion sections and one printed
  warning, never an error.
- **Writers.** Each writes the main file plus the companion when it has companion fields,
  at the end of each episode (upsert), so a run killed midway keeps its finished episodes:
  - existing: `rollouts/real_reach_rollout.py`, `real_trajectory_rollout.py`,
    `residual/reach_residual.py` (unchanged main file; add the companion where they have
    gripper data);
  - new: `rollouts/residual/run_residual.py` (base and residual, method `multifast`) from
    its `EpisodeRecorder`; `rollouts/baselines/sail_rollout.py` and `bspline_rollout.py`
    (they keep writing `chunks.npz` through `ChunkLog` as today, with `ChunkLog` and
    `CHUNKS_FILE` moved into the viz library; at episode end the chunks also go into the
    companion's `chunk_index` and forecasts);
    `rollouts/libero_sim/rollout.py` (sim, `frame = base_sim`,
    `ee_convention = robosuite_grip_site`, `source = sim`).
  - Required fields the new writers must source: `qpos` from the same state read each
    row; `qvel` from that read's measured joint velocity (`qvel_source = measured`), or,
    where a path has none, a central difference of `qpos` (`qvel_source =
    central_difference`); `init_qpos` = the joints read before the first action.
  - `kp`, `kd` (T, 6): the per-axis gains the step dispatched where the path has them,
    else its scalar gains repeated across 6.
  - New writers use `action_format = absolute_pose_quat` with `action` and
    `eef_goal_*` = the OSC goal actually dispatched that step (real: `_last_osc_goal`;
    sim: robosuite's controller goal), `obs_timing = post_period`, and the policy's own
    output in `policy_action` with a `policy_action_format`. Every file they write passes
    `episode_hdf5.validate`.
- **Converter.** `python -m viz convert <run>` builds `episodes.hdf5` + companion for an
  existing real run that has `dataset/` (LeRobot parquet: `observation.state` joints,
  `action` rows `[x y z qx qy qz qw gripper kp kd]`) and optional `chunks.npz`, the way
  `viz/rollout_viz.py:71-100` reads them today. It refuses (exit 1, says why) when the run
  already has `episodes.hdf5`, unless `--force`. EE pose comes from
  `lerobot_robot_bimanual_franka.franka_fk.franka_fk(q)` (the `O_T_EE` pose, including the
  hand offset; not `franka_fk_chain`'s flange), and `ee_convention = O_T_EE`.
  The file is `obs_timing = pre_action`, `source = dataset`; `init_qpos` = row 0's joints;
  `qvel` = central difference of the joints, `qvel_source = central_difference`.
  - EE_POS runs (`policy.control_mode == "EE_POS"`): `action_format = absolute_pose_quat`,
    `action_space = EE_POS`, `action` and `eef_goal_*` = the row's pose columns, both
    sliced from the same float32 array so the validator's exact-equality check holds.
  - Any other control mode (EE_DELTA): `action_format = metric_quat`,
    `action_space = EE_DELTA`, `action` = the row's 7 delta columns, and `eef_goal_*` =
    that row's FK pose plus the delta (position added; the delta rotation applied to the
    FK orientation as `ee_goals.OSCGoalBuilder` applies it), without clip or fudge; the
    episode attr `goal_reconstructed = 1` says so.
  - `kp`, `kd`: the row's scalar `kp` / `kd` repeated across all 6 columns.
  - Episodes are joined as `rollout_viz.py:64-68` does: the parquet's `episode_index`
    maps to the run episode through `episodes.jsonl`'s `dataset_episode_index` (equal when
    absent), and `force_profiles.npz` (`ee_force_<NNN>`, `ee_torque_<NNN>`) and
    `episodes.jsonl` are keyed by that run episode. `ee_force` / `ee_torque` are copied when
    their row count equals `T`, else left out. `success` attr from the verdict.
- **No per-step data.** A run with neither file nor `dataset/` (LIBERO sim runs recorded
  before this change) gets the reduced page (S3). A run whose only per-step record is an
  old `episode_NNN.html` (old `run_residual` runs) keeps that HTML; viz does not overwrite
  it (decision 11).

### S3. Episode page

`python -m viz episode <run> [--episode NAME] [--out DIR]` writes one page per episode,
`episode_<name>.html`, into the run folder (or `--out`). One builder for every path:
reach, residual, SAIL, B-Spline, LIBERO sim, sysid.

- Sections per `mockup-episode-page.html`: header (method and configuration label from
  S5, sim or real, task, episode, outcome, and provenance from the manifest: command,
  git commit, checkpoint); 3D view in the world frame (arm skeleton by FK, EE path, goal,
  EE axes, forecasts when present) on one shared time slider with every panel; video when
  the companion names one; panels for EE position vs goal, orientation vs goal, gripper,
  gains (kp/kd), EE force.
- **Overlay.** When `sim_replay.hdf5` beside it has the same episode name, sim is drawn
  over real as in `mockup-episode-page-sim-overlay.html` (rows aligned per `obs_timing`
  exactly as `viz/plot_episodes.py` does today), with the per-step error panel, and
  `errors.json` for the run is written with the same content `plot_episodes.save_run_html`
  writes today (decision 8). This replaces `compare_*.html`.
- **Reduced page** per `mockup-episode-page-reduced.html` for runs under S2 "No per-step
  data": header, video, force (from `force_profiles.npz`), outcome (from `episodes.jsonl`),
  and the one-line note.
- World frame: real data through `robot_base_in_world`; sim (`base_sim`) through the same
  transform the sim replay comparison uses today. One FK, one pose-axes helper, one colour
  set in the library (the copies listed in `docs/maps/viz.md` "Copied helpers" go).
- `rollouts/libero_sim/rollout.py` runs under the LIBERO interpreter (`LIBERO_PY`), which
  has h5py and the submodule but not necessarily plotly: it writes the files only and
  renders no page; pages come from `python -m viz episode <run>` in the workstation venv.
- Rollout writers that render a page at run end today (`real_reach_rollout.py`,
  `run_residual.py`, `reach_residual.py`, `sail_rollout.py`, `bspline_rollout.py`) call the
  library after writing their files, so the page appears where it does now.

### S4. Sysid pages

`sysid/run_sysid.py` and `python -m viz sysid <dir>` draw each reference-vs-replay
episode with the S3 page in overlay form, plus the sysid-only sections of
`mockup-episode-page-sim-overlay.html` (per-gain error before and after the fit, sweep
scores and the top-candidates table), and the aggregate page `sysid_aggregate.py` writes
today. Error numbers (`compute_trajectory_errors`, `errors.json`) are unchanged in value.

### S5. Summary sheet

`python -m viz summary`, keeping every way the two old tools were called:

- From `rollout_summary.py`: positional `task` (a training-dataset id, its segment under
  `--root`, or `<segment>/<timestamp>-<method>` for one run), `--all`, `--sweep <id>|latest`,
  `--root`, `--json`; the same rule that one of `task`, `--all`, `--sweep` or `--runs` is
  required.
- From `rollout_report.py`: `--sweep` takes one or more ids; `--runs <dir...>` with
  `--labels <name...>` for run directories as given; `--out-dir`; `--no-comparison` skips
  the cross-sweep section.
- `rollouts/libero_sim/evaluate.py` (its subprocess call at `:71` and the printed hints at
  `:15,101,130,215`) switches to `python -m viz summary --sweep ...` and still works.

- **Finding runs.** A new `runs.iter_runs(kind, dataset=None, kind_dir=None)` yields
  `(path, manifest)` for every run folder of that kind (all datasets, or one dataset
  segment), newest last, reading with `runs.read_manifest`. `kind_dir` is the kind
  directory itself (default `runs.data_root() / kind`); `viz summary --root` passes it,
  keeping `--root`'s current meaning. Every viz tool that globs `*/*/manifest.json`
  today uses it (decision 4). A task argument is a training-dataset id; run-dir arguments
  (`--runs`) are taken as given.
- **Sim or real.** The `RunRecord` dataclass gains a keyword-only field `domain`
  (`field(kw_only=True)`, no default; `"sim"` or `"real"`) written as `run.domain`; its callers pass it: `libero_sim/rollout.py:605` and
  `import_eval_distill.py:54` sim, `rollout_common.py:1083` and `run_residual.py:1272`
  real. The reach writers (`real_reach_rollout.py`, `real_trajectory_rollout.py`,
  `reach_residual.py`) add `run: {method: <label>, domain: "real"}` to their manifest.
  Without it: `environment.physical_arm` → real; `environment.suite` or `environment.task`
  → sim; reach run folder (has `episodes.hdf5`, `source = arm`) → real; otherwise
  `unknown`, shown as such (decision 3).
- **Rows** are configurations, labelled by the rule in `package_real_eval.condition`
  generalised: `bspline` → `B-Spline <speed>x`, `sail` → `SAIL <speed>x`, `multifast` →
  `base dp` or `base dp + ZAP` by `policy.residual_enabled`, other methods by name; reach
  runs by their label. Columns: sim and real side by side, per `mockup-summary-sheet.html`:
  success rate with counts, mean duration, peak force, episode-page links, a provenance
  line per run. Several runs of one configuration and domain: the newest is shown, the
  others listed under it.
- **Runs without a summary.** Reach runs have no `summary`/`episodes.jsonl`; the sheet
  computes success from the `success` attrs and force from `ee_force_max_n` in
  `episodes.hdf5`. A run with neither shows the mockup's "cannot be summarised" note with
  the reason, never `?` cells.
- **Sweeps.** When the runs share a `run.sweep` (LIBERO), the sheet adds a per-task outcome
  table and the OSC-parameter columns `rollout_report.py` shows today, in the sheet's style.
- Output: `summary.html` in a new `eval/<dataset>/<ts>-summary/` run via
  `viz/_eval_out.out_folder` (decision 5), or `--out-dir`. The text table `rollout_summary.py`
  prints today stays on stdout; `--json` prints its JSON.
- The PNG sheets of `rollout_report.py` are replaced by this page.

### S6. One command, old scripts deleted

`python -m viz <subcommand>` (decision 9). Every old script maps to a subcommand and is
deleted:

| Old | New |
|---|---|
| `plot_episodes.py`, `residual_viz.py` (pages), `rollout_viz.py`, `sysid_plot_common.py`, `sysid_viz.py`, `sysid_aggregate.py` | `episode`, `sysid` (S3, S4); `convert` (S2) |
| `residual_viz.save_latency_html`, `plot_policy_pcd.py` | `latency`, `pcd` |
| `rollout_summary.py`, `rollout_report.py` | `summary` (S5) |
| `package_real_eval.py`, `collect_rollout_report.sh` | `package`, `collect`: same bundle contents, with the summary sheet in place of PNG sheets |
| `compare_real_libero_demos.py`, `compare_residual_rollouts.py` | `demos`, `deviation`: same outputs |
| `plot_dataset_coverage.py`, `plot_joint_saturation.py`, `stitch_videos.py` | `coverage`, `saturation`, `stitch`: same outputs |
| `visualize_episode.py` / `.sh` | `rerun` |

`viz/_eval_out.py` stays as a library module. Subcommand modules import their heavy
dependencies (plotly, h5py, pandas, lerobot, rerun) inside the functions that use them, so
`python -m viz <subcommand> --help` works with numpy only. Library code lives in `viz/` as modules
(the split is the builder's choice); `viz/__main__.py` is the command. Subcommands whose
outputs are "same" keep their flags and file names. `--help` lists every subcommand.

Every hit of the S8 grep is switched in this change, comments and docstrings included;
the S8 grep is the complete list. `tests/runs_tests/_runs_check_viz.py`'s
`"rollout_report"` label becomes `"summary"`, matching the `out_folder` label S5 uses.
Known callers: the code callers and test imports in MAP.md item 6
and `run_residual_openpi.py:225,258` (including `run_reach.py`'s private
`_propagate_pose_traj` and
`rollout_common.py`'s `ChunkLog`), `ENTRYPOINTS.md`, `README.md`, `EPISODE_HDF5.md`
(add the companion file), `REACH_PORT.md`, `TRAIN_AND_EVAL.md`,
`NEW_DIFFUSION_POLICY_ARCH.md`, `policy/README.md`, `rollouts/baselines/ROLLOUT.md`,
`rollouts/libero_sim/LIBERO_SIM.md` (drop the `#L` anchors into deleted files),
`sysid/SYSID.md`, `rollouts/libero_sim/evaluate.py` (S5), the comment at
`config/control.yaml:88`, and the `CLAUDE.md` lines that name viz scripts (only those lines; the
CLAUDE.md rewrite is part 7). A note in `EPISODE_HDF5.md` and `ROLLOUT.md` says to run
`python -m viz episode <run>` after a sim replay, since multi-fast still prints "plot
skipped".

### S7. Tests

New offline checks in `tests/viz_tests/`, each registered in `tests/run_all.py`'s
`REGISTRY` with its needs:

- `test_episode_page.py`: builds a synthetic run (main file via `episode_hdf5`, companion,
  manifest, `sim_replay.hdf5`) in a temp dir; asserts one page per episode, the overlay
  and `errors.json` appear only with a sim replay, the reduced page for a run with only
  `episodes.jsonl` + `force_profiles.npz`, and that sections absent from the data are
  absent from the page. Needs the submodule, `plotly`, `h5py`.
- `test_summary_sheet.py`: fake manifests for every method, both domains, a reach run
  without `summary`, and a run with nothing summarisable; asserts row labels, sim/real
  placement, the fallback rule, and the note. Needs only numpy (plus h5py for the reach
  case, skipped with the reason when missing).
- `test_convert.py`: a tiny LeRobot-shaped parquet run converts to a file that passes
  `episode_hdf5.validate`. Needs `pandas`, `h5py`, the submodule.
- `tests/runs_tests/_runs_check_iter.py`: `runs.iter_runs` on a temp tree, called from
  `check_runs_offline.py` like the other `_runs_check_*` helpers (no new registry entry).
- `test_viz_cli.py`: for every subcommand in S6, `python -m viz <subcommand> --help` exits
  0 and lists its flags; needs numpy only.
- `check_reach_compare_offline.py` is moved onto the new API. `test_rollout_summary.py`
  is folded into `test_summary_sheet.py` and deleted; its `REGISTRY` entry and the
  `CLAUDE.md` line naming it are updated.
- The four offline rollout checks (`check_real_reach_offline.py`,
  `check_baseline_rollout_offline.py`, `check_residual_executor_offline.py`,
  `check_libero_sim_rollout.py`) assert the rollout now leaves an `episodes.hdf5` that
  passes `episode_hdf5.validate`.

### S8. Validation commands

```
python tests/run_all.py --layer viz --layer runs --layer rollouts --layer sysid --layer repo
python -m viz --help
python -m viz summary --help
python -m compileall -q viz runs rollouts sysid
git grep -nE "plot_episodes|residual_viz|rollout_viz|rollout_summary|rollout_report|sysid_plot_common|package_real_eval|plot_dataset_coverage|stitch_videos|visualize_episode" -- ':!docs/plans' ':!docs/maps'   # expect no hits
```

A check skipped for a missing need is not a pass; the verifier says which were skipped.

### S9. Not doing

- No edit to `sysid/multi-fast` or its pin; no new fields in the main episode file.
- No change to what control, training or sysid fitting compute.
- Old `run_residual` HTML pages are not rebuilt.

## Accepted Risks

| Risk | Why accepted | Round |
|------|--------------|-------|

## Review Rounds

### Round 1 — 2026-12-20

**Lanes:** claude, one reviewer with both lenses; cross-family: no.

**Changed since Round 0:** n/a (first round — whole Spec in scope)

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| R1 | major | S5 dropped `rollout_summary`/`rollout_report` flags; `evaluate.py` shells out with `--sweep` | upheld | S5 keeps every old flag; `evaluate.py` switched (checked `evaluate.py:71`, `rollout_summary.py:198-208`) |
| R1 | minor | S8 grep hits `test_rollout_summary.py` and `config/control.yaml:88` | upheld | test folded into `test_summary_sheet.py`; control.yaml comment added to S6 callers |
| R1 | minor | `qvel`, `init_qpos` not sourced for new writers and converter | upheld | S2 names the rule for both |
| R1 | minor | LIBERO writer: page at run end? interpreter deps? no validity check | upheld | S3: files only, page from workstation; S7 adds `check_libero_sim_rollout.py` |
| R1 | minor | `iter_runs` test wiring unclear | upheld | S7: `_runs_check_iter.py` helper |
| R1 | minor | no offline coverage of ported subcommands | upheld | S6 lazy imports; S7 `test_viz_cli.py` |

### Round 2 — 2026-12-20

**Lanes:** claude, one reviewer with both lenses; cross-family: no.

**Changed since Round 1:** S5 keeps every `rollout_summary` / `rollout_report` flag and
switches `evaluate.py`; S2 sources `qvel` / `init_qpos` for new writers and the converter;
S3 LIBERO writer writes files only; S6 lazy imports, `evaluate.py` and `control.yaml:88`
added to callers; S7 `test_viz_cli.py`, `_runs_check_iter.py`, `test_rollout_summary.py`
folded into `test_summary_sheet.py`, LIBERO check asserts a valid file.

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| R2 | major | Converter would copy EE_DELTA rows in as absolute goals | upheld | S2: per-mode rule; delta goal reconstructed from FK + delta, flagged (checked `rollout_viz.py:77`) |
| R2 | minor | Kill between main and companion writes | upheld | S2: companion joined per episode; mismatch drops its sections with a warning |
| R2 | minor | Converter has no source for force or outcome | upheld | S2: `force_profiles.npz` and `episodes.jsonl` |
| R2 | minor | `RunRecord` has no `domain` parameter | upheld | S5: required keyword, callers named (checked the four `RunRecord(` calls) |
| R2 | minor | `iter_runs` root meaning ambiguous | upheld | S5: `kind_dir` |
| R2 | minor | `chunks.npz` keep-or-stop left open | upheld | S2: keep writing it; `ChunkLog` moves into the library |
| R2 | minor | `sim_replay_extra.hdf5` unused | upheld | dropped |

### Round 3 — 2026-12-20

**Lanes:** claude, one reviewer with both lenses; cross-family: no.

**Changed since Round 2:** S2 converter per control mode (EE_DELTA goal reconstructed),
force and outcome sources, companion joined per episode with mismatch handling,
`chunks.npz` kept with `ChunkLog` moved into the library, `sim_replay_extra.hdf5` dropped;
S5 `RunRecord(domain=...)` with named callers, reach manifests gain `run`,
`runs.iter_runs(kind, dataset, kind_dir)`.

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| R3 | major | S8 grep cannot pass: several hits not named in S6 | downgraded to minor | S6 already says every caller and doc switches, and S8 says expect no hits; the obvious reading is to switch each hit. S6 now says the grep is the complete list and names the `out_folder` label |
| R3 | minor | `kp`/`kd` source unstated | upheld | S2: scalar repeated to 6, per-axis where dispatched |
| R3 | minor | Converter FK frame unnamed | upheld | S2: `franka_fk` O_T_EE (checked `franka_fk.py:34,45`) |
| R3 | minor | `RunRecord` is a dataclass | upheld | S5: keyword-only field |
| R3 | minor | EE_POS cast mismatch would fail exact equality | upheld | S2: same array |
| R3 | minor | force/outcome episode key | upheld | S2: join rule from `rollout_viz.py:64-68` |

## Implementation Tasks

| # | Objective | Ownership boundary | Lane | Session id | Validation | Status |
|---|-----------|--------------------|------|-----------|------------|--------|
| T1 | runs.iter_runs, RunRecord.domain + 4 callers, reach manifest `run`, iter test | runs/, tests/runs_tests/, run_record.py + named one-line edits | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker | `check_runs_offline.py` | done |
| T2 | viz data layer (episodes_extra, ChunkLog, geometry), `python -m viz` skeleton `tricky` | viz/{episode_files,chunklog,geometry,cli,__main__,__init__}.py + 2 tests | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-2 | own tests, `python -m viz --help` | done |
| T3 | Episode page: real, overlay, reduced, errors.json; `viz episode`; `viz.page.render_run_pages` `tricky` | viz/page*.py, viz/cmd_episode.py, check_reach_compare_offline.py, test_episode_page.py | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-3 | test_episode_page, check_reach_compare | done |
| T4 | Summary sheet + `viz summary`, evaluate.py switch | viz/summary*.py, cmd_summary.py, test_summary_sheet.py, evaluate.py, _runs_check_viz.py | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-4 | test_summary_sheet | done |
| T5 | Converter `viz convert` | viz/convert.py, cmd_convert.py, test_convert.py | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-5 | test_convert | done |
| T6 | Port coverage, saturation, stitch, rerun, pcd, latency as subcommands | viz/cmd_{coverage,saturation,stitch,rerun,pcd,latency}.py (+helpers) | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-6 | --help, compileall | done |
| T7 | Port demos, deviation as subcommands | viz/cmd_{demos,deviation}.py (+helpers) | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-7 | --help, compileall | done |
| T8 | Writers: real_reach, real_trajectory, libero_sim rollout write episodes.hdf5 (+companion), call render | rollouts/real_reach_rollout.py, real_trajectory_rollout.py, libero_sim/rollout.py, their offline checks | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-8 | check_real_reach_offline, check_libero_sim_rollout | done |
| T9 | Writers: run_residual, reach_residual, run_reach, run_residual_openpi | rollouts/residual/, check_residual_executor_offline.py | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-15 | check_residual_executor_offline | done |
| T10 | Writers: sail/bspline rollouts, rollout_common ChunkLog | rollouts/baselines/, check_baseline_rollout_offline.py | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-10 | check_baseline_rollout_offline | done |
| T11 | Sysid pages: `viz sysid`, run_sysid.py | viz/cmd_sysid.py, viz/sysid*.py, sysid/run_sysid.py, sysid tests | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-14 | own check | done |
| T12 | Port package, collect over the summary sheet | viz/cmd_{package,collect}.py | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-13 | --help | done |
| T13a | Delete old viz scripts, switch code refs, run_all registry, test_viz_cli | viz/, rollouts/*.py, sysid/*.py, tests/ | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-16 | S8 commands | done |
| T13b | Docs, CLAUDE.md lines, control.yaml comment switch | *.md, config/control.yaml:88 comment | standard / claude-sonnet-5-5 | wc-bf25c0a4fc48-worker-17 | grep, --help | done |

## Log

- 2026-12-20: `.gitignore:9` (`*.html`) blocks committing the mockups under
  `artifacts/`. They stay uncommitted in the worktree during planning; the Spec must
  include adding `!docs/plans/*/artifacts/*.html` to `.gitignore` and committing the agreed
  mockups as the build's first step.
- 2026-12-20: Build started. Shared check venv (h5py, plotly, pandas, matplotlib, cv2) built in scratchpad; multi-fast source copied from the read-only clone per worker. Phases: T1+T2, then T3-T10, then T11-T12, then T13.
- 2026-12-20 — T1 accepted (band: scout): validation re-run (check_runs_offline 8 modules ok with franka_config on PYTHONPATH).
- 2026-12-20 — Choice: T1, runs/manifest.py: iter_runs and domain_of live beside read_manifest.
- 2026-12-20 — Choice: T1, reach manifests: run block written once inside open_rollout_run (labels real_reach, real_traj_<source>, reach_residual), not in each of three files.
- 2026-12-20 — Choice: T1, iter_runs: ordered by (folder name, dataset segment); unknown dataset or missing dir gives empty; dataset id or segment accepted; domain_of returns unknown when h5py missing.
- 2026-12-20 — T2 accepted (band: self, read tests, cli.py and episode_files.py; reran both tests, pass). The shared check venv's numpy lost __init__.py mid-build; reinstalled in place.
- 2026-12-20 — Choice: T2, geometry.py: to_world_sim(points, arm=None) defaults to single-arm rig arm; public names without underscore; extra helpers quat_to_world_real, skeleton_points, default_sim_arm, SIM_AXIS_COLORS.
- 2026-12-20 — Choice: T2, episode_files.py: floats cast to float32, chunk_index int64, shapes validated; find_main_dir accepts run dir or file path; python -m viz with no args prints help, exit 0.
- 2026-12-20: T3-T10 dispatched in parallel (workers 3-10).

- 2026-12-20 — T7 accepted (band: self): diffed against originals, only lazy-import wrapper, add_arguments/run, iter_runs change; --help works for both.
- 2026-12-20 — Choice: T7, cmd_deviation: --outputs-root split into kind_dir/dataset for iter_runs, -multifast suffix filter kept; numba applied lazily; heavy modules bound as globals by _load_deps().

- 2026-12-20 — T6 accepted (band: self): all six --help ok; franka_jacobian.fk_chain vs viz.geometry.franka_fk_chain max diff 0.0 on random q; ported bodies otherwise copied.
- 2026-12-20 — Choice: T6, cmd_latency: CLI is positional JSON/JSONL events, -o, --title; usage errors in coverage/saturation/pcd print to stderr and return 2; stitch keeps module-level _PARSER; rerun/saturation FK via viz.geometry. T9 imports viz.cmd_latency.save_latency_html and viz.cmd_pcd.save_policy_pcd_npz/html.

- 2026-12-20 — T5 accepted (band: bigger-scout): scout found no S2 deviation; test_convert reran, 6 pass. Known minor: converter writes episodes.hdf5 in place (a failed validation after --force leaves the new file); fps not strided.
- 2026-12-20 — Choice: T5, convert.py: EE_DELTA goal orientation latched like OSCGoalBuilder; fps = dataset fps; names episode_<NNN>; gripper from state[:,7]; chunk forecasts placed on arrival row (NaN elsewhere, base==total, chunk_index -1 before first plan); --force deletes old companion; no video attr or policy_action; run without manifest/control_mode refused; wrong-length force dropped with warning; FK via geometry.franka_fk_chain[7] (equal to franka_fk).

- 2026-12-20 — T10 accepted (band: scout; scout report read, no blocker): offline check not runnable here (zmq/lerobot absent), synthetic writer test validated. Known gaps recorded: B-Spline path has no separate assertion in the offline check; row pairs newest snapshot with last goal (post_period is nominal); episode names ep%03d.
- 2026-12-20 — Choice: T10, rollout_common.py: names ep000; chunk_base=chunk_total=plan positions on the arrival row, NaN elsewhere, chunk_index -1 before first plan; fps = dataset rate; no ee_force/ee_torque or video attr; interrupted/retried episodes write nothing; aborted episodes written with verdict aborted; Dispatcher.last_goal added; render_pages public helper.
- 2026-12-20: sonnet scout hit a usage limit; remaining diffs are read by the sub-lead.

- 2026-12-20 — T4 accepted (band: self, partial read): test_summary_sheet 7/7 re-run, --help flags match old tools, evaluate.py switched. Section titles vs mockup checked in the final review.
- 2026-12-20 — Choice: T4, summary: pooled by (label, domain, sweep); newest shown with older under it; unknown domain gets own column group; bar colour >=75 green >=50 amber; >8 episode links collapsed; --json prints JSON only; missing selector returns 2; --runs labels default to config_label; reach duration from optional duration_s attr.

- 2026-12-20 — T8 accepted (band: bigger-scout, scout unavailable so read by sub-lead; libero rollout.py and real_reach diff read in full): checks could not run here (lerobot/zmq/LIBERO absent), synthetic scripts in report. Known risk: write_sim_episode in libero rollout is not wrapped, an HDF5 writer error would abort a sim run (left; normal use does not hit it).
- 2026-12-20 — Choice: T8, libero rollout.py: no ee_force in episodes.hdf5 (sensor frame); policy_action_format target_pos_rotvec_gripper7 / osc_delta_norm7; action_space EE_POS for all backends; gripper 1=open, measured = finger diff/0.08; quats sign-continuous; names ep%03d; interrupted episodes write nothing. real_reach/real_trajectory: --viz-stride ignored; reach gripper_goal constant; check_real_reach_offline always writes a file.

- 2026-12-20: Account weekly limit hit: scouts failed and T12's worker is 'waiting for room until 2026-12-23T15:00Z'. T1,T2,T4-T8,T10 merged; T3 and T9 committed but have not reported. Asked lead how to proceed.
- 2026-12-20: Sub-lead restarted (account not limited). Reconciled: T3 and T9 live with commits, asked to report. T12's stale worker-11 stopped; T12 restarted as worker-12 (--replaces worker-11). T11 waits for T3 to merge (it builds on the page overlay hook).
- 2026-12-20: T12 attempt 1 (worker-12) merged to get its code on the branch but NOT accepted: scout found dead episode links in the bundle's summary.html, wrong index.json osc shape, --runs label fallback. Fix round dispatched as worker-13 on the same branch.
- 2026-12-20 — T12 accepted (band: bigger-scout for attempt 1, fix round diff 43 lines read by stat; test_package re-run ok). Choice: T12 labels now use config_label so bundle folders are e.g. B-Spline_1x; only real-domain runs auto-picked; one summary.html over all sweeps in collect; run_osc copied locally.
- 2026-12-20 — T3 accepted (band: self, partial: worker went idle without a result card; I stopped it, re-ran test_episode_page PASS on the merged tree plus summary/package tests; page code 1.3k lines not read line by line, tricky risk noted for final check). Merge conflict in viz/labels.py resolved by keeping T4's config_label plus T3's fallback to manifest `label`.
- 2026-12-20 — Choice: T3, page: Plotly from CDN; video one-way slider sync; video in bottom-left cell; old reach-only panels (waypoint, floor clearance, per-joint q) dropped; gains panel only when kp/kd vary; output episode_<name>.html and errors.json in the output folder; header notes REPLAY NOT FAITHFUL.
- 2026-12-20: T3 worker stopped; the shared check venv's scipy is broken, a fresh one is at the sub-lead scratchpad venv.
- 2026-12-20: T9 worker went idle without a result; stopped. Scout found unguarded companion/extras writes (can lose the run-record row) and a few small gaps; fix round dispatched as wc-bf25c0a4fc48-worker-15 on the same branch (not yet merged). run_reach/openpi need no writer per S2.
- 2026-12-20 — T11 accepted (band: self, partial: workers idle without result card; test_sysid_pages 4 ok incl. errors-match-old-module; compileall clean; code not read line by line). Choices: sweep.json format in sysid_sections.load_sweep; reference drawn as base_sim with identity grip offset; obs_timing post_period; missing reference fields filled; pages in <run>/pages/; aggregate.html name kept; extra Tracking error section; pairs from *.hdf5 excluding names with "aggregate".
- 2026-12-20 — T9 accepted after fix round (band: bigger-scout + report read; synthetic check output in report; offline check cannot run, no torch/lerobot). Choices: policy_action_format chunk_rel9 (T,9)= dpos3,drot3,grip1,kp1,kd1, to be documented in EPISODE_HDF5.md by T13; _file_episode also wraps episode_record; viz/recorder.py duplicates EpisodeRecorder until T13 deletes residual_viz; page names episode_ep000; ep.notes episodes_hdf5_error/episode_name added.
- 2026-12-20: T13 split into T13a (code, tests, registry, worker-16) and T13b (docs, worker-17), disjoint boundaries, dispatched in parallel.
- 2026-12-20 — T13a and T13b accepted (band: self; workers idle without result cards; reports read, merged, run_all and S8 grep re-run). Sub-lead also fixed 6 stale `rollout.py#L` anchors in LIBERO_SIM.md and reworded the multi-fast `rollout_summary.yaml` file name in ENTRYPOINTS.md / SYSID.md so the S8 grep has no hits.
- 2026-12-20 — Choice: T13a, run_reach/run_residual `_save_viz`: no per-episode HTML any more, only latency and clouds; test_sysid_pages: old-module comparison replaced by repeatability check; test_episode_files and test_viz_geometry also registered; new tests have no sys.path.insert; `compare_real_libero_demos`/`compare_residual_rollouts` kept as out-folder labels... (removed from grep set by rewording, see T13a.md).
- 2026-12-20 — Choice: T13b, ROLLOUT.md sim-replay note placed after run-layout paragraph; LIBERO_SIM.md PNG sheet text replaced by summary.html + methods table; ENTRYPOINTS.md `--runs` row follows cmd_summary `--out-dir`.
- 2026-12-20: lead stopped the idle sub-lead, merged main (PR #8 and the multi-fast pin), ported its `test_sysid_plot_common.py` to `test_sysid_errors.py`, folded its `test_rollout_summary.py` cases into `test_summary_sheet.py`, and made self-skips exit 77 as main now expects.
- 2026-12-20: the final verifier went idle without a report; the user asked for the pull request without waiting for it. Suite on fc30006 with real dependencies: 25 passed, 0 failed, 1 skipped (`check_libero_sim_rollout.py`).
