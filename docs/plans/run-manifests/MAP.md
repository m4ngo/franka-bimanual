# Map: run-manifests (dated output folders and manifests)

Checked against `a31905e` (origin/main, 2026-12-19). Full detail, with `file:line`, is in [docs/maps/run-outputs.md](../../maps/run-outputs.md). This page is the short router for this change.

## What exists today

```
rollout scripts  --RunDir/RunRecord--> ~/franka_data/outputs/<train-dataset>/<ts>-<method>/manifest.json
train_pipeline   ------------------->  ~/franka_data/pipeline/<dataset>/<ts>-<name>/pipeline.json
sail/bspline train ----------------->  ~/franka_data/policies/<dataset>/<method>/...   (no manifest)
policy/training/*.sh --------------->  ../franka_data/policy/train/<type>_<repo>       (relative, no date)
record scripts --------------------->  user-given dir                                   (no date, no manifest)
real_reach / real_traj / reach_resid >  ~/franka_data/{real_reach,real_traj,reach_residual}/...   (<ts>, meta in HDF5)
sysid/*.py ------------------------->  ~/sysid/outputs/<ts>_<tag>/run.json              (different root)
package_real_eval ------------------>  ~/franka_data/analysis/<name>_real_eval_<YYYYmmdd>/  (rmtree on same day)
```

## The three things that matter for this change

1. **Only rollouts have a real manifest, and the code for it is reusable.** `rollouts/baselines/run_record.py` already records git (commit, branch, dirty files), machine, argv, resolved `torque`/`tuning`, file sha256 for checkpoints, and writes atomically (`:139-181`, `:68-82`, `:369-395`). It is stdlib-only on purpose, so the policy servers in other venvs can import it. It does not record config file hashes, and its `DEFAULT_ROOT` (`:41`) is a literal. `_safe_segment` (`:221`) is already imported by `train_pipeline.py:70` and `train_common.py:11`. It is the nearest thing to a shared helper.
2. **No shared root or timestamp helper, and no data root in `config/`.** `~/franka_data` is written as a literal in about ten modules (list in the detail map), and the sysid scripts use `~/sysid/outputs`. Adding a root accessor to `franka_config` is the single place that would need to change reads; the `config/` rule says constants live there. The NUC side never writes these folders.
3. **Readers pin the shape of the current tree.** `rollout_summary` and `rollout_report` `rglob("manifest.json")` under `outputs/` and group by parent path. `package_real_eval` globs exactly one level (`<task>/*/manifest.json`) and sorts by folder name as a time key. `compare_residual_rollouts` globs `*-multifast`. `train_pipeline` reuses earlier stages by scanning sibling `pipeline.json` and symlinking into earlier run folders. Moving the rollout or pipeline trees breaks these unless they change in the same step.

## Constraints and evidence of problems

- Folder names are not uniform: `<ts>-<method>`, `<ts>_<tag>`, `<ts>`, `<which>_<source>_<ts>`, `<name>_real_eval_<date>`. Several writers use no date at all (`policy/training/*.sh`, `analysis/compare_*`, `lerobot_to_hdf5` default), so a second run overwrites or collides.
- Recordings take a user-supplied `$4` folder and pass it to `lerobot-record` / `LeRobotDataset.create` (`operate/record_data.sh:34`, `lerobot_record_homed_single_arm.py:182-194`). A dated name or manifest for those means either changing the wrapper scripts or writing after the CLI exits; the `lerobot-record` code is not in this repo.
- `policy/training/*.sh` use `../franka_data/policy/train/...`, contradicting `CLAUDE.md`'s `policies/<dataset>/<method>/<run>`.
- `sysid/outputs/20260716_211100_sim_rotation_only/run.json` is tracked in git.
- Dataset lookup (`lerobot_source.resolve_root`, `:23-37`) searches `~/franka_data` and the HF cache by repo id or last segment. A dataset path recorded in a manifest should be stored as resolved, because `info.json` has no repo id.
- `sysid/multi-fast/` is a submodule not checked out here; whatever it writes was not read. `docs/maps/run-outputs.md` lists what else was not checked.

## Where on disk this machine is

Only `~/franka_data/outputs/HuskyMango/filter-10-29-basket/` (three `-multifast` runs) and one sysid zip exist. Layout claims for `pipeline/`, `policies/`, `analysis/`, `real_*` come from code and docs only.
