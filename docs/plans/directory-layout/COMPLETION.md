---
slug: directory-layout
date: 2026-12-18
implemented-by: "standard (claude-sonnet-5-5), workers T1-T6, follow-ups T1b/T2b/T3b/T5b/T6b/T7; moves by the sub-lead"
verified-by: []
---

# Completion Report — Move franka-bimanual into a clear directory layout

Every claim below can be re-run with the commands in "Validation evidence".

## Spec coverage

| Spec item | Origin | Implemented at | Validated by |
|-----------|--------|----------------|--------------|
| S1 target layout (git mv only; `git ls-files scripts baselines residual_wrapper frames home_poses pipelines franka_config lerobot_robot_bimanual_franka train.sh` is empty) | this run | commits f38ce43, 9665bb2; `.gitmodules` paths `sysid/multi-fast`, `policy/sail`, `policy/bspline_policy` | V8 |
| S2.1 workspace install: build config, six packages, `__init__.py` markers | this run | `pyproject.toml:2-3,188-191`; 21 tracked `__init__.py` | V7a |
| S2.2 install recipe and `franka_ws.pth` for 3.11 venvs | this run | `operate/local_module_check.sh:32`, `policy/setup_baseline_envs.sh:45-51` | V7b |
| S2.3 qualified imports, no `sys.path` edits outside `sysid/multifast.py` | this run | all of operate/, policy/, rollouts/, sysid/, viz/, tests/ | V1 (checks 1-3) |
| S2.4 `sysid/multifast.py` (`MULTIFAST_DIR`, `add_to_path`) | this run | `sysid/multifast.py:11,14` | V1, T4 report, scout read |
| S2.5 locating files, shell `REPO_ROOT`, hard-coded script names, venv paths | this run | per-area files; reports T1b, T2b, T3b | V1, V3 |
| S2.6 no module named after a workspace package | this run | repo-wide | V1 (check 4) |
| S3 config paths (`home_poses.dir`, `calibration.root`, camera sources) | this run | `config/arms.yaml:49`, `config/calibration.yaml`, `config/cameras.yaml` | V4 |
| S3 NUC deploy, root Dockerfile, tillicum stage, Dockerfiles, dockerignores | this run | `operate/deploy_nuc_server.sh:38`, `Dockerfile:91-96`, `policy/tillicum/{sync.sh,Dockerfile*,*.dockerignore}` | V1, V3, T2/T2b reports |
| S3 `.vscode/settings.json`, `.gitignore` | this run | `.vscode/settings.json` | scout read of T1b |
| S3 docs (README, CLAUDE.md, notes, policy/rollouts/sysid docs), "After updating deepblue" | this run | `README.md:189-196`, `CLAUDE.md`, `ENTRYPOINTS.md`, others | V1 (checks 5-6), V5 |
| S4 `tests/check_layout.py` | this run | `tests/check_layout.py` | V1 |
| S5 V1-V8 | this run | see below | below |
| V9 submodule checks | not run here | submodules are not populated in this worktree | Check Once Built rows 1-2 left to the verifier |

## Deviations from plan

- `tests/check_osc_{parity,e2e}.py` sit flat in `tests/` (S1.9 gives no sub-folder).
- Dockerfile cluster scripts now land under `/workspace/policy/cluster/` instead of `/workspace/scripts/` (T2b choice; slurm file and docker_instruct.md follow).
- `add_to_path` also takes optional sub-folder names (lead decision); `sim_env.py` and `reach_residual.py` use `add_to_path("LIBERO")` / `add_to_path("stable-baselines3")`, so those folders now sit after `multi-fast` on `sys.path` rather than before it (same entries).
- Cluster-side `multi-fast/` and its `scripts/cluster/` names on Tillicum are kept and allowlisted in the checker.
- `policy/pipelines/example.yaml` and `pickup-bowl.yaml` are cited by docs but were never tracked; left, allowlisted.

## Routers

None. No directory router (`AGENTS.md`) names a moved file; `CLAUDE.md` was updated for the new layout under S3.

## Validation evidence

```
V1  python3 tests/check_layout.py            -> check_layout: ok (299 tracked files)   (also from /tmp)
V2  compileall (spec command)                -> exit 0
V3  bash -n on every tracked .sh             -> no output
V4  franka_config check                      -> 20 [ 0. -0.161 0. -2.4446 0. 2.2268 0.7854]; `dump world` prints JSON
V5  python3 tests/check_doc_refs.py          -> 99 line-numbered reference(s) checked, 1 problem(s)
      (the one problem: ../../sysid/multi-fast/stable-baselines3/.../fast.py#L375, inside the empty submodule)
V6  the three suites: fail at import, as at the comparison commit d5321e9 (missing lerobot / robosuite /
      multi-fast sources; baseline logs were lost, re-run by T5b: same error, same reason)
V7a 3.12 venv, `uv pip install --no-deps -e .` , from /tmp: all six packages and the listed submodules import; `tests` not importable -> V7a ok
V7b 3.11 venv with franka_ws.pth: policy.sail_bridge, rollouts.baselines.run_record, sysid.multifast, franka_config import -> V7b ok
V8  git status --porcelain: 0 lines; old-name git ls-files: 0 lines
```

## Known gaps / residual risks

- V9 not run (submodules empty here); `#L` anchors in LIBERO_SIM.md/ROLLOUT.md for files in this repo were refreshed where check_doc_refs flagged them, others not individually checked.
- Logger names `baselines.*` and config keys `baselines.*` in `config/policy.yaml` unchanged on purpose.

## Remediation rounds

(none yet)

### Remediation 1

Verifier attempt 1 found one gap: `policy/tillicum/sync.sh` did not stage `sysid/__init__.py` and `sysid/multifast.py`, which `sim_env.py` now imports. Fixed at `policy/tillicum/sync.sh:48-49`; `bash -n policy/tillicum/sync.sh` clean; a scratch stage with that file list imports `sysid.multifast`. Everything else passed in attempt 1 (V1-V4, V7-V9, both Check Once Built rows).

### Verification attempt 2

PASS on everything except one gap, shipped at the user's choice: `sysid/multi-fast/utils/sysid/episode_hdf5.py:394-397` (inside the submodule) takes the repo root as three folders up, which is now `sysid/`, so the sim replay scripts write no `compare_*.html` / `errors.json`. The fix belongs in the multi-fast repo plus a pin bump; not done here.
