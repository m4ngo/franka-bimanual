# Map: the repo's markdown documents, what checks them, what they link to

Checked against: `af31875` (origin/main, 2026-12-20). Covers: every tracked `.md` outside `docs/plans`, `docs/maps` and the three submodules (23 files), `tests/repo_tests/check_doc_refs.py`, `tests/repo_tests/check_layout.py`, the registry in `tests/run_all.py`, `config/{rig,arms,cameras,teleop,world,control}.yaml`, `operate/{bringup,deploy_nuc_server,open_fci,single_arm_*}.sh`, `Dockerfile`, `policy/cluster/`. The three submodules (`sysid/multi-fast`, `policy/sail`, `policy/bspline_policy`) are empty folders here, so nothing inside them was read.

Not reused: `scripts-inventory.md` and `packaging-and-config.md` (both marked stale, they predate the folder move), `tests-and-checks.md` and `path-coupling.md` (checked at `668501c`; `tests/` has changed since, and neither describes the doc checks). Everything below was re-read.

## The documents

Dates are the last commit touching the file. "Paths" means every top-level-folder path literal in it exists (`check_layout` check 5 passes, so no file names a missing repo path; that says nothing about commands, flags or prose).

| File | Lines | Purpose | State against code |
|---|---|---|---|
| `README.md` | 199 | Operator guide: machines, bring-up, scripts, errors | Stale in the machine, NUC and single-arm sections; holds three login passwords at `:6,:10,:15` and nowhere else (checked every tracked file). See "README vs config" |
| `CLAUDE.md` | 800 | Agent orientation plus hard rules | Mostly right; contradictions in the rules inventory in `MAP.md` |
| `ENTRYPOINTS.md` | 177 | Scripts grouped by purpose | Linked by `check_doc_refs`; paths valid; not read line by line |
| `EPISODE_HDF5.md` | 190 | File format of `episodes.hdf5` | Cited by ~14 code files; not read line by line |
| `OSC_TORQUE_STACK.md` | 363 | Action-to-torque trace | `:250-262` is wrong: says the wrench is always coupled with no flag and cites `LAMBDA_DLS_MU` and `test_coupled_wrench_is_baked_in_and_matches_robosuite`; none exist (`git grep` finds neither). Code has `uncouple_pos_ori` (`osc_torque_controller.py:74,341`) and `control.yaml:136` sets it `true`. Contains a Mermaid block (`:8-21`). Nothing else links to it |
| `STUDENT_INPUT_PARITY.md` | 213 | Sim vs real student-policy input audit (2026-07-19) | Stale: cites `run_residual.py:235-244` (now a `Snapshot` dataclass), `bimanual_franka.py:302` sphere crop (F8, now a box in `framos.py`), and two files that do not exist, `CONTROL_STACK.md` and `SIM_VS_REAL_CONTROL.md` (`:212`). Its own status line says F1-F8 fixed |
| `REACH_PORT.md` | 433 | Session handoff for the real reach port (2026-09-05), says "Delete once the port lands" | Mostly history. See "Handoff notes" in `MAP.md` |
| `RIGHT_ARM_RIG_HANDOFF.md` | 285 | Session handoff for the right-arm rig (2026-09-05), says "delete once committed" | The work landed. Camera set in it (`cam_3, cam_4, cam_2`) differs from `rig.yaml` now (`cam_3, cam_2`, depth `cam_7`). `$9` rig positional is now `$8` |
| `TRAIN_AND_EVAL.md` | 264 | Real record, train on Tillicum, evaluate loop | Linked from README, NEW_DIFFUSION, LIBERO_SIM; not read line by line |
| `NEW_DIFFUSION_POLICY_ARCH.md` | 502 | Sim version of that loop | Same; one link into the `multi-fast` submodule (`:147`) |
| `docker_instruct.md` | 72 | Training container build and Tillicum submit | Stale. See below |
| `config/README.md` | 139 | File-by-file config breakdown | Lists all ten yaml files present; not read in full |
| `runs/README.md`, `tests/README.md` | 71, 77 | Run folders; test layout | `tests/README.md:8-16` lists all nine layers including `runs_tests`; `CLAUDE.md:667-668` lists eight |
| `policy/README.md`, `policy/SAIL.md`, `policy/BSPLINE_POLICY.md` | 412, 341, 258 | Training guides | `SAIL.md:310` link `ROLLOUT.md` is broken (should be `../rollouts/baselines/ROLLOUT.md`) |
| `rollouts/baselines/ROLLOUT.md`, `rollouts/libero_sim/LIBERO_SIM.md`, `sysid/SYSID.md` | 603, 1663, 313 | Method guides | `ROLLOUT.md:573` names `RIGHT_ARM_RIG_HANDOFF.md` |
| `robot/lerobot_robot_bimanual_franka/README.md` | 1 | One sentence, 64 bytes | Stub |
| `robot/lerobot_teleoperator_{gello,spacemouse}/README.md` | 33, 39 | Package readmes | Not read in full |

### docker_instruct.md against `Dockerfile` and `policy/cluster/`

- `:9-19` TODO 1 says `requirements.txt` is missing and the build will fail. It is tracked at the root (3317 bytes) and `Dockerfile:75` copies it.
- `:21-32` TODO 2 says Ubuntu's stock ffmpeg may lack libsvtav1. `Dockerfile` installs a static ffmpeg instead and says AV1 encoding is not needed because the image only decodes (`Dockerfile:36-55`).
- `:38,:70` name `train_act_4gpu.slurm` as if beside the Dockerfile; it is `policy/cluster/train_act_4gpu.slurm`, which runs `/workspace/policy/cluster/train_multigpu.sh` (`:30-32`). The Dockerfile copies the three `policy/cluster/*.sh` (`Dockerfile:91-93`), so the "(already baked into image)" path in `:67` is right but not the scp line before it.
- The slurm file holds personal placeholder values (`HYAK_PROJECT`, repo ids); the note's TODO 3 is still true.
- Image name `atsai06/lerobot-act-train:v0.5.1` is also used by `TRAIN_AND_EVAL.md:112`, `NEW_DIFFUSION_POLICY_ARCH.md:142` and `policy/tillicum/Dockerfile.dp:11`.
- Referenced by no other file. Nothing links to it.

## README vs config

| README says | Current code or config |
|---|---|
| `:6,:10,:15` passwords for deepblue, mario, luigi | Plain text in a public repo; only in this file |
| `:24` left gripper is a SCHUNK at `192.168.2.21`; `:20` right at `192.168.2.20` | `arms.yaml:26-29` and `:40-43`: both arms use `franka_hand` (gripper ip = robot ip); the WSG lines are comments or an opt-in profile override |
| `:26-32` six camera IPs | `cameras.yaml` has seven: `cam_7` (FRAMOS, `192.168.0.117`, serial `...0DE1`) is missing. The other six IPs match |
| `:46-49` "Start controllers: SSH into luigi and mario, run `./start_control.sh`" | The deploy script writes `~/run_server.sh` on the NUC and starts it detached (`deploy_nuc_server.sh:67-98`, `:131`); `operate/kill_nuc_server.sh` stops it. No `start_control.sh` is tracked. `CLAUDE.md:40-41` calls it superseded. But `operate/bringup.sh:3,:99` still starts `./start_control.sh` in tmux on both NUCs, so the README step and `bringup.sh` agree with each other and disagree with the deploy script |
| `:37-44` open Desk in Chrome by IP | `operate/open_fci.sh` forwards local port 443 to the arm over ssh with `sudo`; `bringup.sh:85-86` opens Chrome on the arm IPs |
| `:76,:81,:93,:146,:160` `./~/franka_ws/operate/...` | `./~/` is not a valid path form; `~/franka_ws/operate/...` is. `:93` has an unclosed backtick |
| `:150-157` "Single-arm (right arm only)": mario, `/dev/ttyUSB0` GELLO, `/dev/hidraw3` SpaceMouse, cameras `cam_3_wrist, cam_4_wrist, cam_2_scene` | Profile `single_arm_right` (`rig.yaml:54-64`): arm right, `teleop_device: right`, cameras `[cam_3, cam_2]`, depth `[cam_7]`, `EE_DELTA`. Right GELLO is `/dev/ttyUSB1`, left is `ttyUSB0` (`teleop.yaml:14-16`). Right SpaceMouse `hidraw3` is right (`:67`). Camera names `cam_3_wrist` etc. are not keys; keys are `cam_N` (`cameras.yaml:2`). `rig.yaml:18` makes `single_arm_right` the default rig for every `single_arm_*` script. The README never mentions `--rig` or the left-arm profile `single_arm_franka` |
| `:171` homed record args end at `[depth]` | `single_arm_record_data_homed.sh:14-17,:35-39,:45` has an eighth arg `rig` |
| `:181-184` homed rollout is "the right arm" | `single_arm_rollout_policy_homed.sh:3` header says "bimanual"; I did not trace which rig it drives |
| `:198` "rebuild `sysid/multi-fast/.venv` ... see its own README" | Cannot check, submodule empty |
| `:195` `git submodule sync && git submodule update --init` | `git submodule status` already fails here with `fatal: no submodule mapping found in .gitmodules for path 'panda_control'` (see below). I did not run `update --init` |

Commands I checked exist and take the stated args: `operate/{teleop,record_data,replay,rollout_policy,setup_workstation,deploy_nuc_server}.sh`, `policy/training/train_diffusion.sh` (`<repo_id> <policy_repo_id> <batch_size> <steps> <resume>`), `policy/train_pipeline.py`, `policy/pipelines/libero-90-9.yaml`, `rollouts/baselines/{sail,bspline}_rollout.sh`, `rollouts/residual/run_residual.py`, `policy/check_policy_server.py`. I did not verify their flags (`--guide-config`, `--speed-up-times`) because those live in code I did not read.

## What checks the docs

```
python tests/run_all.py
   |-- repo/check_layout.py        runs always (needs nothing)
   |-- repo/check_doc_refs.py      SKIPPED unless sysid/multi-fast/robosuite/robosuite/__init__.py exists
   `-- repo/check_setup_workstation.py
```

- `run_all.py:88` registers `check_doc_refs.py` with the `SUBMODULE` need; `:239-241` tests only the multi-fast marker (`run_all.py:37`). So on a machine without that submodule, the doc check never runs, not even for the docs that do not link into it. `policy/sail` and `policy/bspline_policy` have no need entry.
- `check_doc_refs.py:22` scope: exactly three docs, `rollouts/libero_sim/LIBERO_SIM.md`, `policy/README.md`, `ENTRYPOINTS.md`, by repo-relative path. Moving or renaming any of them gives `no such doc` and a failure (`:67-70`). A doc passed on the command line is checked instead of, not in addition to, the defaults.
- What it checks: each `[text](target)` link resolves to a file relative to the doc's own folder (`:34-40`); for `#L<n>` links the line exists and, when the link text looks like an identifier and the line has `def`, `class` or `=`, the line contains that name (`:47-56`). Anchors (`#heading`) and http links are skipped. A link to a folder fails as "missing file" (`path.is_file()`, `:36`); there are two such links today, `policy/SAIL.md:3` (`sail/`) and `policy/BSPLINE_POLICY.md:4` (`bspline_policy/`), neither in the default three. It does not look at backtick paths. It prints absolute paths.
- Today, without the submodule: 68 line references checked, 34 problems, all in `LIBERO_SIM.md`, all `missing file -> ../../sysid/multi-fast/...` (it has 94 `#L` links; ENTRYPOINTS has 1; `policy/README.md` none). I could not tell whether those 34 would pass with the submodule, since the line contents are unavailable.
- `check_layout.py` scope: all tracked files except the three submodules, `docs/plans` and `docs/maps` (`:54-55`, `tracked_files` at `:161`). So a new `docs/` folder (anything under `docs/` other than those two) is scanned. Check 5 finds path literals starting with `robot/ operate/ config/ calibration/ policy/ rollouts/ sysid/ viz/ tests/` in `.md` files and requires them to exist; it does not know about `docs/` or `runs/` (`TOP_FOLDERS`, `:41`). Check 6 (old names such as `scripts/`, `baselines/`, `multi-fast/`) scans all text.
- Exceptions keyed by filename or text, which break or go dead on a rewrite (`check_layout.py:112-146`): `("README.md", "remove the old empty `multi-fast/` and `baselines/` folders")`; `("CLAUDE.md", "├── policy/  ")` and `("CLAUDE.md", "├── rollouts/  ")` (the tree drawing); `("NEW_DIFFUSION_POLICY_ARCH.md", "scripts/cluster/")`; `("policy/SAIL.md", ...)`, `("policy/BSPLINE_POLICY.md", ...)`. A moved file no longer matches its entry and its old-name lines are reported. `MISSING_PATH_OK` (`:74`) is keyed by path text, not file.
- `check_layout` passes at this commit (360 tracked files). `check_setup_workstation.py` and nothing else under `tests/` reads `.md` files.

## Links today (all 23 files, 250 relative links)

- Broken, not in a submodule: **1**. `policy/SAIL.md:310` `ROLLOUT.md`.
- Into submodules, which are not downloaded here: 49. `LIBERO_SIM.md` 34, `BSPLINE_POLICY.md` 10, `SAIL.md` 4, `NEW_DIFFUSION_POLICY_ARCH.md` 1. All 34 in `LIBERO_SIM.md` are what `check_doc_refs` reports. The `SAIL`/`BSPLINE` ones include the two folder links above.
- Heading anchors (`#...`): none broken (checked with a GitHub-style slug).
- Names that look like files and do not exist: `CONTROL_STACK.md`, `SIM_VS_REAL_CONTROL.md` (`STUDENT_INPUT_PARITY.md:212`), `SYSID_UPDATE.md` (`sysid/run_sysid.py:1`, `sysid/specs/sweep_full.json:2`). `EGL_STARTUP_STALL.md` is in the multi-fast submodule.

## Stray gitlink `panda_control`

`git ls-files -s panda_control` is mode `160000` (a submodule pointer, commit `abe5e10`). `.gitmodules` has no entry for it, which makes `git submodule status` fail. Added `e61d25c` (2026-09-02), pointer last moved by `97d492a`. The folder is empty. No tracked file, script, `pyproject.toml`, `Dockerfile` or test uses the folder: every `panda_control` hit is prose about the external `tsrobcvai/panda_control` repo (`sysid/excite_panda.py`, `sysid/panda_traj.py`, `sysid/specs/panda_*.json`, `sysid/SYSID.md:263`, `ENTRYPOINTS.md:46`, `RIGHT_ARM_RIG_HANDOFF.md:175`) and a `check_layout.py:123` comment. `check_layout.tracked_files` already skips it (not a file). Removing the entry (`git rm panda_control`) changes no code path.

## Not checked

The bodies of `ENTRYPOINTS.md`, `EPISODE_HDF5.md`, `TRAIN_AND_EVAL.md`, `NEW_DIFFUSION_POLICY_ARCH.md`, `config/README.md`, `policy/README.md`, `runs/README.md`, `tests/README.md`, `LIBERO_SIM.md`, `ROLLOUT.md`, `SYSID.md`, `SAIL.md`, `BSPLINE_POLICY.md` and the two teleop readmes beyond their links, paths and the cited lines. Whether the 34 `LIBERO_SIM.md` line links land on the right symbol. Anything on the NUCs or in the submodules.
