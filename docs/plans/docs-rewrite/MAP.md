# MAP: docs-rewrite

Checked against `af31875` (origin/main, 2026-12-20). Detail on each document, the link checks and `panda_control` is in `docs/maps/documentation.md`; this file adds the CLAUDE.md rules, the references to the nine notes, and the handoff findings. No repo law file exists. Nothing was run on a robot; submodules are empty here.

## How the docs are reached and checked today

```
reader -> README.md (links one note: TRAIN_AND_EVAL.md)
          CLAUDE.md (names ENTRYPOINTS, EPISODE_HDF5, STUDENT_INPUT_PARITY, TRAIN_AND_EVAL)
          the other notes are reached only from code comments and each other

tests/run_all.py -> check_layout.py   : paths and old names in ALL tracked text (passes)
                 -> check_doc_refs.py : links in 3 docs; SKIPPED without sysid/multi-fast
```

## 1. Documents (summary; table in the map)

Worth knowing for the rewrite:
- Wrong now: `OSC_TORQUE_STACK.md:250-262` (describes a baked-in coupled wrench; code has the `uncouple_pos_ori` flag, `control.yaml:136` is `true`), `STUDENT_INPUT_PARITY.md` (stale line cites, two nonexistent files at `:212`), `docker_instruct.md` (TODO 1 and 2 already resolved; wrong slurm location), README sections below.
- Fine as references, not read in full: `ENTRYPOINTS`, `EPISODE_HDF5`, `TRAIN_AND_EVAL`, `NEW_DIFFUSION_POLICY_ARCH`, the method guides.
- `robot/lerobot_robot_bimanual_franka/README.md` is a one-line stub.

## 2. Hard rules in CLAUDE.md (line numbers are CLAUDE.md's) and whether code agrees

Agrees unless marked. "OK" = I found the thing in code or config.

1. `:21` never commit data into the repo. OK (`.gitignore` data patterns; not audited for tracked data).
2. `:34-41` NUC server pinned to CPUs 0-1, control child under `chrt -f 80` (`pylibfranka_server.py:184`), deploy with `deploy_nuc_server.sh`. OK. "`start_control.sh` is superseded": **contradicted** by `operate/bringup.sh:3,:99`.
3. `:43-56` three placement rules: nothing shares the loop core; core chosen from `/proc/interrupts` via `torque.loop.rt_cpu_candidates` (`control.yaml:381`); write before compute. OK (`pylibfranka_control.py` docstring).
4. `:60-64` `config/*.yaml` is the single source; nothing outside hardcodes constants. Not audited repo-wide.
5. `:66-82` `tuning:` is where to tune (keys present, `control.yaml:15-54`); friction directional pair; `torque:` is the sim-defined law, no exceptions; `default_kp` 150 (`control.yaml:106`). OK.
6. `:83-96` read config through `franka_config`; shell through `operate/_config.sh`. Not audited.
7. `:100` config quaternions wxyz; `fc.quat_wxyz_to_xyzw` the only conversion point. Not audited; scipy `from_quat` uses elsewhere are on runtime xyzw quats, not config.
8. `:103-104` poses `<child>_in_<parent>`; `robot_base_in_world` never inverted by consumers. One documented exception: `rollouts/results_json_to_hdf5.py:12` (legacy data).
9. `:105-110` floor-origin world; `surface_m` 0.905; `height_m` brake plane above it; arm bases 0.912; extrinsics lifted by `calib_origin_in_world`. **Contradicted for the numbers**: `world.yaml:51` `height_m: 1.03`, `:54` `surface_m: 0.945`; `world.yaml:47-50` comment still says 0.905. Bases 0.912 OK (`world.yaml:30-40`).
10. `:111` home configurations only in `config/home_poses/*.json`. OK; only test files hold a home `q`.
11. `:113-115` robot/teleop/camera dataclass fields default from YAML via `default_factory`. Not audited.
12. `:116` a constant defined twice is a bug. Not audited.
13. `:125-136` NUC gets the `torque:` block as generated `nuc_control_config.py`; `torque_config` raises if neither source exists; a gain change needs a redeploy. OK (`deploy_nuc_server.sh:36-60`).
14. `:140-163` six editable packages plus repo root; layout tree. Partly off: `pyproject.toml:190` also packages `runs*`; the tree omits `runs/`.
15. `:184-197` kin cache bound always trips; anchor via `send_action(anchor=...)`. Key exists (`bimanual_franka.py:50`, `control.yaml:423`); behaviour not run.
16. `:202` tuples, not lists, over RPyC. OK (`franka_process.py:149,:291`).
17. `:208` server keeps its `SlaveService` base. OK (`pylibfranka_server.py:45,:68`).
18. `:211-222` control module: column-major, analytic Jacobian, torque rate limit mandatory, law at 500 Hz not 1 kHz (`pylibfranka_control.py:85`), write before compute, `_enforce_limits` the only rescale (`:287`), recover holding the actual pose. OK on the ones I grepped.
19. `:222-226` only the creator unlinks shm. Not checked.
20. `:227-236` `osc_torque_controller.py` numpy-only, no unguarded package-relative imports; `lambda_rcond` pinned 0.0 in parity. Pin present (`test_osc_stack.py:306`).
21. `:262-281` safety: pure goal clamps, world-frame floor under a sphere, `JOINT_POS`/`home()` unscreened, arm-repel not implemented. OK (`safety.py:25`).
22. `:299-308` action schema; EE_DELTA rebuilt from the current pose, clip then fudge. `:314` `goal_ori` latch. Not run.
23. `:323-335` gain base pinned at 10.0, not derived. OK (`control.yaml:119`). `:336-339` gripper absolute, not integrated; `true_max_mm` 110 (`control.yaml:431`). OK.
24. `:344-347` camera keys `cam_N`, failures degrade to `blank_frame()`. Keys OK.
25. `:350-358` rig profiles; read `robot.config.rig_profile`, never a constant. Describes only `single_arm_franka`; the default profile is `single_arm_right` (`rig.yaml:18`).
26. `:362-366` bimanual teleop = two single-arm instances, `l_`/`r_` keys. Not audited.
27. `:387` seed an integrating leader before first `get_action()`. `:393-398` device mounting lives in the `*_DEVICE_TO_BASE` matrices, `translation_signs` identity (`teleop.yaml:36`). OK. `:400` full deflection must not exceed `output_max`.
28. `:405-438` camera rules: 8x capture and drain (`arv.py:24`), D415e fps set, voxel filter not KD-tree and off by default (`cameras.yaml:33`), table filter keyed to `surface_m` not `height_m` (`cameras.yaml:37-42`), import guard hides syntax errors. OK on those checked.
29. `:501-514` leader and control mode are one decision, `MODES` table. `:516-535` EE_POS has no delta envelope except `clamp_lead`; seed gap in `spacemouse_teleop.sh`. Gap confirmed: `seed_from_robot` is defined (`bimanual_spacemouse.py:113`) and called nowhere.
30. `:548-551` never hardcode constants; tuples over lists.
31. `:552-556` the control law runs on the NUC, the goal is set here; redeploy after touching it.
32. `:557-604` exactly three limit layers, a fourth is a regression; `cross_coupling_compensation` and `lambda_rcond` are not layers; compensation is one-sided and a deviation from sim, "leave it on for teleop feel, off for sim-trained policy evaluation". Layer values present (`control.yaml:257-258` wrench caps, `:196` rcond 0.005). **Contradicted**: `control.yaml:176` `cross_coupling_compensation: false`, while the yaml's own note at `:131-136` says "TRUE, with cross_coupling_compensation below" and CLAUDE.md `:747-757` treats it as the fix.
33. `:605` safety transforms stay pure. `:608` one thread pool per subsystem. `:611` `l_`/`r_` prefixes.
34. `:615` "No emojis, no extra docs." Applies to this task: new docs need the rule's intent respected (sparse, direct) or a stated exception.
35. `:617-629` data outside the repo; every run is a dated folder with a manifest; writers use the `runs` package. `:630-648` rollouts filed under the training dataset. `:649` baselines in their own interpreters.
36. `:657-662` `run_all.py`; an unregistered `test_*`/`check_*` file fails the run. `:687` run `control_tests` after touching named files. `:693-700` structural tau test. `:702-709` knob pinning. `:722-724` do not "fix" sin-based `orientation_error`. `:727` safety bypassed in parity tests. Named tests exist in `tests/control_tests/test_osc_stack.py`. Layer list at `:667-668` omits `runs_tests` (**stale**, `tests/README.md:16`).
37. `:740-800` debugging rules: do not use `uncouple_pos_ori: false` (`:752`); `set_tuning` raises (`:776`); redeploy for gain changes (`:769`).

Other contradictions between CLAUDE.md and code or config:
- `:28` "Six GigE cameras (4x ARV, 2x FRAMOS)": `cameras.yaml` defines seven; `cam_7` (FRAMOS, `192.168.0.117`) is the depth camera of `single_arm_right` (`rig.yaml:61`). CLAUDE.md itself uses `cam_7` at `:358`.
- `config/world.yaml:34-40` gives the right arm base the same pose as the left (`-0.66, 0, 0.912`, identity, `verified: true`), while its comment and `REACH_PORT.md`/`config/reach.yaml:8-9` describe a right base yawed ~136 degrees. CLAUDE.md does not state the number but its rule (`:103`) depends on this file being right. Config issue, not docs.
- `control.yaml` friction note says "0.5, MEASURED" above `friction_kc: 0.05` (`:19-30`). Config issue.

## 3. References to the nine loose notes

(`git grep`, excluding `docs/plans`, `docs/maps`.) The nine: `ENTRYPOINTS.md`, `EPISODE_HDF5.md`, `NEW_DIFFUSION_POLICY_ARCH.md`, `OSC_TORQUE_STACK.md`, `REACH_PORT.md`, `RIGHT_ARM_RIG_HANDOFF.md`, `STUDENT_INPUT_PARITY.md`, `TRAIN_AND_EVAL.md`, `docker_instruct.md`.

- `ENTRYPOINTS.md`: `CLAUDE.md:445`; `tests/repo_tests/check_doc_refs.py:22` (path literal in `DEFAULT_DOCS`); `ENTRYPOINTS.md:149` describes that check.
- `EPISODE_HDF5.md` (bare name, no link): `CLAUDE.md:466`; `ENTRYPOINTS.md:5`; `REACH_PORT.md:160,:295`; `rollouts/baselines/ROLLOUT.md:247` (a real link, `../../EPISODE_HDF5.md`); code and docstrings: `robot/.../reach_record.py:6`, `rollouts/libero_sim/rollout.py:111`, `rollouts/real_reach_rollout.py:13`, `rollouts/real_trajectory_rollout.py:5`, `rollouts/residual/reach_residual.py:15`, `rollouts/results_json_to_hdf5.py:9`, `sysid/SYSID.md:244`, `sysid/collect_to_episodes.py:2`, `sysid/excite_panda.py:564`, `sysid/lerobot_to_hdf5.py:7`, `sysid/merge_episodes.py:22`, `viz/cmd_coverage.py:4,:304`, `viz/episode_files.py:3`, `viz/recorder.py:341` (inside an error message string).
- `NEW_DIFFUSION_POLICY_ARCH.md`: link from `TRAIN_AND_EVAL.md:4`; link `../../NEW_DIFFUSION_POLICY_ARCH.md` in `rollouts/libero_sim/LIBERO_SIM.md:21`; `check_layout.py:139` exception keyed by the filename.
- `OSC_TORQUE_STACK.md`: no reference anywhere.
- `REACH_PORT.md`: no reference anywhere. It refers to `EPISODE_HDF5.md`.
- `RIGHT_ARM_RIG_HANDOFF.md`: `rollouts/baselines/ROLLOUT.md:573` ("Preflight per `RIGHT_ARM_RIG_HANDOFF.md`", bare name). Nothing else.
- `STUDENT_INPUT_PARITY.md`: `CLAUDE.md:419` ("`STUDENT_INPUT_PARITY.md` F8", a section name); `robot/lerobot_camera_framos/.../framos.py:317` ("see STUDENT_INPUT_PARITY.md F8"); `rollouts/baselines/rollout_common.py:1227` (inside a CLI `--help` string: "Tier 1/2 checks in STUDENT_INPUT_PARITY.md", section names Tier 1, Tier 2). Section F8 is at `STUDENT_INPUT_PARITY.md:137`.
- `TRAIN_AND_EVAL.md`: `README.md:2` (link); `CLAUDE.md:486`; `ENTRYPOINTS.md:94` (a table cell); `NEW_DIFFUSION_POLICY_ARCH.md:3` (link); `rollouts/libero_sim/LIBERO_SIM.md:640` (link `../../TRAIN_AND_EVAL.md`).
- `docker_instruct.md`: no reference anywhere.
- Section-name references into other docs from notes: `TRAIN_AND_EVAL.md:104,:262`, `NEW_DIFFUSION_POLICY_ARCH.md:37,:486`, `ENTRYPOINTS.md:88` use `LIBERO_SIM.md#...` anchors (all resolve today). `rollouts/baselines/ROLLOUT.md:573`'s "RIGHT_ARM_RIG_HANDOFF.md" has no section.
- Relative links inside the notes that break if the note moves (all written relative to the repo root, as the notes sit there): `ENTRYPOINTS.md:77,:88` (2); `NEW_DIFFUSION_POLICY_ARCH.md:34,:37,:147,:486` (4 into `rollouts/libero_sim/` and the submodule) and `:3`'s sibling `TRAIN_AND_EVAL.md`; `OSC_TORQUE_STACK.md` 16 links into `robot/...`, `tests/control_tests/`, `operate/` (`:42,:110,:118,:159,:172,:217,:279,:349-351,:357-362`); `TRAIN_AND_EVAL.md:4,:104,:262` (3). `EPISODE_HDF5.md`, `REACH_PORT.md`, `RIGHT_ARM_RIG_HANDOFF.md`, `STUDENT_INPUT_PARITY.md`, `docker_instruct.md` have no markdown links (their paths are in backticks). Backtick paths inside moved notes (for example `EPISODE_HDF5.md`'s own mentions, `docker_instruct.md:67`) are still validated by `check_layout` check 5 against the repo root.
- Links into the notes that break on a move: `README.md:2`; `TRAIN_AND_EVAL.md:4`; `NEW_DIFFUSION_POLICY_ARCH.md:3`; `LIBERO_SIM.md:21,:640`; `ROLLOUT.md:247`. `ENTRYPOINTS.md` and the three exception entries in `check_layout.py` are keyed by name or path (`check_doc_refs.py:22`, `check_layout.py:139`).

## 4. Doc checks

See the map for detail. Short form: `check_doc_refs` covers three docs, skips entirely without the multi-fast submodule, fails on a moved doc (`no such doc`), fails on a folder link (`is_file`), ignores anchors and backtick paths, and writes absolute paths. `check_layout` already scans every tracked `.md` (including any new `docs/` folder) for missing repo paths and old names; exceptions are keyed by filename and exact text (`check_layout.py:112-146`). Real broken links today: 1 (`policy/SAIL.md:310`). Into undownloaded submodules: 49 (34 are `check_doc_refs`'s reported problems).

## 5. Handoff findings still true and recorded nowhere else

`REACH_PORT.md` (Sep 2026). Phases 1-2 are built: `real_reach.py`, `real_reach_geometry.py`, `reach_record.py`, `config/reach.yaml`, `rollouts/real_reach_rollout.py`, tests, `viz` page, `replay_goals_in_sim.py` (submodule). Sections 1 and 2 (open uncommitted multi-fast merge, mislabelled commit `a5d0d90`, merge conflict resolutions) describe state that is history; I could not check the submodule. Still true or still useful:
- True and already recorded in code/config: gripper held at `gripper_norm` 1.0 (`reach.yaml:92`); delta envelope assertion (`real_reach.py:93,:113`); `obs_timing: post_period` (`reach_record.py:82`, `EPISODE_HDF5.md:48`); grip-site vs `O_T_EE` offset, 6.9 mm and a rotation, not `sim_alignment.ee_convention` (`real_reach_geometry.py:214`, `reach_record.py:89`); `REPLAY NOT FAITHFUL` (`viz/page_figure.py:448`); no bimanual arm-repel, `keep_out` disabled (`reach.yaml:33-50`).
- True, found only in this note (I found no other copy in the repo): sim replay traps `initialization_noise` default gaussian 0.02 rad per joint and `update_initial_joints` for the nullspace bias (`:341-349`; lives in the multi-fast replay script, unverifiable here); the injected curve must be in sim world (`:370-376`); the pairing principle that the real run samples and sim replays, with the reasons a seed cannot pin both sides (`:305-318`); `plant=` presets replace and do not inherit, and `sysid_2026_08_17` / `sysid_2026_08_20` were already broken (`:89-95`); `reach.py` derives `stiffness_exp_scale` from `kp_limits[1]/kp` instead of the pinned `gain_exp_base` (`:267-270`, latent; submodule file, unverifiable); first hardware diff table (`:382-395`); "turn `cross_coupling_compensation` off for phase 4" (`:300-301`; already the config value today).
- Now false or superseded: `n_segments: 1` as the deliberate choice (`:192-203`) — `reach.yaml:64` is `n_segments: 2`; right-base numbers `[0.669, 0.003, 0.912]` yawed (`:215-216`) versus `world.yaml:34-40`; bounds `0.223..0.488` versus `reach.yaml` `-0.062..0.488`; "Pending" items 1-4 (commit, clearance, dry run, hardware) have no evidence either way; the claude.ai artifact and `~/franka_data/real-reach-port.html` paragraph (`:429-433`) are outside the repo.

`RIGHT_ARM_RIG_HANDOFF.md` (Sep 2026). The code landed (`single_arm_right` profile, `SingleArmRight`, `--rig`; `rig.yaml:18,:54-64`). Findings that still hold and are recorded nowhere else (no hit for any of these terms in other tracked files):
- Franka mode meanings: `UserStopped` = E-stop engaged, `Other` = brakes locked or latched reflex (unlock in Desk), `Idle` = ready; `current_errors` stays empty for the first two; enabling FCI and unlocking are independent (`:39-47`).
- mario's pylibfranka failed to import `libfranka.so.0.18` because the extension's RUNPATH lacked `$ORIGIN`; fixed on the NUC with `patchelf --set-rpath '$ORIGIN:/opt/openrobots/lib'`, backup `.so.bak-20260905`, reverts on any pylibfranka reinstall; `deploy_nuc_server.sh` does not undo it (`:147-166`). Machine state, cannot be verified here.
- FCI is single-client; another user's stack (`~/qirico/panda_control/`) drives the same right arm and conflicts only through that (`:173-193`).
- Payload is unmodelled on both arms; `exposed_set_load` raises on purpose (`pylibfranka_server.py:408-414`, still true) and no payload key exists in `config/`; the 1.8 kg WSG mass is a systematic gravity error the tuning absorbs (`:195-204`). Left arm latched `cartesian_reflex` at 18.86 N with `m_load` 0 and the physical gripper type is in question (`:205-221`); `arms.yaml` says `franka_hand` for both.
- The venv is at `~/franka_ws/.venv`, not `~/.venv` (`:169-171`); `README.md:67` and `setup_workstation.sh` already say `.venv` under the repo; I found no `~/.venv` in tracked files.
- Robot-class naming is load-bearing for LeRobot dispatch: `SingleArmRightConfig` in `config_single_arm_right.py` needs `SingleArmRight` in `single_arm_right.py` (`:135-141`; files exist).
- mario runaway `kworker/0:*+pm` threads (`:222-227`), time-dated hardware observation, probably transient.
- Preflight command and Desk port-443 rule (`:243-265`): `open_fci.sh` does use port 443 with `sudo` (`open_fci.sh:22`).
- Pending items and the "Hardware state" block are dated and no longer facts.

## 6. NUC start, deploy, and the single-arm rig vs README

See the table in the map. Current procedure per code: power boxes, unlock and enable FCI in Desk (reach Desk with `operate/open_fci.sh <mario|luigi|left|right>`, port-forward on 443, or `bringup.sh`'s Chrome windows); on the workstation run `operate/deploy_nuc_server.sh <mario|luigi> [--no-restart]` which copies the server files, generates `nuc_control_config.py`, writes `~/run_server.sh`, kills old servers on the arm's two ports, and starts it detached with logs at `~/pylibfranka_server.log` (`deploy_nuc_server.sh:20-145`); stop with `operate/kill_nuc_server.sh`. README says `./start_control.sh` on the NUCs; `bringup.sh` agrees with README. Which one is right on the live NUCs cannot be known here; CLAUDE.md and the deploy script say the deploy path.

## 7. `panda_control`

A stray gitlink (mode 160000, `abe5e10`) with no `.gitmodules` entry, empty folder; it breaks `git submodule status` (`fatal: no submodule mapping ...`). No tracked code, config, test, `Dockerfile`, `pyproject.toml` or script uses the folder; every text hit is about the external repo `tsrobcvai/panda_control`. `git rm panda_control` is safe. `check_layout` already ignores it.

## Things that matter for this change

- Moving any of the nine notes: update the 5 inbound links above, the `check_doc_refs.py:22` and `check_layout.py:139` literals, and the notes' own repo-root-relative links (30 or so); backtick names in code (`EPISODE_HDF5.md` in about 14 files, `STUDENT_INPUT_PARITY.md` in 2) are not checked by anything, so they will rot silently.
- Widening `check_doc_refs` to all docs: the 34 problems are submodule-only, but `policy/SAIL.md:310` fails for real, two folder links fail the `is_file` test, and `SAIL`/`BSPLINE` link to submodule paths with `#L` fragments the check cannot verify here. The multi-fast gate in `run_all.py:88` would also skip the whole check for every doc; splitting it per link target is a change to the test, which is in scope only as "link check covers every current document".
- The `check_layout` exception list is keyed by filename and exact text; rewriting `README.md`, `CLAUDE.md`'s tree or `NEW_DIFFUSION_POLICY_ARCH.md` can orphan or trigger entries, and any new top-level doc folder other than `docs/plans` and `docs/maps` is scanned.
- CLAUDE.md contradicts config in three places (`world.yaml` table heights, `cross_coupling_compensation`, camera count); rewriting must not copy the old numbers as rules, and the rules themselves (not the numbers) are what the idea says to keep.

## Not looked at

Bodies of `ENTRYPOINTS.md`, `EPISODE_HDF5.md`, `TRAIN_AND_EVAL.md`, `NEW_DIFFUSION_POLICY_ARCH.md`, `config/README.md`, `policy/README.md`, `runs/README.md`, `tests/README.md`, the method guides and teleop readmes (links and paths only); flags of the README's rollout commands; items 4, 6, 11, 12, 19, 22, 26, 30, 31 in the rules list above were not audited against code; whether the 34 `LIBERO_SIM.md` line links land correctly; the NUCs; the submodules; git history of the README passwords (still present in history, per the idea this is the user's to handle). No password value appears in this file or the map.
