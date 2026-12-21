# Coverage: old CLAUDE.md against the new one

Old text: `git show af31875:CLAUDE.md` (800 lines). New: `CLAUDE.md` (286 lines). Item numbers are
MAP.md section 2. "CLAUDE.md:N" means a line in the new file. A second document is named where the
reasoning moved. "Corrected" means the Spec 1 corrections or a check against config or code
changed the statement; the evidence is in the last table.

## The 37 rules

| # | Rule | New CLAUDE.md line | Reasoning now in |
|---|---|---|---|
| 1 | Never commit data into the repo | CLAUDE.md:21, :227-228 | runs/README.md |
| 2 | NUC server on CPUs 0-1, control child under `chrt -f 80`, deploy script; `start_control.sh` superseded | CLAUDE.md:111-113, :131-135 (corrected: `bringup.sh` still starts it) | OSC_TORQUE_STACK.md, "Placement rules and what runs where" |
| 3 | Three placement rules | CLAUDE.md:114-118 | OSC_TORQUE_STACK.md, "Placement rules and what runs where" |
| 4 | `config/*.yaml` is the single source | CLAUDE.md:64-66 | config/README.md |
| 5 | `tuning:` is where you tune; directional friction; `torque:` is the law; `default_kp` 150 | CLAUDE.md:94-103 | config/README.md ("`tuning:` is the tuning surface"), OSC_TORQUE_STACK.md |
| 6 | Read config through `franka_config` / `_config.sh` | CLAUDE.md:67-69 | config/README.md ("Reading it") |
| 7 | Config quaternions are wxyz | CLAUDE.md:80-82 | config/README.md |
| 8 | Poses are `<child>_in_<parent>`; base pose never inverted | CLAUDE.md:83-84 | config/README.md |
| 9 | Floor-origin world, table, brake plane, bases, extrinsics lift | CLAUDE.md:85-90 (corrected: key names, brake plane above the table on purpose) | config/README.md ("World is floor-origin") |
| 10 | Homes only in `config/home_poses/*.json` | CLAUDE.md:74 | config/README.md |
| 11 | Dataclass fields default from YAML via `default_factory` | CLAUDE.md:70-71 | config/README.md |
| 12 | A constant defined twice is a bug | CLAUDE.md:72-73 | config/README.md |
| 13 | NUC gets `torque:` as `nuc_control_config.py`; redeploy after a gain change | CLAUDE.md:131-134 | OSC_TORQUE_STACK.md, "Getting config onto the NUC"; config/README.md |
| 14 | Six editable packages plus repo root; layout | CLAUDE.md:32-45, :55-58 (corrected: `runs` is in the packaged root, `runs/` and `docs/` in the tree) | robot/README.md |
| 15 | Kin cache bound always trips; anchor via `send_action(anchor=...)` | CLAUDE.md:182-185 | OSC_TORQUE_STACK.md, "Cached state first" |
| 16 | Tuples, not lists, over RPyC | CLAUDE.md:125-126 | OSC_TORQUE_STACK.md, "NUC-Side Server" |
| 17 | Server keeps its `SlaveService` base | CLAUDE.md:125 | OSC_TORQUE_STACK.md, "NUC-Side Server" |
| 18 | Control module constraints: column-major, analytic Jacobian, rate limit, 500 Hz, write before compute, recovery | CLAUDE.md:119-122 (write-before-compute at :118) | OSC_TORQUE_STACK.md, "Placement rules and what runs where" |
| 19 | Only the creator unlinks the shm block | CLAUDE.md:127-128 | OSC_TORQUE_STACK.md, "NUC-Side Server" |
| 20 | `osc_torque_controller.py` numpy-only; `lambda_rcond` pinned at 0.0 in parity | CLAUDE.md:129-130, :166-170 | OSC_TORQUE_STACK.md; tests/README.md |
| 21 | `safety.py`: pure clamps, world frame, sphere, `JOINT_POS` and `home()` unscreened, no arm-repel | CLAUDE.md:150-153 | OSC_TORQUE_STACK.md, "Safety before dispatch" |
| 22 | Action schema; `EE_DELTA` rebuilt from the current pose, clip then fudge; `goal_ori` latch | CLAUDE.md:176-181 | OSC_TORQUE_STACK.md, "The three control modes" |
| 23 | Gain base pinned at 10.0; gripper is absolute | CLAUDE.md:104-107, :186-188 | OSC_TORQUE_STACK.md, "Gain remapping" and "`EE_POS`" |
| 24 | Camera keys `cam_N`; failures degrade to `blank_frame()` | CLAUDE.md:209-210 (corrected: seven cameras) | robot/README.md, "Rig profiles" |
| 25 | Rig profiles; read `robot.config.rig_profile` | CLAUDE.md:211-215 (corrected: default is `single_arm_right`) | robot/README.md, "Rig profiles"; config/README.md |
| 26 | Bimanual teleop is two single-arm instances; `l_`/`r_` keys | CLAUDE.md:202-205 | robot/README.md, "Teleop stack" |
| 27 | Seed an integrating leader; device mounting matrices; deflection within `output_max` | CLAUDE.md:194-201 | robot/README.md, "Teleop stack" |
| 28 | Camera rules: 8x capture and drain, fps snap, voxel filter, table filter on `surface_m`, import guard | CLAUDE.md:218-223 | robot/README.md, "Camera stack" |
| 29 | Leader and control mode are one decision (`MODES`); EE_POS has no delta envelope; seed gap in `spacemouse_teleop.sh` | CLAUDE.md:189-197 | robot/README.md, "Teleop stack"; OSC_TORQUE_STACK.md, `EE_POS` |
| 30 | Never hardcode constants; tuples over lists | CLAUDE.md:64-66, :125-126 | config/README.md |
| 31 | The law runs on the NUC, the goal is set here; redeploy | CLAUDE.md:139-141 | OSC_TORQUE_STACK.md, "Placement rules and what runs where" |
| 32 | Exactly three limit layers; `cross_coupling_compensation` and `lambda_rcond` are not layers; flange-walk and authority figures | CLAUDE.md:142-149, :159-170 (corrected: compensation is off in config today) | OSC_TORQUE_STACK.md, "The three limit layers" and "Operational-space mapping" |
| 33 | Pure `safety.py` transforms; one thread pool per subsystem; `l_`/`r_` prefixes | CLAUDE.md:150-151, :154-155, :203 | OSC_TORQUE_STACK.md; robot/README.md |
| 34 | No emojis, no extra docs | CLAUDE.md:3-6 | n/a |
| 35 | Data outside the repo; dated run folders with a manifest; rollouts filed under the training dataset; baselines in own interpreters | CLAUDE.md:225-235, :239-241 | runs/README.md, "Rollouts and trained policies" |
| 36 | `run_all.py`; unregistered checks fail; run `control_tests` after touching named files; structural tau test; knob pinning; sin-based `orientation_error`; safety bypassed in parity tests | CLAUDE.md:252-275 (corrected: `runs_tests` in the layer list) | tests/README.md, "Control tests" |
| 37 | Debugging rules: not `uncouple_pos_ori: false`; `set_tuning` raises; redeploy for gain changes | CLAUDE.md:156-158, :123-124, :131-134, :283 | docs/TROUBLESHOOTING.md |

## Every old heading

| Old heading (old line) | Where its content went |
|---|---|
| `# CLAUDE.md` intro (1-13) | CLAUDE.md:8-15 ("What this is"), README.md pointer kept |
| `## Preferred writing style.` (3) | CLAUDE.md:3-6; the "no emojis, no extra docs" convention (old 615) joined it |
| `## Hardware topology` (15) | CLAUDE.md:17-28. Addresses not repeated: `config/arms.yaml`, `cameras.yaml`. The NUC server and placement paragraph went to CLAUDE.md:109-135 and OSC_TORQUE_STACK.md |
| `## Central configuration` (58) | CLAUDE.md:62-90, :92-107; detail in config/README.md |
| `### Getting config onto the NUC` (122) | CLAUDE.md:131-134; full text in OSC_TORQUE_STACK.md, "Getting config onto the NUC" |
| `## Package layout` (138) | CLAUDE.md:30-58; one line per folder; `runs/` and `docs/` added |
| `## Robot stack` (179) | Module-by-module text merged into OSC_TORQUE_STACK.md ("Other Modules in the Package", "NUC-Side Server", "Safety before dispatch"); rules at CLAUDE.md:109-172 |
| `### Robot action schema` (295) | OSC_TORQUE_STACK.md ("The three control modes", "Gain remapping"); rules at CLAUDE.md:176-188. The rig-profile paragraph is at CLAUDE.md:211-215 and robot/README.md |
| `## Teleop stack` (360) | robot/README.md ("Teleop stack"); rules at CLAUDE.md:189-205 |
| `## Camera stack` (403) | robot/README.md ("Camera stack"); rules at CLAUDE.md:209-223 |
| `## Scripts` (442) | The table is in docs/ENTRYPOINTS.md. Rows it lacked were added (new sections "Setting up, deploying and checking the rig" and "Training, baselines and clusters", plus single-arm teleop, `viz coverage` and the residual-executor check). The "leader and mode are one decision" table is in robot/README.md. Not repeated: CLAUDE.md:243-250 holds only the commands |
| `## Conventions worth following` (546) | Rules at CLAUDE.md:62-241; limit-layer reasoning in OSC_TORQUE_STACK.md; run and rollout filing in runs/README.md |
| `## Tests` (656) | CLAUDE.md:252-275; detail in tests/README.md ("Control tests") |
| `## When something breaks` (731) | docs/TROUBLESHOOTING.md; three examples at CLAUDE.md:283-286 |

## Statements found false or stale against code or config, and what was done

| Old statement | Evidence | Treatment |
|---|---|---|
| "Six GigE cameras (4x ARV, 2x FRAMOS)" (old 28) | `config/cameras.yaml` defines `cam_1` to `cam_7`; `cam_7` (FRAMOS) is the depth camera of `single_arm_right` (`config/rig.yaml`) | Dropped. CLAUDE.md:25 says seven |
| Right arm has a Schunk WSG at `192.168.2.20` (old 23-24) | `config/arms.yaml` right arm: WSG lines are commented out, `gripper.kind: franka_hand` | Dropped. CLAUDE.md:22-24 says the kind is read from `arms.yaml` |
| Table top 0.905, brake plane "height_m" values (old 105-110) | `config/world.yaml`: `surface_m: 0.945`, `height_m: 1.03` (its comment still says 0.905) | Key names only (CLAUDE.md:85-90); config/README.md says trust keys, not comments |
| "The franky/net_franky `start_control.sh` is superseded" without qualification (old 36) | `operate/bringup.sh` still launches it (map, `bringup.sh:3,:99`) | Kept the rule (deploy with `deploy_nuc_server.sh`) and added the warning, CLAUDE.md:134-135 |
| `cross_coupling_compensation` is "the fix", "leave it on" (old 747-757) | `config/control.yaml`: `cross_coupling_compensation: false`, while the nearby `uncouple_pos_ori` comment says "TRUE, with cross_coupling_compensation below" | CLAUDE.md:159-165 says it is off today, what turning it on does, and to keep it off for sim-trained policies |
| Single-arm rig is `single_arm_franka` (old 350-358) | `config/rig.yaml`: `default_single_arm_profile: single_arm_right` | Corrected, CLAUDE.md:211-215 |
| Packaged root excludes `runs`; layer list without `runs_tests` (old 140-178, 667) | `pyproject.toml:190` includes `runs*`; `tests/` has `runs_tests/` | Corrected, CLAUDE.md:55-58, :257-259 |
| "`send_action` reuses the cached snapshot" (old `OSC_TORQUE_STACK.md`, "Cached state first") | `config/control.yaml` `observation.kin_cache_max_age_s` comment: the bound always trips (0.005 s) | Rewritten in OSC_TORQUE_STACK.md; the CLAUDE.md rule was already right |
| Measured `lambda_rcond` figures: "4974 Nm unconditioned and 125 Nm at rcond 0.005, 4.7x to 1.4x" (old 600-604) | `config/control.yaml`'s `lambda_rcond` comment gives 622 Nm at rcond 0 and 126 Nm at 0.01 and 2.3x to 1.0x at sigma_min(J) 0.030; its 4974 Nm and 4.7x belong to `uncouple_pos_ori: false` (in the table under `cross_coupling_compensation`). The two sets are not reconciled | Corrected in verification 1: OSC_TORQUE_STACK.md now gives the config figures (622 Nm, 126 Nm, 2.3x to 1.0x); the 4974 Nm and 4.7x figures stay with `uncouple_pos_ori: false` |
