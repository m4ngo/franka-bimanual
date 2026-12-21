# Student-Policy Input Parity: Sim (multi-fast) vs Real (rollouts/residual)

Reference for verifying that the CrossAttentionPolicy residual (student) sees
identical inputs in sim training/eval and in real deployment. Motivated by
sim2real failures larger than dynamics error alone can explain; the goal is to
rule out input-contract bugs (frame leaks, channel misordering, unit errors)
systematically rather than one at a time.

Sim-side citations refer to the multi-fast submodule (`sysid/multi-fast/`) as it
was on 2026-07-19. They were not re-checked when this note moved (the submodule is
not downloaded in every checkout): re-verify them there before acting on them.
Citations name files and functions and carry no line numbers, which drift (the
old ones no longer pointed at the code they named). The proprio orientation-frame fix (`--raw-proprio` in
`rollouts/residual/run_reach.py`, 45.03° / 6.9 mm sim-convention correction) is in.

---

## 1. The input contract

`CrossAttentionPolicy.forward(point_cloud, proprio, base_action)`
(`sysid/multi-fast/utils/distill/policy.py`). All float32. Each cross-attention
token = `[base_action_step(7), waypoint_xyz(3), proprio(17)]` — note proprio
(including absolute eef_pos) enters EVERY token raw.

### 1a. proprio (17,), or (18,) with a running gripper sum

Sim concat order = `proprio_keys` order (`cfg/distill/train.yaml:69`,
`utils/distill/dataset.py`). `policy.py` asserts slots 0:3 are eef_pos.

| slot | sim (training) | real (`run_reach.py`, `_infer_chunk`) | parity |
|---|---|---|---|
| 0:3 | `robot0_eef_pos` — EE-site pos, sim WORLD frame, raw meters | fk pos + sim-convention correction, world frame via calibration (`proprio_frame="world"`) | frame ORIGIN unverified — see finding F5 |
| 3:7 | `robot0_eef_quat` — xyzw, world frame | fk quat + 45° hand-body correction, world-rotated | fixed by `--raw-proprio` commit; verify numerically (Tier 3) |
| 7:9 | `robot0_gripper_qpos` — TWO finger joint positions, METERS (≈ ±0.02–0.04) | `split_gripper` = `(g, −g)`, g = r_gripper × 0.04 m (Panda hand on rig; measured width over `gripper.franka_hand.open_width_mm`) | F3 fixed 2026-07-19. Open and closed match sim; between them the real value is width/`open_width_mm`, so a held object reads wider than in sim, which divides by 80 mm |
| 9:11 | `controller_state` = `[damping_norm, kp_norm]`, log-normalized, [0,0] at defaults (`utils/envs/robomimic.py`) | `[prev_kd, prev_kp]` — last-applied normalized gain actions (= sim convention) | F2 fixed 2026-07-19 |
| 11:17 | `robot0_eef_vel` — MEASURED world-frame twist | `J(q) @ dq` measured twist, rotated to the proprio frame | F4 fixed 2026-07-19 |
| 17 | `gripper_offset`, only for checkpoints trained with `gripper_running_sum` | `env_wrapper.GripperSum.offset` at the observed step | same arithmetic, see [MULTIFAST_GRIPPER_SUM.md](MULTIFAST_GRIPPER_SUM.md) |

No normalization or noise is applied to proprio in the student pipeline
(train-time z-rotation augment co-rotates pos/quat/vel about world z only).

### 1b. point_cloud (N, 3)

| aspect | sim | real |
|---|---|---|
| source | rendered MuJoCo depth, cams `[agentview ×3 perturbed views, robot0_eye_in_hand]`, one view sampled per training step | 2 FRAMOS D415e scene cams (no wrist depth) |
| frame | camera → world via stored extrinsics (`dataset.py`) | world via chessboard calibration |
| crop | axis-aligned BOX, half_extent 0.4 m around eef (`pointcloud.py`) | world-axis-aligned BOX around eef, half-extent `depth_crop_radius_m` (`framos.get_cropped_point_cloud`, called from `bimanual_franka.py`) — F8 |
| count | 4096 stored → 2048 random subsample at train (eval ~4096) | 2048, fixed per-camera quota |
| centering | `center_on_eef: True` (train.yaml) — subtract world eef_pos | from `ckpt["data_kwargs"]`, enforced in `_prepare_pcd` (F6 fixed 2026-07-19) |
| rgb | dropped (`use_rgb: False`) → xyz only | xyz only |

### 1c. base_action (70,) = 10 steps × 7

Both sides: `[dx, dy, dz, drx, dry, drz, grip]` per step, normalized [-1,1]
(pos ±1 = ±0.05 m, rot ±1 = ±0.5 rad axis-angle), gains never included.
Real builds it in `env_wrapper.chunk_to_relative`: the base's absolute pose
targets minus the anchor (the measured pose at the observation the base
inferred on), position/0.05, rotation as the rotvec of target·anchor⁻¹ /0.5,
gripper passed through -- chunk-start-relative, the reach path's convention
(`reach_residual.chunk_poses` inverted). The dump carries `anchor_pos` /
`anchor_quat` next to `base_chunk_raw` so the sim-side recomputation (A1) can
be redone for this form; the delta-form recomputation in
`sysid/multi-fast/scripts/sysid/test_student_io_parity.py` predates it. Open items:
gripper sign convention match; rotation FRAME (sim world-frame axis-angle vs
real base-frame composition — z-yaw absorbed by train augment, tilt is not).

### 1d. Output (5 steps × 9) and downstream handling

Per-step order (variable impedance): **`[damping, stiffness, dx, dy, dz,
drx, dry, drz, grip]` — DAMPING FIRST** (SB3 `fast/utils.py`,
`dataset.py`, `inference.py`). No tanh/clip inside the model.

| step | sim (`StudentPredictor.predict_diffused`) | real |
|---|---|---|
| clip | gains ±0.5, residual ±0.2 | same constants (`policy_wrapper.py`, `ResidualPolicy.gains_mag` / `residual_bound`, from `residual.gains_mag` / `residual.residual_mag` in `config/policy.yaml`) |
| combine | `clip(base + residual, −1, 1)` | residual headroom-clipped so executed total == sim's clip (F7 fixed 2026-07-19) |
| gains | `[damping, kp]` → env exp-maps | `kp = res[0]; kd = res[1]` — **F1: reads damping as kp** |

---

## 2. Findings (ranked)

- **F1 — residual gain channels swapped** — FIXED 2026-07-19: robot stiffness
  was driven by the student's damping output. `run_reach.py` now reads
  `kp = res[1]` (stiffness), `kd = res[0]` (damping; inert on this stack but
  kept in the right channel for logging/parity). Ordering verified first-hand
  at three sim sites: SB3 `fast/utils.augment_controller_action` prepend,
  `inference.py` gains clip `[:2]`, env wrapper `action[0]=damping,
  action[1]=stiffness`.
- **F2 — proprio gain slots wrong convention + order** — FIXED 2026-07-19:
  slots 9:11 now carry `[prev_kd, prev_kp]` — the last-applied normalized gain
  actions, which equal sim's log-normalized `[damping_norm, kp_norm]` exactly
  (the log-normalization inverts the env's exponential gain mapping; 0,0 at
  defaults, matching the reset state). The dead `"gains"` obs key was removed.
  Caveat: on real, the damping channel reports the *commanded* value; the
  plant ignores it (kd inert) — same numbers as sim sees, different physics.
- **F3 — gripper qpos units** — FIXED 2026-07-19: the rig now carries the
  Franka Panda hand (swapped back from the WSG for sim consistency), so
  `split_gripper` converts the normalized [0,1] width obs to Panda finger qpos:
  `g = r_gripper * 0.04` m, slots 7:9 = `(g, -g)`. An open or closed hand matches
  robosuite's `robot0_gripper_qpos`; in between, see slot 7:9 above.
- **F4 — eef_vel** — FIXED 2026-07-19: proprio slots 11:17 now carry the
  MEASURED twist `J(q) @ dq` (analytic Jacobian recomputed per call, measured
  joint velocities), rotated into the proprio frame (world by default) via
  `env_wrapper.measured_ee_twist_world`. Replaces the commanded `O_dP_EE_d`
  hack (direct measured-EE-vel reads return zeros on this franky build).
  Validated against finite-difference of franka_fk to ~1e-6 across random
  configs; rest state gives exact zeros. On-robot sanity check still pending
  (compare against numerical diff of consecutive measured poses during
  motion). sysid.py recordings still log the firmware d-variant — separate
  contract, unchanged.
- **F5 — world-frame origin** — MEASURED + FIXED 2026-07-19: the Tier-2 audit
  found real proprio z fully outside training support (real world origin sits
  ON the table, yawed 224.3° vs the base; sim world: base at (-0.6, 0, 0.912),
  identity yaw, table at z=0.905 → ~0.9 m z offset, the load-bearing part
  since train-time z-rotation augmentation gives yaw-equivariance but never
  moves z). Fix: constant SE(3) `to_sim_world_{pose,twist,points}` in
  env_wrapper (yaw from the calibration quat; xy anchors base→sim base; z
  anchors TABLE→sim table, chosen over base-anchoring because the rigs'
  base-to-table geometry differs ~13 cm and table-anchoring centers task
  heights in the training bulk). Applied to proprio pose + twist + cloud
  together in run_residual's world path; `--raw-proprio` disables. Offline
  prediction on the 2026-07-19 dumps: all proprio FLAGs clear (z median
  1.024 vs train [0.449..1.179]). Verify by re-dump + Tier-2 re-audit.
- **F6 — `center_on_eef` hardcoded** — FIXED 2026-07-19: `ResidualPolicy` now
  reads center_on_eef, num_points, use_rgb, crop_half_extent from
  `ckpt["data_kwargs"]` and enforces them in `_prepare_pcd` (crop -> resample
  -> center, matching the sim dataset order; with-replacement resample when
  short). use_rgb=True checkpoints fail loudly at load (real cloud is
  xyz-only). Resolved values + frame/proprio_keys logged at load.
- **F7 — missing final clip** — FIXED 2026-07-19: the residual is clipped to
  the base's remaining headroom (`res_eff = clip(b + r, -1, 1) - b` per
  normalized channel) so the executed total equals sim's
  `clip(base + residual, -1, 1)` in all cases, including base channels
  already outside the envelope. Applied on the execution path and mirrored in
  the recorder's total-trajectory viz; gripper sum clipped to [-1, 1].
  Fuzz-tested: executed total == sim's clipped total over random b/r.
- **F8 — crop geometry**: PARTIALLY FIXED 2026-07-19 — real capture now uses
  sim's world-axis-aligned box (half-extent `depth_crop_radius_m`) via a
  circumscribed-ball camera-frame prefilter + exact world L-inf test in
  `framos.get_cropped_point_cloud` (verified: box-exact, corners captured,
  brute-force reference match under rotated extrinsics). STILL OPEN: per-camera
  quota vs sim's single-sampled-view, and no real wrist-view analogue —
  quantify via the Tier 2 cloud block (chamfer + support stats) before acting.

- **F9 — gripper residual clip mismatch** (found 2026-07-19 while speccing the
  parity scripts): sim eval clips channels 2:9 (pose AND grip) to
  ±residual_mag; real clipped grip to ±`_RESIDUAL_MAG`, which was 1.0 then. Now
  `_RESIDUAL_MAG` in `env_wrapper.py` is read from `residual.residual_mag` in
  `config/policy.yaml`, and `ResidualPolicy` clips channels 2: (grip included) to
  `residual_bound`, which is that value, or the checkpoint's `teacher.residual_mag`
  when it has one. Check the config key matches the checkpoint's sim value.

Status as of 2026-07-19 (not re-run since): F1-F7 fixed (F5 pending re-dump
verification); F8 box crop in place, and the Tier-2 audit showed clouds within
training scene-variation (real↔train chamfer 0.170 < train↔train baseline
0.200); F9's constant is now config-driven (see above); Tier-1 found no
|grip|>0.2 events in the 2026-07-19 dumps. Update this list as fixes land.

---

## 3. Verification plan

### Tier 0 — contract fixes + pin
Fix F1–F4, F6, F7. Add a `test_student_input_parity.py` (not written yet; no such
file exists) asserting channel
order/scales/conventions of the real wrapper against constants imported from
multi-fast (companion to `test_controller_parity.py`), so the contract cannot
drift silently again.

### Tier 1 — golden-bundle cross-inference (no robot; the decisive test)
Ground truth = distill HDF5s (`data/demo_i/{obs/*, base_action, actions}`)
plus ckpt `data_kwargs`.
1. Drive the same demo rows through BOTH preprocessing paths (multi-fast
   `DistillDataset`/`StudentPredictor` vs real `ResidualPolicy.infer` fed a
   reformatted `residual_obs`). Assert the three forward() tensors match to
   ~1e-6, then outputs.
2. Reverse direction: `--dump-obs` flag in `run_residual.py` saving every
   `residual_obs` bundle (+ ckpt SHA) to npz; replay through multi-fast eval
   preprocessing; diff.
Any wrapper bug becomes a deterministic per-channel diff.

### Tier 2 — per-channel distribution audit
Script computing per-channel stats/histograms of chunk (70,), proprio (17,),
and cloud summaries (per-axis extents, points-in-crop, table-plane distance)
over (a) training HDF5s, (b) dumped real bundles. Flag any channel whose real
values fall outside the train p1–p99 envelope. This is the systematic
detector: it catches F3/F5-class bugs immediately, including future ones.

### Tier 3 — matched-state + modality-swap probes
1. Matched state: set sim robot q = real homed q (sysid teleport mechanism),
   capture both bundles, diff channel-by-channel — catches state-dependent
   issues (FK conventions, calibration).
2. Modality bisection: sim eval with real-recorded clouds (and vice versa);
   `zero_residual` / `disable_pcd` ablations on both sides. If performance
   tracks one swapped modality, the remaining gap lives there.

Order of execution: Tier 0 (F1–F3 first — hours, likely largest win) →
Tier 1 harness (validates the fixes) → instrument + Tier 2 → Tier 3.

---

## 4. Pointers

- Real: `rollouts/residual/run_reach.py` (obs assembly in `_infer_chunk`),
  `rollouts/residual/run_residual.py` (entry point),
  `rollouts/residual/policy_wrapper.py` (`ResidualPolicy`),
  `rollouts/residual/env_wrapper.py` (scales, `current_ee_pose`,
  `chunk_to_relative`, `split_gripper`),
  `robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/bimanual_franka.py`
  (point cloud, world calibration `_r_robot_in_world`),
  `robot/lerobot_camera_framos/lerobot_camera_framos/framos.py` (`get_cropped_point_cloud`).
- Sim: `sysid/multi-fast/utils/distill/{policy,dataset,inference}.py`,
  `sysid/multi-fast/utils/envs/{robomimic,libero,pointcloud}.py`,
  `sysid/multi-fast/cfg/distill/{train,collect,eval}.yaml`.
- Checkpoint contract: `ckpt["model_init_kwargs"]` (architecture) and
  `ckpt["data_kwargs"]` (preprocessing) — eval must reconstruct preprocessing
  from `data_kwargs`, never hardcode.
- Related: [`sysid/SYSID.md`](../../sysid/SYSID.md) (dynamics fitting pipeline),
  [`robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md`](../../robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md)
  (action path).
