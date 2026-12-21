# multi-fast: add the residual's gripper up every frame

Changes for [multi-fast](https://github.com/ecai-uw/multi-fast) and its `stable-baselines3`
submodule, written to be handed to an agent working in those repos. The arm side is already in this
repo (`GripperSum` in `rollouts/residual/env_wrapper.py`). It switches on for checkpoints stamped
`gripper_running_sum`, which these changes write.

## Why

The base commands the gripper at -1 (open) or +1 (close), and both robosuite and the arm act on
which side of 0 the command falls. The residual adds at most `residual_mag` (0.2), or up to 1.0 on
the last step of a chunk with `cumulative_residual`. Neither gets past 0, so the residual has no say
over when the gripper opens or closes.

## The rule

Every executed frame:

    offset  = clip(offset + residual, -1 - base, 1 - base)
    command = base + offset

- `base` is exactly -1, 0 or +1. robosuite's `PandaGripper` reads only the sign, so taking the
  sign of the base changes nothing for the base alone.
- At 0.2 a frame the residual overrules the base on the 6th frame, 0.3 s at 20 Hz.
- The offset carries across chunks and resets with the episode. Only executed frames count.
- The clip stops wind-up. When the base switches to what the residual already forced, the offset
  returns to 0.
- The residual sees the offset as a new observation, `gripper_offset` (1 value, -2 to 2). The next
  command depends on it, so the critic needs it too.
- Position, rotation and gains combine as before.

## How it works in the code

`ResidualPolicyWrapper.step` runs once per executed frame, so the sum lives there. It receives only
`base + residual`, and gets the two back by rounding: the base is a whole number and the residual is
under 0.5. For that to work, the composed gripper slot must hold one frame's residual (no cumsum
along the chunk) and must not be clipped. `get_final_action` and `StudentPredictor` do this only
when the setting is on.

## Apply

Do these in order. The patches are at the end of this file.

1. In `stable-baselines3` (ecai-uw/stable-baselines3-fast, `master`, written against `c8a1c35`):
   apply patch 1, commit and push.
2. In `multi-fast` (branch `sysid-testing`, written against `bf60e0f`, the commit franka-bimanual
   pins): apply patch 2. Commit it with the `stable-baselines3` submodule moved to the commit from
   step 1, and push to `sysid-testing`.
3. Run the check: `python scripts/distill/test_gripper_running_sum.py` prints `PASS`.
4. In franka-bimanual, move the `sysid/multi-fast` submodule to the new commit. It pins a commit, so
   pushing to the branch does not move it.

If a hunk no longer applies, make the same edit by hand and keep the rule above exactly: the arm
runs the same arithmetic.

## Train with it

Off by default. Checkpoints trained without it keep working and cannot be resumed with it on, since
the observation and the action's meaning both change. Train the teacher and the student again:

    # teacher: FAST adds gripper_offset to the residual's observations itself
    python train_fast.py ... policy.gripper_running_sum=True

    # student data and student: record and feed the offset too
    python collect_distill_data.py ... 'distill.proprio_keys=[robot0_eef_pos,robot0_eef_quat,robot0_gripper_qpos,controller_state,robot0_eef_vel,gripper_offset]'
    python train_distill.py ... 'data.proprio_keys=[robot0_eef_pos,robot0_eef_quat,robot0_gripper_qpos,controller_state,robot0_eef_vel,gripper_offset]'

`eval_distill.py` takes the setting from the student's checkpoint. Leave it off for reach, which has
nothing to grasp. `compare_base_vs_student.py` builds its own `StudentPredictor` without the
teacher's settings, so it does not support these students yet.

Two things to look at in training:

- The gripper residual now has real effect, so exploration noise can open or close the hand. If early
  training drops objects, lower `residual_mag` before anything else.
- The real hand opens to 40 mm and sim to 80 mm. The arm reports open as fully open
  (`robot0_gripper_qpos` 0.04), as sim does, so a held object reads twice as wide as the same object
  in sim: 25 mm gives 0.025 on the arm and 0.0125 in sim. The patches do not change this.

## What was tested

With robosuite and mujoco stubbed out: the check script; numpy and torch composition agreeing; and
the sim wrapper sending the same commands as the arm's `GripperSum` over random bases and residuals,
for both `cumulative_residual` settings, both clip bounds and chunks cut short. Not tested: a real
simulator run, or training.

## Patch 1: stable-baselines3

```diff
diff --git a/stable_baselines3/fast/fast.py b/stable_baselines3/fast/fast.py
index f5e24bc..093b029 100644
--- a/stable_baselines3/fast/fast.py
+++ b/stable_baselines3/fast/fast.py
@@ -387,6 +387,14 @@ class FAST(OffPolicyAlgorithm):
         # and auto-included here (symmetric with how the residual action space grows by +2).
         rl_obs_meta = self.cfg.policy.observation_meta
         rl_low_dim = list(rl_obs_meta.low_dim_keys)
+        gripper_running_sum = bool(self.cfg.policy.get("gripper_running_sum", False))
+        if gripper_running_sum:
+            # The env splits base + residual by rounding, so a step must stay under half.
+            if self.residual_mag >= 0.5:
+                raise ValueError(f"gripper_running_sum needs residual_mag < 0.5, got {self.residual_mag}")
+            # How far the residual has already pushed: without it the state is not Markov.
+            if "gripper_offset" not in rl_low_dim:
+                rl_low_dim.append("gripper_offset")
         if self.policy_impedance_mode == "variable":
             rl_low_dim.append("controller_state")
         rl_obs_spaces = {}
@@ -416,6 +424,7 @@ class FAST(OffPolicyAlgorithm):
             ),
             cumulative_residual=bool(self.cfg.policy.get("cumulative_residual", False)),
             mask_rotation=bool(self.cfg.policy.get("mask_residual_rotation", False)),
+            gripper_running_sum=gripper_running_sum,
             chunk_size=self.chunk_size,
             diffusion_act_dim=self.action_dim,
             rl_single_step=self.rl_single_step,
diff --git a/stable_baselines3/fast/policies.py b/stable_baselines3/fast/policies.py
index 0c48f40..b98bdf5 100644
--- a/stable_baselines3/fast/policies.py
+++ b/stable_baselines3/fast/policies.py
@@ -115,6 +115,7 @@ class ResidualSACPolicy(SACPolicy):
         composed_action_bound: float = 1.0,
         cumulative_residual: bool = False,
         mask_rotation: bool = False,
+        gripper_running_sum: bool = False,
     ):
         self.policy_type = policy_type
         # Bound on the COMPOSED action (base + residual), not on the residual --
@@ -151,6 +152,11 @@ class ResidualSACPolicy(SACPolicy):
         # Masks the residual rather than the composed action, so a nonzero base
         # rotation still passes through.
         self.mask_rotation = bool(mask_rotation)
+        # The env adds the gripper residual up over executed frames (multi-fast's
+        # ResidualPolicyWrapper). It reads the residual back out of base + residual, so
+        # that slot (the last) must be one frame's step: no cumsum along the chunk and
+        # no clip, which would swallow any push towards a base already at +-1.
+        self.gripper_running_sum = bool(gripper_running_sum)
         self.chunk_size = chunk_size
         self.diffusion_act_dim = diffusion_act_dim
         self.impedance_mode = impedance_mode
@@ -333,14 +339,18 @@ class ResidualSACPolicy(SACPolicy):
             if self.cumulative_residual:
                 # axis 1 is the chunk axis after the reshape above. Gains are
                 # per-step impedance, not a pose, so they are NOT accumulated.
-                scaled_action[..., 2:] = np.cumsum(scaled_action[..., 2:], axis=1)
+                end = -1 if self.gripper_running_sum else None
+                scaled_action[..., 2:end] = np.cumsum(scaled_action[..., 2:end], axis=1)
             if self.mask_rotation:
                 scaled_action[..., self._rot_slice] = 0.0
         else:
             action_gains_clamped = scaled_action[..., :2] * gains_bounds
             action_residual_clamped = scaled_action[..., 2:] * residual_bounds
             if self.cumulative_residual:
-                action_residual_clamped = th.cumsum(action_residual_clamped, dim=1)
+                summed = th.cumsum(action_residual_clamped, dim=1)
+                if self.gripper_running_sum:
+                    summed = th.cat([summed[..., :-1], action_residual_clamped[..., -1:]], dim=-1)
+                action_residual_clamped = summed
             if self.mask_rotation:
                 # residual block is [pos(3), rot(3), grip(1)]; zero rot only.
                 action_residual_clamped = th.cat([
@@ -359,10 +369,13 @@ class ResidualSACPolicy(SACPolicy):
             # chunk-start-relative targets). The residual itself needs no
             # clip -- it is a tanh output scaled by residual_mag.
             b = self.composed_action_bound
-            if use_numpy:
-                final_action = np.clip(base_action + scaled_action, -b, b)
-            else:
-                final_action = th.clamp(base_action + scaled_action, -b, b)
+            total = base_action + scaled_action
+            final_action = np.clip(total, -b, b) if use_numpy else th.clamp(total, -b, b)
+            if self.gripper_running_sum:
+                chunked = (-1, self.effective_rl_chunk, self.act_dim)
+                parts = [final_action.reshape(chunked)[..., :-1], total.reshape(chunked)[..., -1:]]
+                joined = np.concatenate(parts, axis=-1) if use_numpy else th.cat(parts, dim=-1)
+                final_action = joined.reshape(total.shape)
             return {
                 "scaled_action": scaled_action,
                 "final_action": final_action,
```

## Patch 2: multi-fast

```diff
diff --git a/cfg/fast_default.yaml b/cfg/fast_default.yaml
index 228a918..50c190b 100644
--- a/cfg/fast_default.yaml
+++ b/cfg/fast_default.yaml
@@ -87,6 +87,11 @@ policy:
   # measured from one fixed anchor and buy only 1 x. Cumsum restores parity, so
   # the two action spaces can be compared at equal authority.
   cumulative_residual: False
+  # Add the gripper residual to the base's gripper command again every executed frame,
+  # across chunks (utils/envs/wrappers.py GripperSum), so it can overrule the base's
+  # -1 / +1. Adds the `gripper_offset` observation. A new action space: not for resuming
+  # or evaluating a checkpoint trained without it. Needs residual_mag < 0.5.
+  gripper_running_sum: False
   jumpstart: curriculum # (null, random, curriculum) Whether to roll-in the base policy (implementation 2).
   jumpstart_n: 10 # Number of curriculum stages.
   jumpstart_beta: 0.05 # Tolerance threshold for jumpstart curriculum.
diff --git a/collect_distill_data.py b/collect_distill_data.py
index 97f52cf..c1e0a56 100644
--- a/collect_distill_data.py
+++ b/collect_distill_data.py
@@ -348,6 +348,7 @@ def main(cfg: OmegaConf):
 		"residual_mag": float(model.policy.residual_mag),
 		"gains_mag": float(model.policy.gains_mag),
 		"composed_action_bound": float(model.policy.composed_action_bound),
+		"gripper_running_sum": bool(model.policy.gripper_running_sum),
 		# Flat keys — h5py attrs can't hold nested dicts, so the filter block is
 		# stored as separate scalar entries. Reader can reconstruct via prefix.
 		"manipulability_filter_enabled": bool(manip_filter is not None),
diff --git a/eval_distill.py b/eval_distill.py
index 1052238..84e7ceb 100644
--- a/eval_distill.py
+++ b/eval_distill.py
@@ -1095,6 +1095,9 @@ def main(cfg):
 	residual_mag = teacher["residual_mag"] if teacher["residual_mag"] is not None else cfg.residual_mag
 	gains_mag = teacher["gains_mag"] if teacher["gains_mag"] is not None else cfg.gains_mag
 	print(f"[teacher] {teacher}  -> eval plant {eval_plant!r}")
+	# The env and the base policy read this from the task config; the student's data decides it.
+	OmegaConf.update(task_cfg, "policy.gripper_running_sum", bool(teacher["gripper_running_sum"]),
+	                 force_add=True)
 
 	exec_steps = int(cfg.execution_horizon)
 	comparison = task_cfg.env_name == "libero" and bool(task_cfg.libero.get("comparison_env", False))
@@ -1132,6 +1135,7 @@ def main(cfg):
 		gains_mag=gains_mag,
 		cumulative_residual=bool(teacher["cumulative_residual"]),
 		composed_action_bound=float(teacher["composed_action_bound"]),
+		gripper_running_sum=bool(teacher["gripper_running_sum"]),
 		base_chunk_relative=bool(teacher["chunk_relative"]),
 		execution_horizon=exec_steps,
 		use_rgb=use_rgb,
diff --git a/scripts/distill/test_gripper_running_sum.py b/scripts/distill/test_gripper_running_sum.py
new file mode 100644
index 0000000..72a9961
--- /dev/null
+++ b/scripts/distill/test_gripper_running_sum.py
@@ -0,0 +1,69 @@
+"""The gripper residual adds up over executed frames. No simulator is started.
+
+    python scripts/distill/test_gripper_running_sum.py
+"""
+
+import os
+import sys
+import types
+
+import numpy as np
+import torch
+from gymnasium import spaces
+from omegaconf import OmegaConf
+
+sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
+from stable_baselines3.fast.policies import ResidualSACPolicy  # noqa: E402
+from utils.envs.wrappers import ResidualPolicyWrapper  # noqa: E402
+
+
+class FakeEnv:
+	observation_space = spaces.Dict({"x": spaces.Box(-1, 1, (1,), np.float32)})
+
+	def __init__(self):
+		self.gripper = []
+
+	def reset(self):
+		return {"x": np.zeros(1, np.float32)}
+
+	def step(self, action):
+		self.gripper.append(float(action[-1]))
+		return {"x": np.zeros(1, np.float32)}, 0.0, False, {}
+
+
+def run(base, residual, cumulative, bound):
+	"""Compose 5-step chunks as FAST does and execute them; (commands, offsets seen)."""
+	policy = types.SimpleNamespace(
+		effective_rl_chunk=5, act_dim=9, residual_mag=0.2, gains_mag=0.5, policy_type="residual",
+		cumulative_residual=cumulative, composed_action_bound=bound, mask_rotation=False,
+		_rot_slice=slice(5, 8), gripper_running_sum=True)
+	cfg = OmegaConf.create({
+		"policy": {"type": "residual", "impedance_mode": "variable", "gripper_running_sum": True},
+		"env": {"shape_meta": {"action": {"shape": [7]}}}})
+	env = FakeEnv()
+	wrapped = ResidualPolicyWrapper(env, cfg)
+	offsets = [float(wrapped.reset()["gripper_offset"][0])]
+	for k in range(0, len(base), 5):
+		b, a = np.zeros((1, 5, 9), np.float32), np.zeros((1, 5, 9), np.float32)
+		b[0, :, 8], a[0, :, 8] = base[k:k + 5], residual[k:k + 5]
+		args = b.reshape(1, -1), 1.0
+		final = ResidualSACPolicy.get_final_action(policy, a.reshape(1, -1).copy(), *args)["final_action"]
+		final_t = ResidualSACPolicy.get_final_action(
+			policy, torch.tensor(a.reshape(1, -1)), torch.tensor(args[0]), 1.0, use_numpy=False)["final_action"]
+		assert np.allclose(final, final_t.numpy(), atol=1e-6), "numpy and torch compose differently"
+		for row in final.reshape(5, 9):
+			obs, *_ = wrapped.step(row)
+			offsets.append(float(obs["gripper_offset"][0]))
+	return np.array(env.gripper), np.array(offsets)
+
+
+for cumulative in (False, True):
+	for bound in (1.0, 10.0):
+		# A closing base, the residual pulling to open at full strength (-1 x 0.2 a frame).
+		cmd, off = run([1.0] * 10, [-1.0] * 10, cumulative, bound)
+		assert np.allclose(cmd, [0.8, 0.6, 0.4, 0.2, 0, -0.2, -0.4, -0.6, -0.8, -1], atol=1e-5), cmd
+		assert np.allclose(off, -0.2 * np.arange(11), atol=1e-5), off
+		# Closed early; the base then closes, which clears the offset, and opens again.
+		cmd, off = run([-1.0] * 10 + [1.0] * 5 + [-1.0] * 5, [1.0] * 10 + [0.0] * 10, cumulative, bound)
+		assert np.allclose(cmd[9:], [1] * 6 + [-1] * 5, atol=1e-5) and abs(off[-1]) < 1e-5, cmd
+print("PASS")
diff --git a/utils/base_policy_utils.py b/utils/base_policy_utils.py
index 087b890..ef88ca4 100644
--- a/utils/base_policy_utils.py
+++ b/utils/base_policy_utils.py
@@ -9,8 +9,45 @@ import sys
 import math
 
 
+class BinaryGripperBase:
+	"""A base policy whose gripper is exactly -1 (open), 0 or +1 (close).
+
+	robosuite's PandaGripper reads only the sign, so the base alone behaves the same.
+	The running gripper sum needs it: the env recovers the residual by rounding.
+	"""
+
+	def __init__(self, policy, action_dim):
+		self._policy = policy
+		self._action_dim = int(action_dim)
+
+	def __getattr__(self, name):
+		if name.startswith("__") or name in ("_policy", "_action_dim"):
+			raise AttributeError(name)
+		return getattr(self._policy, name)
+
+	def _binary(self, actions):
+		is_tensor = torch.is_tensor(actions)
+		out = actions.clone() if is_tensor else np.array(actions)
+		rows = out.reshape(-1, self._action_dim)
+		rows[:, -1] = torch.sign(rows[:, -1]) if is_tensor else np.sign(rows[:, -1])
+		return rows.reshape(actions.shape)
+
+	def __call__(self, *args, **kwargs):
+		return self._binary(self._policy(*args, **kwargs))
+
+	def predict_full_chunk(self, *args, **kwargs):
+		return self._binary(self._policy.predict_full_chunk(*args, **kwargs))
+
+
 def load_base_policy(cfg):
 	"""Load base policy based on config. Supports diffusion_policy, pi0.5, reach and lerobot_dp."""
+	policy = _load_base_policy(cfg)
+	if "policy" in cfg and bool(cfg.policy.get("gripper_running_sum", False)):
+		return BinaryGripperBase(policy, cfg.base_policy.action_dim)
+	return policy
+
+
+def _load_base_policy(cfg):
 	if hasattr(cfg, 'base_policy') and cfg.base_policy.type == 'pi05':
 		return _load_pi05_policy(cfg)
 	elif hasattr(cfg, 'base_policy') and cfg.base_policy.type == 'diffusion_policy':
diff --git a/utils/distill/dataset.py b/utils/distill/dataset.py
index 097a613..1fa589d 100644
--- a/utils/distill/dataset.py
+++ b/utils/distill/dataset.py
@@ -125,6 +125,7 @@ TEACHER_DEFAULTS = {
 	"residual_mag": None,
 	"gains_mag": None,
 	"composed_action_bound": 1.0,
+	"gripper_running_sum": False,
 }
 # Must agree across a training set and between training and eval: the first three
 # define the base action space, the rest the residual labels. Plant may differ by
@@ -132,7 +133,7 @@ TEACHER_DEFAULTS = {
 ACTION_SPACE_KEYS = ("goal_mode", "chunk_relative", "target_orientation")
 _COMPOSITION_KEYS = (
 	"impedance_mode", "cumulative_residual", "residual_mag", "gains_mag",
-	"composed_action_bound",
+	"composed_action_bound", "gripper_running_sum",
 )
 
 
diff --git a/utils/distill/inference.py b/utils/distill/inference.py
index 2b7a41f..39b458d 100644
--- a/utils/distill/inference.py
+++ b/utils/distill/inference.py
@@ -95,6 +95,7 @@ class StudentPredictor:
 		# composed action clipped to [-1, 1].
 		cumulative_residual=False,
 		composed_action_bound=1.0,
+		gripper_running_sum=False,
 		base_chunk_relative=False,
 	):
 		assert frame in ("camera", "world"), f"frame must be camera|world, got {frame!r}"
@@ -116,6 +117,7 @@ class StudentPredictor:
 		self.gains_mag = float(gains_mag)
 		self.cumulative_residual = bool(cumulative_residual)
 		self.composed_action_bound = float(composed_action_bound)
+		self.gripper_running_sum = bool(gripper_running_sum)
 		self.base_chunk_relative = bool(base_chunk_relative)
 		self.use_rgb = bool(use_rgb)
 		self.center_on_eef = bool(center_on_eef)
@@ -445,6 +447,9 @@ class StudentPredictor:
 		full_dim = self.action_dim + (0 if self.impedance_mode == "fixed" else 2)
 		scaled_action = scaled_action.reshape(n_envs, self.chunk_size, full_dim)
 		res_bound = self.residual_mag * (self.chunk_size if self.cumulative_residual else 1)
+		if self.gripper_running_sum:
+			# One frame's step: the env adds it up, so it is never a cumsum.
+			scaled_action[..., -1] = np.clip(scaled_action[..., -1], -self.residual_mag, self.residual_mag)
 		if self.impedance_mode == "fixed":
 			scaled_action = np.clip(scaled_action, -res_bound, res_bound)
 		else:
@@ -463,9 +468,11 @@ class StudentPredictor:
 			scaled_action[..., -1] = 0.0
 		scaled_action = scaled_action.reshape(n_envs, self.chunk_size * full_dim)
 
-		final_action = np.clip(
-			base_action_aug + scaled_action, -self.composed_action_bound, self.composed_action_bound
-		)
+		total = base_action_aug + scaled_action
+		final_action = np.clip(total, -self.composed_action_bound, self.composed_action_bound)
+		if self.gripper_running_sum:
+			# Unclipped, so the env can read the residual back out (FAST.get_final_action).
+			final_action[:, full_dim - 1::full_dim] = total[:, full_dim - 1::full_dim]
 		# Slot 0 of final_action is "now" (we already aligned by feeding the
 		# student a sliding window starting at slot_idx). The wrapper executes
 		# final_action[0:exec_steps] directly — no roll needed.
diff --git a/utils/envs/wrappers.py b/utils/envs/wrappers.py
index 9be0020..fce1c37 100644
--- a/utils/envs/wrappers.py
+++ b/utils/envs/wrappers.py
@@ -267,6 +267,27 @@ def _read_force_penalty_cfg(cfg):
     return lam, thresh
 
 
+class GripperSum:
+	"""The running sum of the residual's gripper output, for one episode.
+
+	Every executed frame: offset += residual; command = base + offset. The base is
+	-1 (open) or +1 (close), so a residual of 0.2 a frame overrules it on the 6th.
+	The offset is kept where the command stays in [-1, 1]: it cannot wind up, and a
+	base that switches to what the residual already forced takes it back to 0.
+
+	Must match franka-bimanual's rollouts/residual/env_wrapper.py GripperSum, which
+	runs checkpoints stamped `gripper_running_sum` on the arm.
+	"""
+
+	def __init__(self):
+		self.offset = 0.0
+
+	def step(self, base, residual):
+		self.offset = float(np.clip(self.offset + residual, -1.0 - base, 1.0 - base))
+		command = base + self.offset
+		return 0.0 if abs(command) < 1e-6 else command  # float residue must not pick a side
+
+
 class ResidualPolicyWrapper(gym.Env):
 	def __init__(
 		self,
@@ -309,7 +330,25 @@ class ResidualPolicyWrapper(gym.Env):
 			dtype=np.float32
 		 )
 		self.observation_space = env.observation_space
-	
+
+		# Add the gripper residual up over executed frames. The action's gripper slot is
+		# base + residual; the base is -1, 0 or +1 (BinaryGripperBase) and the residual
+		# is under 0.5, so rounding splits them. The offset is part of the state, so it
+		# is an observation: `gripper_offset`, as of this observation.
+		self._gripper_sum = (
+			GripperSum() if bool(cfg.policy.get("gripper_running_sum", False)) else None
+		)
+		if self._gripper_sum is not None:
+			self.observation_space = spaces.Dict({
+				**env.observation_space.spaces,
+				"gripper_offset": spaces.Box(-2.0, 2.0, shape=(1,), dtype=np.float32),
+			})
+
+	def _with_gripper_offset(self, obs):
+		if self._gripper_sum is None:
+			return obs
+		return {**obs, "gripper_offset": np.array([self._gripper_sum.offset], dtype=np.float32)}
+
 	def seed(self, seed=None):
 		if seed is not None:
 			np.random.seed(seed=seed)
@@ -321,9 +360,15 @@ class ResidualPolicyWrapper(gym.Env):
 		new_seed = options.get("seed", None)
 		if new_seed is not None:
 			self.seed(seed=new_seed)
-		return self.env.reset()
+		if self._gripper_sum is not None:
+			self._gripper_sum = GripperSum()
+		return self._with_gripper_offset(self.env.reset())
 
 	def step(self, action):
+		if self._gripper_sum is not None:
+			action = np.array(action, dtype=np.float64)
+			base = float(np.clip(np.rint(action[-1]), -1.0, 1.0))
+			action[-1] = self._gripper_sum.step(base, action[-1] - base)
 		# Expand control parameters to robot joint dimensions, if necessary.
 		# TODO: eventually, this may need to read from a config rather than be hardcoded.
 		if self.impedance_mode == "variable":
@@ -337,7 +382,7 @@ class ResidualPolicyWrapper(gym.Env):
 		obs, reward, done, info = self.env.step(action)
 		if self.full_render:
 			info['render'] = self.env.render(**self.render_kwargs)
-		return obs, reward, done, info
+		return self._with_gripper_offset(obs), reward, done, info
 
 	def render(self, **kwargs):
 		return self.env.render(**{**self.render_kwargs, **kwargs})
```
