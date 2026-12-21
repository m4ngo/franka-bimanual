#!/usr/bin/env python3
"""Run the reach task on the real right FR3 under the analytic base policy.

Phase 2: base policy only, EE_DELTA, orientation off. No residual, no reward.
Verify offline first -- tests/rollouts_tests/check_real_reach_offline.py exercises the same
code path against a fake arm.

  python rollouts/real_reach_rollout.py --episodes 5
  python rollouts/real_reach_rollout.py --episodes 1 --dry-run   # no motion

Traces land in <data root>/rollouts/<rig>/<timestamp>-real_reach/ (never in the repo,
with a manifest.json beside them), as
episodes.hdf5 (base frame, see docs/EPISODE_HDF5.md; run metadata in its root attrs)
plus one episode_<name>.html page per episode (viz.render_run_pages;
`python -m viz episode <run>` re-renders it) and episodes_extra.hdf5 (gripper command).
"""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import runs
import franka_config as fc  # noqa: E402
from lerobot.robots.utils import make_robot_from_config  # noqa: E402
from lerobot_robot_bimanual_franka import (  # noqa: E402
	ControlMode, SingleArmFrankaConfig, single_arm_profiles,
)
from lerobot_robot_bimanual_franka.reach_record import ReachEpisodeRecorder  # noqa: E402
from lerobot_robot_bimanual_franka.real_reach import RealReach  # noqa: E402
from lerobot_robot_bimanual_franka.real_reach_geometry import (  # noqa: E402
	base_to_world, base_to_world_quat, keep_out_sphere, safety_z_floor_world,
	workspace_bounds_base,
)
from sysid.multifast import MULTIFAST_DIR, add_to_path  # noqa: E402

add_to_path()
from utils.base_policy_utils import ReachBaseWrapper  # noqa: E402
from utils.sysid import episode_hdf5  # noqa: E402
from rollouts.baselines.force_log import force_attrs, force_stats, note as force_note  # noqa: E402


def build_base(cfg):
	bp = cfg["base_policy"]
	return ReachBaseWrapper(
		chunk_size=int(bp["chunk_size"]),
		prediction_horizon=int(bp["prediction_horizon"]),
		max_step=float(bp["max_step"]),
		lookahead_k=int(bp["lookahead_k"]),
		osc_output_max=float(bp["osc_output_max"]),
		osc_rot_output_max=float(bp["osc_rot_output_max"]),
		advance_threshold=float(cfg["task"]["advance_threshold_m"]),
		chunk_alpha=float(bp["chunk_alpha"]),
		velocity_lookahead_window=int(bp["velocity_lookahead_window"]),
		min_velocity_floor=float(bp["min_velocity_floor"]),
		include_orient=float(cfg["orientation"]["delta_max_deg"]) > 0.0,
		goal_mode=str(bp["goal_mode"]),
		control_freq=float(fc.control_fps()),
	)


def _git_sha(repo: Path) -> str | None:
	try:
		out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
							 capture_output=True, text=True, timeout=5)
		return out.stdout.strip() or None
	except Exception:
		return None


def run_metadata(arm: str, seed: int) -> dict:
	"""Everything needed to say what produced a run and what the arm was running.

	The sim comparison is only meaningful against a known controller, so the
	`torque.osc` law and the `tuning` rig trims are recorded rather than assumed
	-- `tuning.friction_kc` in particular has no sim counterpart.
	"""
	return {
		"timestamp": datetime.now().isoformat(timespec="seconds"),
		"arm": arm, "seed": seed, "fps": float(fc.control_fps()),
		"command": " ".join(sys.argv),
		"git": {"franka_ws": _git_sha(fc.repo_root()), "multi_fast": _git_sha(MULTIFAST_DIR)},
		"osc": {k: fc.control(f"torque.osc.{k}") for k in
				("default_kp", "gain_exp_base", "uncouple_pos_ori",
				 "cross_coupling_compensation", "lambda_rcond")},
		"tuning": fc.control("tuning"),
		"limits": fc.control("torque.limits"),
		"delta": fc.control("torque.delta"),
		"bounds_base": workspace_bounds_base(arm).tolist(),
		"safety_z_floor_world": safety_z_floor_world(arm),
	}


def flush(run_dir: Path, episodes: list, meta: dict, producer: str) -> Path:
	"""Rewrite episodes.hdf5 after every episode.

	A hardware run is expensive and a fault mid-run used to lose all of it: the
	file was written once, after the loop. The writer is tmp+rename, so a reader
	never sees a half-written file. `meta` (what the arm was running) goes into
	the root attrs, so the run is one file.
	"""
	return Path(episode_hdf5.write_episodes(
		run_dir / episode_hdf5.REAL_FILE, episodes,
		root_attrs={"meta": meta, "arm": meta["arm"]}, producer=producer))


def out_args(argv: list[str], flag: str = "--out") -> list[str]:
	"""The argv items naming an output folder (`--out X` or `--out=X`), for the
	manifest's `command.output_args`: rerun drops them to get a fresh folder."""
	found: list[str] = []
	for i, tok in enumerate(argv):
		if tok == flag and i + 1 < len(argv):
			found += [tok, argv[i + 1]]
		elif tok.startswith(flag + "="):
			found.append(tok)
	return found


def open_rollout_run(rig: str, label: str, out: str | None, moves_arm: bool) -> "runs.Run":
	"""The dated folder `<root>/rollouts/<rig>/<ts>-<label>/` and its manifest.

	`out`, when given, is the rollouts folder to file under instead of
	`<data root>/rollouts`. The caller leaves the run (`with` or `__exit__`) so
	its status is set. `moves_arm` is true only when the arm is commanded.
	"""
	run = runs.new_run("rollouts", rig, label, moves_arm=moves_arm,
						kind_dir=Path(out).expanduser() if out else None,
						output_args=out_args(sys.argv))
	run.update(run={"method": label, "domain": "real"})
	return run


def warn_off_limits(pos_w: np.ndarray, floor: float, keep_out) -> None:
	"""Say so when the measured EE is somewhere the sampler promised it never
	would be -- under the floor means ActionSafetyScreen fired and the executed
	trace is no longer the commanded curve."""
	if pos_w[2] < floor:
		print(f"  !! EE at world z {pos_w[2]:.4f}, under floor {floor:.4f}")
	if keep_out is not None:
		gap = float(np.linalg.norm(pos_w - keep_out[0]))
		if gap < keep_out[1]:
			print(f"  !! EE {gap:.4f} m from keep-out centre, inside {keep_out[1]:.4f} m")


def write_companion(run_dir: Path, name: str, fields: dict) -> None:
	"""Upsert one episode's gripper series into episodes_extra.hdf5 (S2 companion).

	Called after `flush`, so the main file always has the episode first. Empty
	episodes (dry runs) get no entry.
	"""
	if not len(next(iter(fields.values()), [])):
		return
	from viz.episode_files import write_companion_episode
	write_companion_episode(run_dir, name, fields)


def write_viz(run_dir: Path) -> None:
	"""One page per episode, next to episodes.hdf5, through the viz library.

	Imported late on purpose: the episodes are already written by the time this
	runs, so a missing plotly costs the rendering and not the traces.
	"""
	try:
		import viz
		for path in viz.render_run_pages(run_dir):
			print(f"viz -> {path}")
	except Exception as e:
		print(f"viz skipped ({type(e).__name__}: {e}); render later with\n"
			  f"  python -m viz episode {run_dir}")


def main() -> int:
	ap = argparse.ArgumentParser()
	ap.add_argument("--episodes", type=int, default=5)
	ap.add_argument("--seed", type=int, default=0)
	ap.add_argument("--dry-run", action="store_true",
					help="connect and sample, but never send an action")
	ap.add_argument("--out", default=None,
					help="rollouts folder to file the run under (default: <data root>/rollouts)")
	ap.add_argument("--rig", choices=sorted(single_arm_profiles()), default=fc.default_single_arm_profile(),
					help="rig profile; which physical arm it drives is in config/rig.yaml")
	ap.add_argument("--no-viz", action="store_true",
					help="write episodes.hdf5 only, no episode HTML")
	ap.add_argument("--viz-stride", type=int, default=1,
					help="ignored; kept so old command lines still parse")
	args = ap.parse_args()

	cfg = fc.section("reach")
	if float(cfg["orientation"]["delta_max_deg"]) > 0.0:
		print("NOTE: orientation is enabled; phase 2 was scoped position-only.")

	arm = fc.profile(args.rig).arms["r"]
	if not fc.robot_base_in_world_verified(arm):
		print(f"WARNING: robot_base_in_world({arm!r}) is unverified in config/world.yaml.\n"
			  f"         The worktable floor derives from it. Verify before running near the table.")

	print(f"rig {args.rig} -> arm {arm}")
	robot = make_robot_from_config(SingleArmFrankaConfig(rig_profile=args.rig,
														 control_mode=ControlMode.EE_DELTA))
	robot.connect()
	run = None
	try:
		env = RealReach(robot, arm=arm, arm_key="r", seed=args.seed)
		base = build_base(cfg)
		floor = safety_z_floor_world(arm)
		keep_out = keep_out_sphere(arm)
		if keep_out is None:
			print("WARNING: reach.workspace.keep_out is disabled and safety.py has no\n"
				  "         arm-repel — nothing keeps this arm off the other one.")
		else:
			print(f"keep-out: {np.round(keep_out[0], 3)} (world) r={keep_out[1]:.3f} m\n"
				  f"         CONFIRM the other arm is where this assumes before proceeding.")

		# --dry-run never sends an action, so only a real run moves the arm.
		run = open_rollout_run(args.rig, "real_reach", args.out, moves_arm=not args.dry_run)
		run_dir = run.path
		# Written before the arm moves, so a session that faults on episode 0 still
		# says what it was running.
		meta = run_metadata(arm, args.seed)
		results = []
		flush(run_dir, results, meta, "rollouts/real_reach_rollout.py")

		recorder = ReachEpisodeRecorder(arm, args.seed)
		for ep in range(args.episodes):
			obs = env.reset()
			done, info = False, {}
			recorder.begin_reach(env, ep)
			print(f"\nepisode {ep}: goal(base) {np.round(env.goal, 3)}  "
				  f"world {np.round(base_to_world(arm, env.goal), 3)}")
			if args.dry_run:
				print("  dry run — curve sampled, no action sent")
				results.append(recorder.dry_run())
				flush(run_dir, results, meta, "rollouts/real_reach_rollout.py")
				continue

			while not done:
				batched = {k: (v[None, ...] if isinstance(v, np.ndarray) else v)
					   for k, v in obs.items() if v is not None}
				for a in np.asarray(base(batched))[0]:
					seen = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
					obs, _, done, info = env.step(a)
					warn_off_limits(recorder.record_reach(seen, obs, info), floor, keep_out)
					if done:
						break

			ok = info.get("success", False)
			name, arrays, attrs, curve = recorder.finish_reach(info)
			stats = force_stats(arrays["ee_force"]) if "ee_force" in arrays else None
			print(f"  {'SUCCESS' if ok else 'timeout'} in {info['episode_steps']} steps, "
				  f"cursor {info['next_waypoint_idx']}/{env._curve_len}{force_note(stats)}")
			results.append((name, arrays, {**attrs, **force_attrs(arrays)}, curve))
			flush(run_dir, results, meta, "rollouts/real_reach_rollout.py")
			# The reach arm's gripper is held at the task's value: no reading, only the command.
			write_companion(run_dir, name, {"gripper_goal": np.full(
				len(arrays["qpos"]), float(cfg["task"]["gripper_norm"]))})

		done_eps = [r for r in results if not r[2].get("dry_run")]
		if done_eps:
			n_ok = sum(r[2]["success"] for r in done_eps)
			print(f"\n{n_ok}/{len(done_eps)} succeeded")
		print(f"traces -> {run_dir / episode_hdf5.REAL_FILE}")
		if not args.no_viz:
			write_viz(run_dir)
	finally:
		robot.disconnect()
		if run is not None:
			# Sets done / failed / interrupted from the exception in flight.
			run.__exit__(*sys.exc_info())
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
