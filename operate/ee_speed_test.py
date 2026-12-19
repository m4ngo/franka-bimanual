#!/usr/bin/env python3
"""Sweep one FR3's EE back and forth along a parabola in EE_POS, to see how fast it
tracks and how stiffness and damping change that.

The curve lies in the arm's base frame, centred on the EE pose measured after homing:

    y = w * s,   x = x_c - depth * s**2,   z and orientation held,   s in [-1, 1]

Each sweep runs s from one end to the other on a cosine time profile: speed is zero
at both ends and peaks at --speed at the apex (s = 0).

    python operate/ee_speed_test.py --speed 0.1
    python operate/ee_speed_test.py --speed 0.3 --kp 300 --damping-ratio 0.7 --sweeps 4
    python operate/ee_speed_test.py --speed 0.5 --save ~/franka_data/speed_test/v05.npz

The OSC damps absolute EE velocity, so it trails a moving goal by about
2 * zeta * v / sqrt(kp). Once that passes ee_pos_lead.max_m the lead clamp, not the
gains, sets the speed; "lead clip" in the summary reports when that happened.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import franka_config as fc
import numpy as np
from scipy.spatial.transform import Rotation

from lerobot_robot_bimanual_franka import ControlMode, SingleArmFranka, SingleArmFrankaConfig
from lerobot_robot_bimanual_franka.config_single_arm_franka import single_arm_profiles
from lerobot_robot_bimanual_franka.osc_torque_controller import resolve_gains

ARM = "r"
APPROACH_SPEED = 0.05  # m/s peak, for the moves onto and off the curve
LEAD_MAX_M = float(fc.control("ee_pos_lead.max_m"))


def gain_action(value: float, default: float, flag: str) -> float:
    """The [-1, 1] gain action whose remap gives `value` (value = default * base**a)."""
    base = float(fc.control("torque.osc.gain_exp_base"))
    lo, hi = default / base, default * base
    if not lo <= value <= hi:
        raise SystemExit(f"{flag} {value:g} is outside [{lo:g}, {hi:g}]")
    return math.log(value / default) / math.log(base)


class Sweeper:
    def __init__(self, robot, center, quat_xyzw, args, a_kp, a_kd, gripper):
        self.robot = robot
        self.center = np.asarray(center, dtype=np.float64)
        self.quat = np.asarray(quat_xyzw, dtype=np.float64)
        self.w, self.depth, self.fps = args.half_width, args.depth, args.fps
        self.action = {"kp": a_kp, "kd": a_kd, f"{ARM}_gripper": gripper}
        self.t0 = time.perf_counter()

    def point(self, s: float) -> np.ndarray:
        return self.center + np.array([-self.depth * s * s, self.w * s, 0.0])

    def run(self, s0: float, s1: float, duration: float, dwell: float) -> dict[str, np.ndarray]:
        """Drive s0 -> s1 over `duration`, hold s1 for `dwell`; return the per-tick log."""
        period = 1.0 / self.fps
        log: dict[str, list] = {k: [] for k in
                                ("t", "s", "target", "goal", "pos", "vel", "quat", "lead_clip", "floor_rise")}
        start = time.perf_counter()
        next_tick = start
        while True:
            now = time.perf_counter()
            u = min((now - start) / duration, 1.0)
            s = s0 + (s1 - s0) * 0.5 * (1.0 - math.cos(math.pi * u))
            target = self.point(s)

            kin = self.robot.read_kinematic_state()
            act = dict(self.action)
            for k, v in zip(("x", "y", "z", "qx", "qy", "qz", "qw"), (*target, *self.quat)):
                act[f"{ARM}_{k}"] = float(v)
            self.robot.send_action(act, anchor=kin)

            _, _, _, pos, quat, twist = kin[ARM]
            log["t"].append(now - self.t0)
            log["s"].append(s)
            log["target"].append(target)
            log["goal"].append(self.robot._last_osc_goal[ARM][0])
            log["pos"].append(np.asarray(pos, dtype=np.float64))
            log["vel"].append(np.asarray(twist[:3], dtype=np.float64))
            log["quat"].append(np.asarray(quat, dtype=np.float64))
            log["lead_clip"].append(self.robot._last_lead_clip[ARM][0])
            log["floor_rise"].append(self.robot._last_floor_rise[ARM])

            if now - start >= duration + dwell:
                return {k: np.asarray(v) for k, v in log.items()}
            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()


def summarize(i: int, n: int, s0: float, s1: float, log, sweeper: Sweeper, faults: int) -> None:
    t, target, pos = log["t"], log["target"], log["pos"]
    dt = np.maximum(np.diff(t), 1e-6)
    cmd_speed = np.linalg.norm(np.diff(target, axis=0), axis=1) / dt
    meas_speed = np.linalg.norm(log["vel"], axis=1)
    err = np.linalg.norm(target - pos, axis=1)
    ori_err = (Rotation.from_quat(log["quat"]) * Rotation.from_quat(sweeper.quat).inv()).magnitude()
    end = sweeper.point(s1)
    overshoot = max(0.0, float(np.max(np.sign(s1 - s0) * (pos[:, 1] - end[1]))))
    clipped = int(np.sum(log["lead_clip"] > 1e-6))

    print(f"sweep {i}/{n}  y {sweeper.w * s0:+.2f} -> {sweeper.w * s1:+.2f} m   "
          f"peak speed cmd {cmd_speed.max():.3f}  meas {meas_speed.max():.3f} m/s")
    print(f"    pos err max {1e3 * err.max():5.1f} mm  rms {1e3 * np.sqrt(np.mean(err ** 2)):5.1f} mm   "
          f"ori err max {np.degrees(ori_err.max()):4.1f} deg   "
          f"overshoot {1e3 * overshoot:4.1f} mm   end err {1e3 * err[-1]:4.1f} mm")
    print(f"    lead clip max {1e3 * log['lead_clip'].max():5.1f} mm on {clipped}/{len(t)} ticks   "
          f"faults {faults}")
    if log["floor_rise"].max() > 1e-6:
        print(f"    WARNING: worktable floor lifted the goal by up to "
              f"{1e3 * log['floor_rise'].max():.1f} mm -- raise the home pose")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rig", default="single_arm_right", choices=single_arm_profiles())
    ap.add_argument("--home", default=fc.default_home_pose_name(), help="config/home_poses/<name>.json")
    ap.add_argument("--speed", type=float, default=0.1, help="peak EE speed at the apex, m/s")
    ap.add_argument("--kp", type=float, default=fc.control("torque.osc.default_kp"),
                    help="OSC stiffness, N/m (and Nm/rad for orientation)")
    ap.add_argument("--damping-ratio", type=float, default=fc.control("torque.osc.default_damping_ratio"),
                    help="1.0 is critical; kd = 2 * sqrt(kp) * ratio")
    ap.add_argument("--sweeps", type=int, default=2, help="end-to-end passes")
    ap.add_argument("--half-width", type=float, default=0.25, help="w: curve spans y in [-w, w], m")
    ap.add_argument("--depth", type=float, default=0.05,
                    help="how far the ends sit closer to the base than the apex, m (negative bows the other way)")
    ap.add_argument("--dwell", type=float, default=0.5, help="hold at each end, s")
    ap.add_argument("--fps", type=float, default=fc.control_fps(), help="goal update rate, Hz")
    ap.add_argument("--save", type=Path, default=None, help="write the per-tick log to this .npz")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args()
    if args.sweeps < 1 or args.speed <= 0.0:
        raise SystemExit("--sweeps must be >= 1 and --speed > 0")

    a_kp = gain_action(args.kp, float(fc.control("torque.osc.default_kp")), "--kp")
    a_kd = gain_action(args.damping_ratio, float(fc.control("torque.osc.default_damping_ratio")),
                       "--damping-ratio")
    cfg = SingleArmFrankaConfig(rig_profile=args.rig, control_mode=ControlMode.EE_POS,
                                cameras={}, depth=False, depth_cam={})
    kp6, kd6 = resolve_gains(a_kp, a_kd, cfg.kp_ori_scale, cfg.kd_ori_scale,
                             kp_pos_scale=cfg.kp_pos_scale, kd_pos_scale=cfg.kd_pos_scale)
    lag = args.speed * kd6[:3] / kp6[:3]
    sweep_time = math.pi * args.half_width / args.speed

    print(f"rig {args.rig} ({cfg.arm_name(ARM)} arm), home {args.home!r}")
    print(f"kp pos {np.round(kp6[:3], 1)}  kd pos {np.round(kd6[:3], 1)}  "
          f"(ori kp {np.round(kp6[3:], 1)} kd {np.round(kd6[3:], 1)})")
    print(f"{args.sweeps} sweeps of {sweep_time:.2f} s, peak {args.speed:.3f} m/s; predicted lag at peak "
          f"{1e3 * lag.max():.0f} mm against a {1e3 * LEAD_MAX_M:.0f} mm lead clamp")
    if not args.yes:
        resp = input(f"This HOMES and then MOVES the {cfg.arm_name(ARM)} arm "
                     f"+/-{args.half_width:.2f} m sideways. Workspace clear? [y/N] ")
        if resp.strip().lower() not in ("y", "yes"):
            print("aborted")
            return

    robot = SingleArmFranka(cfg)
    robot.connect()
    try:
        pose = fc.load_home_pose(args.home)
        gripper = float(pose.get("gripper", 1.0))
        if not robot.home(home_q_left=None, home_q_right=np.asarray(pose[f"{ARM}_q"], dtype=np.float64),
                          gripper_norm=gripper):
            print("homing did not converge -- aborting")
            return
        _, _, _, center, quat, _ = robot.read_kinematic_state()[ARM]
        sweeper = Sweeper(robot, center, quat, args, a_kp, a_kd, gripper)
        print(f"centre (base frame) {np.round(sweeper.center, 3)}, ends "
              f"{np.round(sweeper.point(-1.0), 3)} / {np.round(sweeper.point(1.0), 3)}")

        approach_time = math.pi * args.half_width / (2.0 * APPROACH_SPEED)
        sweeper.run(0.0, -1.0, approach_time, args.dwell)

        logs = []
        s0 = -1.0
        for i in range(1, args.sweeps + 1):
            s1 = -s0
            f0 = robot.robot_manager.recovery_counts().get(ARM, 0)
            log = sweeper.run(s0, s1, sweep_time, args.dwell)
            faults = robot.robot_manager.recovery_counts().get(ARM, 0) - f0
            summarize(i, args.sweeps, s0, s1, log, sweeper, faults)
            logs.append(log)
            s0 = s1

        sweeper.run(s0, 0.0, approach_time, args.dwell)

        if args.save is not None:
            path = args.save.expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            merged = {k: np.concatenate([lg[k] for lg in logs]) for k in logs[0]}
            merged["sweep"] = np.concatenate([np.full(len(lg["t"]), i) for i, lg in enumerate(logs)])
            np.savez(path, **merged, kp=kp6, kd=kd6, speed=args.speed, center=sweeper.center,
                     quat_xyzw=sweeper.quat, half_width=args.half_width, depth=args.depth, fps=args.fps)
            print(f"saved {path}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
