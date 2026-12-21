#!/usr/bin/env python3
"""run_residual.py's executor for an EE_POS or CHUNK_RELATIVE base, off the arm.

    python tests/rollouts_tests/check_residual_executor_offline.py

The runner executes a LeRobot base the way reach_residual.py executes the
analytic reach base: absolute targets taken relative to the chunk anchor, the
residual summed there with FAST's rule, each target dispatched as the one-step
delta from the measured pose. This pins that equivalence -- the helpers are
compared against reach_residual's own functions, not a restatement of them --
and runs _run_episode against a fake arm that lands on every goal it is sent.
A CHUNK_RELATIVE base planning the same targets must drive the arm identically.
Exits PASS/FAIL.
"""

from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from sysid.multifast import add_to_path

add_to_path()

from policy.lerobot_inference import rtc_guide  # noqa: E402
from rollouts.baselines.force_log import WrenchTrace  # noqa: E402
from rollouts.residual import env_wrapper as ew  # noqa: E402
from rollouts.residual import reach_residual  # noqa: E402
from rollouts.residual import run_residual  # noqa: E402
from rollouts.residual.policy_wrapper import BasePolicy, ObservationHistory  # noqa: E402
from utils.sysid import episode_hdf5  # noqa: E402
from viz.episode_files import read_companion  # noqa: E402
from viz.recorder import EpisodeRecorder, PostPeriodRows, save_episode_files  # noqa: E402

rng = np.random.default_rng(0)
failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def rand_pose() -> np.ndarray:
    return np.concatenate([rng.uniform(0.3, 0.6, 3),
                           Rotation.random(random_state=int(rng.integers(1 << 31))).as_quat()])


def rot_close(a: np.ndarray, b: np.ndarray, tol: float = 1e-6) -> bool:
    return (Rotation.from_quat(a) * Rotation.from_quat(b).inv()).magnitude() < tol


def check_helpers() -> None:
    print("helpers")
    anchor = rand_pose()
    chunk = np.zeros((10, 10))
    for i in range(10):
        chunk[i, :7] = rand_pose()
        chunk[i, 7] = rng.uniform(0, 1)
    rel = ew.chunk_to_relative(chunk, anchor[:3], anchor[3:7])
    poses = ew.relative_to_poses(rel, anchor[:3], anchor[3:7])
    check("relative -> poses inverts chunk_to_relative, anchor first",
          poses.shape == (11, 7) and np.allclose(poses[0], anchor)
          and np.allclose(poses[1:, :3], chunk[:, :3], atol=1e-6)
          and all(rot_close(poses[i + 1, 3:7], chunk[i, 3:7]) for i in range(10))
          and np.allclose(rel[:, 6:9], chunk[:, 7:10]))

    # reach's slots are [damping, kp, pos(3), rot(3), grip]; ours [pos, rot, grip, kp, kd]
    env = types.SimpleNamespace(osc_output_max=ew._POS_SCALE, osc_rot_output_max=ew._ROT_SCALE)
    reach_slots = np.hstack([rel[:, 8:9], rel[:, 7:8], rel[:, 0:6], rel[:, 6:7]])
    ref = reach_residual.chunk_poses(reach_slots, anchor[:3].astype(np.float64),
                                     Rotation.from_quat(anchor[3:7]), env)
    check("relative_to_poses == reach_residual.chunk_poses",
          np.allclose(ref[:, :3], poses[:, :3], atol=1e-6)
          and all(rot_close(ref[i, 3:], poses[i, 3:]) for i in range(11)))
    now = rand_pose()
    ref_d = reach_residual.target_to_delta(
        poses[3], {"robot0_eef_pos": now[:3], "robot0_eef_quat": now[3:7]}, env)
    check("target_to_delta == reach_residual.target_to_delta",
          np.allclose(ref_d, ew.target_to_delta(poses[3], now[:3], now[3:7])))

    res = rng.uniform(-0.5, 0.5, (5, 9))
    total = ew.compose_chunk(rel, res, bound=10.0)
    expect = rel.copy()
    for cols, rcols in (((0, 3), (2, 5)), ((3, 6), (5, 8))):
        expect[:5, cols[0]:cols[1]] = np.clip(rel[:5, cols[0]:cols[1]] + res[:, rcols[0]:rcols[1]], -10, 10)
    # StudentPredictor: the base contributes zero gains; the gripper sums in robosuite units.
    expect[:5, 7] = res[:, 1]
    expect[:5, 8] = res[:, 0]
    expect[:5, 6] = (1.0 - ((1.0 - 2.0 * rel[:5, 6]) + res[:, 8])) / 2.0
    check("compose_chunk is StudentPredictor's: clip(base + residual), zero base gains, "
          "gripper in robosuite units, residual's steps only",
          np.allclose(total, expect, atol=1e-6) and np.allclose(total[5:], rel[5:]))
    check("the residual sees the gripper in robosuite units (-1 = open)",
          np.allclose(ew.residual_input(np.array([[0] * 6 + [1.0, 0, 0]]))[0, 6], -1.0)
          and np.allclose(ew.residual_input(np.array([[0] * 6 + [0.0, 0, 0]]))[0, 6], 1.0))
    check("compose_chunk without a residual is the base",
          np.allclose(ew.compose_chunk(rel, np.empty((0, 9)), 10.0), rel))
    saturated = ew.compose_chunk(np.full((10, 9), 9.9, dtype=np.float32), np.full((5, 9), 0.5), 10.0)
    check("the composed bound holds", float(saturated.max()) <= 10.0)

    here = rand_pose()
    near, far, turned = here.copy(), here.copy(), here.copy()
    near[:3] += [0.03, 0, 0]
    far[:3] += [0.20, 0, 0]
    turned[3:7] = (Rotation.from_rotvec([0, 0, 0.2]) * Rotation.from_quat(here[3:7])).as_quat()
    a = ew.delta_action(ew.target_to_delta(near, here[:3], here[3:7]), 0.5, 0.0, 0.0)
    check("a target 3 cm away is one 3 cm delta", abs(a["r_x"] - 0.03) < 1e-9 and abs(a["r_qw"] - 1) < 1e-9)
    a = ew.delta_action(ew.target_to_delta(far, here[:3], here[3:7]), 0.5, 0.0, 0.0)
    check("a target 20 cm away saturates at one step", abs(a["r_x"] - ew._POS_SCALE) < 1e-9)
    a = ew.delta_action(ew.target_to_delta(turned, here[:3], here[3:7]), 0.5, 0.0, 0.0)
    check("a rotated target becomes the matching delta quaternion",
          np.allclose(Rotation.from_quat([a["r_qx"], a["r_qy"], a["r_qz"], a["r_qw"]]).as_rotvec(),
                      [0, 0, 0.2], atol=1e-9))


def check_classifier() -> None:
    print("action space from the checkpoint's stats")
    from safetensors.numpy import save_file

    class Stub(BasePolicy):
        def __init__(self, path: Path) -> None:
            self.path = path

    with tempfile.TemporaryDirectory() as tmp:
        for name, lo, hi, want in (("pose", [0.3, -0.1, 0.1], [0.7, 0.1, 0.35], "EE_POS"),
                                   ("delta", [-0.04, -0.04, -0.05], [0.04, 0.04, 0.05], "EE_DELTA")):
            d = Path(tmp) / name
            d.mkdir()
            save_file({"action.min": np.array(lo + [0] * 7, dtype=np.float32),
                       "action.max": np.array(hi + [0] * 7, dtype=np.float32)},
                      str(d / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
            got = Stub(d).action_space()
            check(f"{name} stats -> {want}", got == want, got)
        d = Path(tmp) / "chunkrel"
        d.mkdir()
        # Relative offsets reach past the 0.15 m reach bound; only the width tells them apart.
        save_file({"action.min": np.array([-0.09, -0.12, -0.15] + [0] * 6, dtype=np.float32),
                   "action.max": np.array([0.15, 0.14, 0.17] + [0] * 6, dtype=np.float32)},
                  str(d / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
        stub = Stub(d)
        check("9-wide stats -> CHUNK_RELATIVE", stub.action_space() == "CHUNK_RELATIVE"
              and stub.chunk_relative, stub.action_space())


class FakeArm:
    """Lands on every EE_DELTA goal it is sent, composed on the anchor it is handed.

    `drift` moves the arm between an observation and the goal that follows it,
    as the rig's arm moves during the camera reads.
    """

    def __init__(self, drift=(0.0, 0.0, 0.0)) -> None:
        self.pos = np.array([0.45, 0.0, 0.25])
        self.rot = Rotation.from_quat([0, 1, 0, 0])
        self.drift = np.asarray(drift, dtype=np.float64)
        self.steps = 0
        self.sent: list[dict] = []
        self.goals: list[np.ndarray] = []
        self.cameras: dict = {}
        self._cached = None
        self._r_robot_in_world = np.eye(3)
        self._t_robot_in_world = np.zeros(3)
        self.delta_pos = self.delta_rot = None

    def read_kinematic_state(self) -> dict:
        return {"r": (np.zeros(7), np.zeros(7), None, self.pos.copy(),
                      self.rot.as_quat(), np.zeros(6))}

    def get_observation(self) -> dict:
        self._cached = self.read_kinematic_state()
        obs = {f"r_joint_{i}": 0.0 for i in range(1, 8)}
        obs.update(r_gripper=1.0, _step=self.steps, _pos=self.pos.copy(), _quat=self.rot.as_quat())
        self.steps += 1
        self.pos = self.pos + self.drift
        return obs

    kin = property(lambda self: self._cached)
    last_full_point_cloud = property(lambda self: np.zeros((2048, 3), np.float32))
    # |F| equals the number of goals sent so far.
    last_ee_wrench = property(lambda self: {"r": np.array([0, 0, float(len(self.sent)), 0, 0, 0])})

    def cache_delta(self, dpos, drot) -> None:
        self.delta_pos, self.delta_rot = dpos, drot

    def send_action(self, a: dict, anchor: dict | None = None) -> None:
        self._cached = None
        _, _, _, pos, quat, _ = (anchor or self.read_kinematic_state())["r"]
        self.pos = pos + np.array([a["r_x"], a["r_y"], a["r_z"]])
        self.rot = Rotation.from_quat([a["r_qx"], a["r_qy"], a["r_qz"], a["r_qw"]]) * Rotation.from_quat(quat)
        self.goals.append(self.pos.copy())
        self.sent.append(dict(a))
        self._last_osc_goal = {"r": (self.pos.copy(), self.rot.as_quat())}


class LineBase(ObservationHistory):
    """Absolute targets 2 cm apart along +x from the pose it observed last; keeps
    the step indices of every window it plans from."""

    n_obs_steps = 2

    def __init__(self) -> None:
        self.windows: list[list[int]] = []

    def infer(self, window: list[dict]) -> np.ndarray:
        self.windows.append([o["_step"] for o in window])
        start, q = window[-1]["_pos"], window[-1]["_quat"]
        return np.array([[*(start + [0.02 * (k + 1), 0, 0]), *q, 0.5, 0.0, 0.0] for k in range(10)])


class RelLineBase(LineBase):
    """LineBase's targets, emitted relative to the pose it observed last (m, rotvec)."""

    chunk_relative = True

    def infer(self, window: list[dict]) -> np.ndarray:
        self.windows.append([o["_step"] for o in window])
        return np.array([[0.02 * (k + 1), 0, 0, 0, 0, 0, 0.5, 0.0, 0.0] for k in range(10)])


class RtcLineBase(LineBase):
    """A diffusion-shaped base for --rtc: a 16-row sample whose row j is for step
    o - 1 + j (o the newest observed step), aimed at x = 0.45 m + 2 mm per step, so a goal
    sent on the wrong step lands off that line. The normalised sample holds each row's
    step, so a guidance prefix shows which steps it was aligned to."""

    n_action_steps = 10

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict] = []

    def sample(self, window: list[dict], prefix=None, weights=None, beta: float = 5.0):
        o = window[-1]["_step"]
        self.calls.append(dict(o=o, steps=[w["_step"] for w in window], prefix=prefix, weights=weights))
        ticks = o - 1 + np.arange(16)
        q = window[-1]["_quat"]
        rows = np.array([[0.45 + 0.002 * k, 0.0, 0.25, *q, 0.5, 0.0, 0.0] for k in ticks])
        return rows, np.repeat(ticks[:, None].astype(np.float64), 10, axis=1)


class ConstResidual:
    """0.4 units (2 cm) of +y on every step, gains kp 0.3 / kd -0.1."""
    center_on_eef = False
    last_network_pcd = None
    composed_action_bound = 10.0
    gripper_running_sum = False
    teacher = None

    def __init__(self) -> None:
        self.chunks: list[np.ndarray] = []

    def infer(self, obs: dict) -> np.ndarray:
        self.chunks.append(np.array(obs["action_chunk"]))
        r = np.zeros((5, 9))
        r[:, 3], r[:, 1], r[:, 0] = 0.4, 0.3, -0.1
        return r


class RampGainResidual(ConstResidual):
    """ConstResidual with kp 0, 0.1, ... 0.4 and kd 0, -0.1, ... -0.4 down each chunk, so the
    sent gains jump back at every chunk boundary."""

    def infer(self, obs: dict) -> np.ndarray:
        r = super().infer(obs)
        r[:, 1], r[:, 0] = 0.1 * np.arange(5), -0.1 * np.arange(5)
        return r


def check_history() -> None:
    print("observation history")
    h = ObservationHistory()
    h.n_obs_steps = 2
    h.observe("a")
    w1 = h.window()
    h.observe("b")
    w2 = h.window()
    h.observe("c")
    w3 = h.window()
    h.reset()
    w4 = h.window()
    h.observe("d")
    check("padded with the first observation, then one per step, oldest first",
          w1 == ["a", "a"] and w2 == ["a", "b"] and w3 == ["b", "c"])
    check("a window is a copy later observations do not touch", w2 == ["a", "b"])
    check("reset empties it and the next observation pads again", w4 == [] and h.window() == ["d", "d"])


def stub_terminal() -> None:
    """No terminal here: raw mode and key polling are stubbed out."""
    run_residual.termios = types.SimpleNamespace(tcgetattr=lambda f: None, tcsetattr=lambda *a: None,
                                                 TCSADRAIN=0)
    run_residual.tty = types.SimpleNamespace(setraw=lambda f: None)
    run_residual._stdin_key_pressed = lambda: False


def check_episode_files() -> None:
    print("the episode files a rollout leaves")
    stub_terminal()
    arm, recorder = FakeArm(), EpisodeRecorder()
    rows = PostPeriodRows(0, "right", run_residual.POLICY_ACTION_FORMAT, {"method": "multifast", "policy": "base"})
    run_residual._run_episode(arm, LineBase(), None, dataset=None, episode_time_s=0.5, fps=50.0,
                              recorder=recorder, rows=rows)
    n = len(arm.sent)
    episode = rows.episode_record(n, True)
    with tempfile.TemporaryDirectory() as tmp:
        written = save_episode_files(tmp, episode, root_attrs={"meta": {"arm": "right"}, "arm": "right"},
                                     producer="check", recorder=recorder)
        path = Path(tmp) / "episodes.hdf5"
        problems = episode_hdf5.validate(path, legacy_ok=False)
        check("episodes.hdf5 passes episode_hdf5.validate", n >= 10 and not problems, "; ".join(problems))
        (_, arrays, attrs, _), = episode_hdf5.read_episodes(path)
        check("one row per goal sent, named ep000", attrs["num_samples"] == n == len(arrays["action"])
              and episode[0] == "ep000")
        check("obs_timing is post_period, action is the dispatched absolute pose",
              attrs["obs_timing"] == "post_period" and attrs["action_format"] == "absolute_pose_quat"
              and np.allclose(arrays["action"][:, :3], np.array(arm.goals), atol=1e-6)
              and np.array_equal(arrays["action"][:, :3], arrays["eef_goal_pos"]))
        check("a row's pose is the state AFTER its goal (the fake arm lands on every goal)",
              np.allclose(arrays["eef_pos"], np.array(arm.goals), atol=1e-6))
        check("init_qpos is the read before the first action; qvel is the measured joint velocity",
              np.allclose(attrs["init_qpos"], 0) and attrs["qvel_source"] == "measured"
              and arrays["qvel"].shape == (n, 7))
        check("kp and kd are (T, 6); policy_action carries its format",
              arrays["kp"].shape == (n, 6) and arrays["kd"].shape == (n, 6)
              and arrays["policy_action"].shape == (n, 9)
              and attrs["policy_action_format"] == run_residual.POLICY_ACTION_FORMAT)
        extra = read_companion(tmp).get("ep000", {})
        starts = np.arange(0, n, ew._CHUNK_EXEC)
        check("the companion has gripper, gripper_goal and the forecasts, T rows each",
              len(written) == 2 and {"gripper", "gripper_goal", "chunk_base", "chunk_total"} <= set(extra)
              and all(len(extra[k]) == n for k in ("gripper", "gripper_goal", "chunk_base", "chunk_total")))
        check("a forecast sits on each chunk's first row and nowhere else",
              np.array_equal(np.where(~np.isnan(extra["chunk_base"][:, 0, 0]))[0], starts)
              and extra["chunk_base"].shape[2] == 3)
        # a second episode is added, not a replacement
        rows2 = PostPeriodRows(1, "right", run_residual.POLICY_ACTION_FORMAT)
        arm2, rec2 = FakeArm(), EpisodeRecorder()
        run_residual._run_episode(arm2, LineBase(), None, dataset=None, episode_time_s=0.5, fps=50.0,
                                  recorder=rec2, rows=rows2)
        save_episode_files(tmp, rows2.episode_record(len(arm2.sent), False), recorder=rec2)
        check("a second episode upserts beside the first",
              episode_hdf5.episode_names(path) == ["ep000", "ep001"]
              and sorted(read_companion(tmp)) == ["ep000", "ep001"]
              and not episode_hdf5.validate(path, legacy_ok=False))


def check_loop() -> None:
    print("_run_episode against a fake arm")
    stub_terminal()

    def run(residual, wrench=None, drift=(0.0, 0.0, 0.0), infer_lead=1, base_cls=LineBase,
            reanchor=False, rtc_delay=None, rtc_beta=0.0, gain_smooth=1, horizons=None):
        arm, base, recorder = FakeArm(drift), base_cls(), EpisodeRecorder()
        run_residual._run_episode(arm, base, residual, dataset=None, episode_time_s=0.5, fps=50.0,
                                  recorder=recorder, infer_lead=infer_lead, wrench=wrench,
                                  reanchor=reanchor, rtc_delay=rtc_delay, rtc_beta=rtc_beta,
                                  gain_smooth=gain_smooth, horizons=horizons)
        return arm, base, recorder

    wrench = WrenchTrace("r")
    arm, base, _ = run(None, wrench)
    n = len(arm.sent)
    starts = list(range(0, n, ew._CHUNK_EXEC))
    check("one wrench sample per goal sent, read after it",
          [f[2] for f in wrench.force] == list(range(1, n + 1)) and not wrench.missing,
          f"{len(wrench.force)} samples for {n} goals")
    check("one chunk per chunk_exec steps", n >= 10 and len(base.windows) == len(starts),
          f"{n} steps, {len(base.windows)} chunks")
    check("the base plans each chunk from the two latest consecutive steps, as select_action queues them",
          base.windows == [[max(k - 1, 0), k] for k in starts], str(base.windows))
    check("base only: every step is the 2 cm target ahead, orientation held",
          np.allclose([a["r_x"] for a in arm.sent], 0.02, atol=1e-9)
          and np.allclose([a["r_y"] for a in arm.sent], 0)
          and all(abs(a["r_qw"] - 1) < 1e-9 for a in arm.sent))
    check("base only: gripper and gains are the base's",
          all(a["r_gripper"] == 0.5 and a["kp"] == 0.0 and a["kd"] == 0.0 for a in arm.sent))
    check("nothing rides on the robot's cached offset",
          arm.delta_pos is not None and not np.any(arm.delta_pos) and not np.any(arm.delta_rot))

    arm, base, _ = run(None, infer_lead=2)
    starts = list(range(0, len(arm.sent), ew._CHUNK_EXEC))
    check("a prefetched chunk plans from the two consecutive steps ending infer_lead steps early",
          base.windows[1:len(starts)] == [[k - 3, k - 2] for k in starts[1:]], str(base.windows))

    arm, _, recorder = run(None, drift=(0.0, 0.0, 0.004))
    err = np.abs(np.array(arm.goals) - np.array(recorder.total_desired_pos)).max()
    check("an arm moving between observation and send still gets exactly the planned target",
          err < 1e-6, f"max goal error {err * 1e3:.2f} mm")

    arm, _, _ = run(None, drift=(0.0, 0.0, 0.004), reanchor=True)
    z = np.array([a["r_z"] for a in arm.sent])
    first = np.arange(len(z)) % ew._CHUNK_EXEC == 0
    check("reanchor: a chunk's first goal keeps its full offset from the pose at send; the rest stay absolute",
          np.allclose(z[first], 0, atol=1e-9) and np.allclose(z[~first], -0.004, atol=1e-9)
          and np.allclose([a["r_x"] for a in arm.sent], 0.02, atol=1e-9), str(np.round(z * 1e3, 2)))
    a_off, _, _ = run(ConstResidual())
    a_on, _, _ = run(ConstResidual(), reanchor=True)
    check("reanchor: an arm that has not moved gets the same goals",
          len(a_off.sent) == len(a_on.sent)
          and all(np.allclose(list(x.values()), list(y.values()), atol=1e-9)
                  for x, y in zip(a_off.sent, a_on.sent)))

    residual = ConstResidual()
    arm, base, _ = run(residual)
    ys = [a["r_y"] for a in arm.sent]
    check("residual sees the chunk relative to its anchor (first step 0.4 units of x)",
          all(abs(c[0, 0] - 0.4) < 1e-6 and abs(c[9, 0] - 4.0) < 1e-5 for c in residual.chunks))
    check("residual +y offset lands on the first step of each chunk and holds after",
          all(abs(ys[k] - (0.02 if k % ew._CHUNK_EXEC == 0 else 0.0)) < 1e-9 for k in range(len(ys))))
    check("residual gains drive the arm",
          all(abs(a["kp"] - 0.3) < 1e-6 and abs(a["kd"] + 0.1) < 1e-6 for a in arm.sent))
    check("x still advances 2 cm per step", np.allclose([a["r_x"] for a in arm.sent], 0.02, atol=1e-9))

    print("_run_episode with real-time chunking")
    prev = np.repeat(np.arange(16.0)[:, None], 10, axis=1)
    y, w = rtc_guide(prev, 5, 2)
    c = (11 - np.arange(2, 11)) / 10
    check("rtc_guide: the previous chunk shifted by 5, weights 1 on the 2 frozen rows, "
          "Eq. 5's decay over the overlap, 0 past its end",
          np.array_equal(y[:11], prev[5:]) and not y[11:].any() and np.all(w[:2] == 1)
          and np.allclose(w[2:11], c * np.expm1(c) / (np.e - 1)) and not w[11:].any(),
          str(np.round(w, 3)))
    arm, base, _ = run(None, base_cls=RtcLineBase, rtc_delay=1)
    x = np.array(arm.goals)[:, 0]
    check("--rtc-beta 0: no chunk is guided, and every step's goal is still the row planned for it",
          all(k["prefix"] is None for k in base.calls)
          and np.allclose(x, 0.45 + 0.002 * np.arange(len(x)), atol=1e-9))
    for d in (1, 2):
        arm, base, _ = run(None, base_cls=RtcLineBase, rtc_delay=d, rtc_beta=5.0)
        x = np.array(arm.goals)[:, 0]
        check(f"delay {d}: every step's goal is the row planned for that step",
              len(x) >= 15 and np.allclose(x, 0.45 + 0.002 * np.arange(len(x)), atol=1e-9),
              str(np.round((x - 0.45) / 0.002, 2)))
        obs = [k["o"] for k in base.calls]
        want = [0] + [ew._CHUNK_EXEC * n - d for n in range(1, len(obs))]
        check(f"delay {d}: the first chunk is planned in step, each later one {d} step(s) "
              "before its first row, from the two latest steps",
              obs == want and all(k["steps"] == [max(k["o"] - 1, 0), k["o"]] for k in base.calls),
              str(obs))
        guided = base.calls[1:]
        ok = base.calls[0]["prefix"] is None and len(guided) >= 2
        for prev_o, k in zip(obs, guided):
            end = 16 - (k["o"] - prev_o)
            ok &= (np.array_equal(k["prefix"][:end, 0], k["o"] - 1 + np.arange(end))
                   and np.all(k["weights"][:1 + d] == 1) and k["weights"][1 + d] < 1
                   and not k["weights"][end:].any())
        check(f"delay {d}: each later chunk is guided by the previous one aligned by step, "
              f"{1 + d} rows frozen", ok)
    residual = ConstResidual()
    arm, _, _ = run(residual, base_cls=RtcLineBase, rtc_delay=1)
    first = [ch[0, 0] for ch in residual.chunks]
    check("the student sees each later chunk from the step it runs on, two steps (4 mm, "
          "0.08 units) past the observed pose rather than one",
          len(first) >= 3 and np.allclose(first[1:], 0.08), str(np.round(first, 3)))
    check("the residual's 5 rows cover every step a chunk runs (+2 cm y throughout)",
          np.allclose(np.array(arm.goals)[:, 1], 0.02, atol=1e-9))

    print("_run_episode with --gain-smooth")
    raw, _, _ = run(RampGainResidual())
    smooth, _, _ = run(RampGainResidual(), gain_smooth=3)
    ma = lambda v: [float(np.mean(v[max(0, i - 2):i + 1])) for i in range(len(v))]
    kp, kd = [a["kp"] for a in raw.sent], [a["kd"] for a in raw.sent]
    check("each step's kp/kd is the mean of the last 3 commanded, across chunk boundaries",
          len(kp) >= 10 and np.allclose([a["kp"] for a in smooth.sent], ma(kp))
          and np.allclose([a["kd"] for a in smooth.sent], ma(kd)))
    check("only the gains change",
          all(np.allclose([a[k] for k in a if k not in ("kp", "kd")],
                          [b[k] for k in b if k not in ("kp", "kd")]) for a, b in zip(raw.sent, smooth.sent)))
    one, _, _ = run(RampGainResidual(), gain_smooth=1)
    check("--gain-smooth 1 sends the gains as commanded",
          [a["kp"] for a in one.sent] == kp and [a["kd"] for a in one.sent] == kd)

    print("_run_episode with --exec-horizon / --base-exec-horizon")
    for res_h, base_h in ((1, 1), (1, 5), (2, 4), (5, 5)):
        tag = f"residual {res_h} / base {base_h}"
        residual = ConstResidual()
        arm, base, _ = run(residual, base_cls=RtcLineBase, horizons=(res_h, base_h))
        n, x = len(arm.sent), np.array(arm.goals)[:, 0]
        res_steps = [t for t in range(n) if (t % base_h) % res_h == 0]
        check(f"{tag}: every step's goal is the base plan's row for that step",
              n >= 15 and np.allclose(x, 0.45 + 0.002 * np.arange(n), atol=1e-9),
              str(np.round((x - 0.45) / 0.002, 2)))
        check(f"{tag}: the base plans every {base_h} step(s), from the two latest steps",
              [k["o"] for k in base.calls] == list(range(0, n, base_h))
              and all(k["steps"] == [max(k["o"] - 1, 0), k["o"]] for k in base.calls),
              str([k["o"] for k in base.calls]))
        check(f"{tag}: the residual is queried on steps {res_steps[:6]}...",
              len(residual.chunks) == len(res_steps), f"{len(residual.chunks)} queries")
        # Step 0's row is the start pose itself; every later query reads the arm a step behind.
        check(f"{tag}: the residual sees the plan from the step it runs on, one step "
              "(2 mm, 0.04 units) past the pose read then",
              all(abs(c[0, 0] - 0.04) < 1e-6 and len(c) == 10 for c in residual.chunks[1:]),
              str(np.round([c[0, 0] for c in residual.chunks], 3)))
        check(f"{tag}: the residual's +2 cm y holds on the base's y = 0 plan throughout",
              np.allclose(np.array(arm.goals)[:, 1], 0.02, atol=1e-9))

    print("_run_episode with a CHUNK_RELATIVE base")
    for label, kwargs in (("base only", {}), ("drifting arm", {"drift": (0.0, 0.0, 0.004)}),
                          ("prefetched", {"infer_lead": 2})):
        a_abs, _, r_abs = run(None, **kwargs)
        a_rel, _, r_rel = run(None, base_cls=RelLineBase, **kwargs)
        check(f"{label}: the same goals as the EE_POS base planning the same targets",
              len(a_abs.sent) == len(a_rel.sent)
              and all(np.allclose(list(x.values()), list(y.values()), atol=1e-6)
                      for x, y in zip(a_abs.sent, a_rel.sent))
              and np.allclose(r_abs.base_desired_pos, r_rel.base_desired_pos, atol=1e-6))
    res_abs, res_rel = ConstResidual(), ConstResidual()
    a_abs, _, _ = run(res_abs)
    a_rel, _, _ = run(res_rel, base_cls=RelLineBase)
    check("the residual sees the same normalised chunk from either base",
          len(res_abs.chunks) == len(res_rel.chunks)
          and all(np.allclose(x, y, atol=1e-5) for x, y in zip(res_abs.chunks, res_rel.chunks)))
    check("with the residual: the same goals",
          all(np.allclose(list(x.values()), list(y.values()), atol=1e-6)
              for x, y in zip(a_abs.sent, a_rel.sent)))


def check_gripper_sum() -> None:
    print("the residual's gripper, added up every frame")

    def walk(bases, residuals, start=0.0):
        g = ew.GripperSum()
        g.offset = start
        return np.array([g.step(b, r) for b, r in zip(bases, residuals)]), g

    down, _ = walk([1.0] * 12, [-0.2] * 12)
    check("0.2 a frame opens a closing base on the 6th frame and stops at -1",
          np.allclose(down, [0.8, 0.6, 0.4, 0.2, 0, -0.2, -0.4, -0.6, -0.8, -1, -1, -1]) and down[4] == 0,
          str(down))
    up, _ = walk([-1.0] * 12, [0.2] * 12)
    check("and closes an opening one the same way", np.allclose(up, -down))
    base = [-1.0] * 12 + [1.0] * 3 + [-1.0] * 3
    cmd, g = walk(base, [0.2] * 12 + [0.0] * 6)
    check("a base that switches to the forced side clears the offset, so its next switch works",
          np.allclose(cmd[10:], [1] * 5 + [-1] * 3) and g.offset == 0, str(cmd))
    cmd, _ = walk([1.0] * 50 + [1.0] * 6, [0.2] * 50 + [-0.2] * 6)
    check("pushing the way the base already goes does not wind up", np.isclose(cmd[-1], -0.2), str(cmd[-6:]))

    stub_terminal()

    class ClosedBase(LineBase):
        def infer(self, window):
            out = super().infer(window)
            out[:, 7] = 0.3
            return out

    class Opens(ConstResidual):
        gripper_running_sum = True

        def __init__(self):
            super().__init__()
            self.offsets, self.grips = [], []

        def infer(self, obs):
            out = np.array(super().infer(obs))
            self.offsets.append(float(obs["proprio"][17]))
            self.grips.append(np.array(obs["action_chunk"][:, 6]))
            out[:, 8] = -0.1
            return out

    want = np.maximum(1.0 - 0.1 * np.arange(1, 200), -1.0)
    want[9] = 0.0
    for tag, base_cls, kwargs, first in (
            ("one chunk at a time", ClosedBase, {}, lambda k: 5 * k),
            ("prefetched", ClosedBase, {"infer_lead": 2}, lambda k: max(5 * k - 2, 0)),
            ("residual every step", None, {"horizons": (1, 5)}, lambda k: k),
            ("--rtc", None, {"rtc_delay": 1}, lambda k: max(5 * k - 1, 0))):
        if base_cls is None:
            class base_cls(RtcLineBase):
                def sample(self, window, **guide):
                    full, norm = super().sample(window, **guide)
                    full = np.array(full)
                    full[:, 7] = 0.3
                    return full, norm
        arm, res = FakeArm(), Opens()
        run_residual._run_episode(arm, base_cls(), res, dataset=None, episode_time_s=0.6, fps=50.0, **kwargs)
        sent = ew.gripper_to_sim(np.array([a["r_gripper"] for a in arm.sent]))
        n = len(sent)
        check(f"{tag}: each executed frame is added once, across chunks",
              n >= 22 and np.allclose(sent, want[:n], atol=1e-5), str(np.round(sent, 2)))
        steps = [first(k) for k in range(len(res.offsets))]
        check(f"{tag}: the residual is told the offset in effect at the step it observed",
              np.allclose(res.offsets, [max(-0.1 * k, -2.0) for k in steps], atol=1e-5),
              str(np.round(res.offsets, 2)))
        check(f"{tag}: and sees a fully closed base", all(np.all(g == 1.0) for g in res.grips))

    class Old(Opens):
        gripper_running_sum = False

    arm = FakeArm()
    run_residual._run_episode(arm, ClosedBase(), Old(), dataset=None, episode_time_s=0.3, fps=50.0)
    check("an unstamped checkpoint still adds its gripper once per step",
          np.allclose(ew.gripper_to_sim(np.array([a["r_gripper"] for a in arm.sent])), 0.3, atol=1e-6),
          str([a["r_gripper"] for a in arm.sent]))


def main() -> int:
    check_helpers()
    check_gripper_sum()
    check_classifier()
    check_history()
    check_loop()
    check_episode_files()
    print("PASS" if not failures else f"FAIL: {', '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
