"""Full-stack equivalence tests: this stack vs robosuite's real OSC controller.

These deliberately do NOT test osc_torque_controller in isolation. Each case runs
a policy action through the whole path that hardware sees --

    BimanualFranka.send_action        (gains remap, delta scaling, goal composition,
                                       goal-orientation rule, safety shaping)
      -> MultiRobotWrapper goal push  (wire encoding)
      -> _ArmSession.set_osc_goal     (quat -> matrix, mode switch)
      -> _ArmSession._compute_tau     (Jacobian, mass matrix, the control law)
      -> _ArmSession._limit           (clamp + torque rate limit)

-- and compares the torque against robosuite's actual
``OperationalSpaceController`` class fed the equivalent normalized action.

Two things are stubbed, neither of which is under test: mujoco (robosuite's
Controller base imports it, but update() is overridden to inject real state) and
pylibfranka (the server imports it at module scope; the compute path only needs
a RobotState-shaped object and a model).

Run standalone (no pytest needed):

    python tests/control_tests/test_osc_stack.py
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
import types
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from sysid.multifast import MULTIFAST_DIR

_REPO = Path(__file__).resolve().parents[2]
_RS = str(MULTIFAST_DIR / "robosuite" / "robosuite")


# --------------------------------------------------------------------------
# robosuite's real controller, loaded without mujoco
# --------------------------------------------------------------------------

def _load_robosuite():
    mj = types.ModuleType("mujoco")
    mj.mj_fullM = lambda *a, **k: None
    sys.modules["mujoco"] = mj
    for name, path in (("robosuite", _RS), ("robosuite.utils", _RS + "/utils"),
                       ("robosuite.controllers", _RS + "/controllers")):
        m = types.ModuleType(name)
        m.__path__ = [path]
        sys.modules[name] = m
    macros = types.ModuleType("robosuite.macros")
    macros.ENABLE_NUMBA, macros.CACHE_NUMBA, macros.SIMULATION_TIMESTEP = True, True, 0.002
    sys.modules["robosuite.macros"] = macros

    def load(modname, path):
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
        return mod

    load("robosuite.utils.numba", f"{_RS}/utils/numba.py")
    load("robosuite.utils.transform_utils", f"{_RS}/utils/transform_utils.py")
    load("robosuite.utils.control_utils", f"{_RS}/utils/control_utils.py")
    load("robosuite.controllers.base_controller", f"{_RS}/controllers/base_controller.py")
    return load("robosuite.controllers.osc", f"{_RS}/controllers/osc.py")


_osc_mod = _load_robosuite()
from robosuite.utils.control_utils import orientation_error as rs_orientation_error  # noqa: E402


# --------------------------------------------------------------------------
# pylibfranka stub, so the real server module imports on the workstation
# --------------------------------------------------------------------------

def _stub_pylibfranka():
    pf = types.ModuleType("pylibfranka")

    class _Torques:
        def __init__(self, tau):
            self.tau_J = list(tau)

    class _RealtimeConfig:
        kEnforce = 0
        kIgnore = 1

    pf.Torques = _Torques
    pf.RealtimeConfig = _RealtimeConfig
    pf.Robot = object
    sys.modules["pylibfranka"] = pf


_stub_pylibfranka()

from lerobot_robot_bimanual_franka import ControlMode, SingleArmFranka, SingleArmFrankaConfig  # noqa: E402
import lerobot_robot_bimanual_franka.bimanual_franka as bfmod  # noqa: E402
from lerobot_robot_bimanual_franka import pylibfranka_control as srv  # noqa: E402
from lerobot_robot_bimanual_franka import pylibfranka_shm as _shm  # noqa: E402
from lerobot_robot_bimanual_franka.franka_jacobian import fk_chain, zero_jacobian  # noqa: E402
from lerobot_robot_bimanual_franka.osc_torque_controller import (  # noqa: E402
    DAMPING_EXP_SCALE, DAMPING_RATIO_LIMITS, DEFAULT_DAMPING_RATIO, DEFAULT_KP,
    DELTA_POS_MAX, DELTA_ROT_MAX, KP_EXP_SCALE, KP_LIMITS,
    OSCTorqueController, resolve_gains,
)
import _panda_plant as sim_dynamics  # noqa: E402  test fixture, see tests/control_tests/_panda_plant.py
from lerobot_robot_bimanual_franka import franka_process as _fp  # noqa: E402
from lerobot_robot_bimanual_franka import osc_torque_controller as _osc_ctrl_mod  # noqa: E402

RNG = np.random.default_rng(20260727)

# Measured on the right arm via libfranka Model.mass at the q below, so tests that
# care about conditioning use a real mass matrix rather than a synthetic SPD one.
REAL_Q = np.array([-0.064549, -0.010316, -0.206631, -2.232503, 0.296601, 2.048460, -0.124818])
REAL_M = np.array([
    [1.426654, 0.097576, 1.399142, -0.015600, -0.039852, -0.046474, 0.002390],
    [0.097576, 2.030185, 0.092572, -0.983097, -0.009118, -0.118825, -0.001640],
    [1.399142, 0.092572, 1.404409, -0.013515, -0.040171, -0.046279, 0.002405],
    [-0.015600, -0.983097, -0.013515, 1.121601, 0.010825, 0.141208, 0.000126],
    [-0.039852, -0.009118, -0.040171, 0.010825, 0.024808, 0.002881, 0.000871],
    [-0.046474, -0.118825, -0.046279, 0.141208, 0.002881, 0.041403, 0.000133],
    [0.002390, -0.001640, 0.002405, 0.000126, 0.000871, 0.000133, 0.001934],
])



# --------------------------------------------------------------------------
# Robot-state fixtures: self-consistent q / M / J / pose
# --------------------------------------------------------------------------

class FakeState:
    """RobotState-shaped, with libfranka's column-major O_T_EE."""

    def __init__(self, q, dq, ee_pos, R):
        self.q = tuple(float(x) for x in q)
        self.dq = tuple(float(x) for x in dq)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, ee_pos
        self.O_T_EE = tuple(float(x) for x in T.flatten(order="F"))
        self.tau_J_d = (0.0,) * 7


class FakeModel:
    def __init__(self, M, C):
        self._M, self._C = M, C

    def mass(self, _state):
        # libfranka returns the LINK inertia; the loop adds torque.rotor_inertia_kg_m2
        # back on (Model.mass omits the reflected rotor term -- 31x low on joint 7).
        # So hand back case["M"] MINUS rotor, and every comparison below stays a
        # statement about case["M"], which is the true plant inertia the law uses.
        M = self._M.copy()
        M[np.diag_indices(7)] -= srv._ROTOR_INERTIA
        return tuple(float(x) for x in M.flatten(order="F"))

    def coriolis(self, _state):
        return tuple(float(x) for x in self._C)

    def gravity(self, _state):
        return (0.0,) * 7


def make_case(rng, ee_z=0.45):
    """A physically self-consistent state: pose from FK of q, SPD mass matrix."""
    q = np.array([0.0, -0.4, 0.0, -2.0, 0.0, 1.8, 0.6]) + rng.normal(0, 0.25, 7)
    dq = rng.normal(0, 0.2, 7)
    chain = fk_chain(q)
    ee_pos = chain[7][:3, 3].copy()
    ee_pos[2] = ee_z                        # keep clear of the worktable brake
    R = chain[7][:3, :3].copy()
    A = rng.normal(0, 0.35, (7, 7))
    M = A @ A.T + np.eye(7) * 1.2
    C = rng.normal(0, 0.15, 7)
    J = zero_jacobian(q, ee_pos_base=ee_pos)
    return dict(q=q, dq=dq, ee_pos=ee_pos, R=R, M=M, C=C, J=J)


# --------------------------------------------------------------------------
# Our stack, end to end
# --------------------------------------------------------------------------

class _CapturingManager:
    def __init__(self, case):
        self.case = case
        self.osc_goals, self.joint_goals = [], []
        self.drivers = {"r": None}
        self.tuning = {}

    def _snap(self):
        c = self.case
        return (c["q"], c["dq"], c["J"], c["ee_pos"],
                Rotation.from_matrix(c["R"]).as_quat(), c["J"] @ c["dq"])

    def current_kinematic_state_batch(self, names, timeout_s=5.0):
        return {n: self._snap() for n in names}

    def current_kinematic_state(self, name, timeout_s=5.0):
        return self._snap()

    def move_osc_goal_batch(self, goals):
        self.osc_goals.append(goals)

    def move_joint_goal_batch(self, goals):
        self.joint_goals.append(goals)

    def move_joint_velocity_batch(self, vels, kd_scale=1.0):
        pass

    def set_tuning_all(self, **kw):
        self.tuning.update(kw)

    def stop_all_motion(self):
        pass

    def shutdown(self):
        pass

    @property
    def num_alive(self):
        return 1


class _FakeGripper:
    GRIPPER_TRUE_MAX_MM = 80.0
    position = 40.0

    def move(self, *a, **k):
        pass

    def home(self):
        return True

    def close(self):
        pass


class _PassThroughSafety:
    """ActionSafetyScreen is an addition robosuite has no equivalent of, so the
    parity tests must not run through it. It has its own test below."""

    goal_z_floor = -np.inf

    def shape_goal(self, goals):
        return goals

    @staticmethod
    def clamp_lead(goals, poses):
        return goals


# Every config field that reaches the control path, at its sim value. Parity is
# DEFINED at these, so anything tuned on the rig must be pinned here or the suite
# silently starts asserting "the rig matches the rig" -- which is how
# ee_rotation_fudge=0.35 turned 8 of these tests red with the stack untouched.
# test_every_hardware_knob_is_pinned checks this list is still complete.
_SIM_PARITY_KNOBS = {
    "kp_ori_scale": (1.0, 1.0, 1.0),
    "kp_pos_scale": (1.0, 1.0, 1.0),
    "kd_ori_scale": (1.0, 1.0, 1.0),
    "kd_pos_scale": (1.0, 1.0, 1.0),
    "ee_translation_fudge": 1.0,
    "ee_rotation_fudge": 1.0,
    "noise_pos_scale": 0.0,
    "noise_rot_scale": 0.0,
    "noise_joint_scale": 0.0,
}

# Reach the control loop through make_session, not the robot config.
_SESSION_KNOBS = {"friction_kc", "friction_kc_joint_pos", "friction_kc_joint_neg"}

# Transport, framing and perception: cannot reach the torque path.
_INERT_FIELDS = {
    "active_arms", "calibration_dir", "cameras", "control_mode", "depth",
    "depth_cam", "depth_center_arm", "depth_crop_radius_m", "id",
    "gripper_position_source", "r_gripper_ip", "r_gripper_port", "r_port", "r_robot_ip", "r_server_ip",
    # rig_profile selects arms/cameras/base poses. It reaches the torque path
    # only through the safety screen, which the parity harness bypasses.
    "rig_profile",
    "world_in_robot_quat_wxyz", "world_in_robot_translation_m",
}


def make_robot(case, mode=ControlMode.EE_DELTA, safety=False, **cfg_kw):
    bfmod.BimanualFranka._make_gripper = lambda self, arm: _FakeGripper()
    for knob, value in _SIM_PARITY_KNOBS.items():
        cfg_kw.setdefault(knob, value)
    cfg = SingleArmFrankaConfig(
        r_server_ip="x", r_robot_ip="y", r_gripper_ip="y", r_port=1,
        control_mode=mode, cameras={}, depth=False, depth_cam={}, **cfg_kw,
    )
    robot = SingleArmFranka(cfg)
    robot.robot_manager = _CapturingManager(case)
    robot._home_q["r"] = case["q"].copy()
    robot._osc_goal_ori["r"] = Rotation.from_matrix(case["R"])
    if not safety:
        robot.safety = _PassThroughSafety()
    return robot


def make_session(case, uncouple=True, friction_kc=0.0,
                 lambda_rcond=0.0, cross_coupling=False):
    """A real ControlLoop with only the fields the compute path touches.

    The loop now runs in its own process (pylibfranka_control), so the law under
    test lives there; pylibfranka_server is a shared-memory proxy with no control
    code in it at all.
    """
    s = object.__new__(srv.ControlLoop)
    s.robot_ip = "test"
    s.ch = None
    s.model = FakeModel(case["M"], case["C"])
    # lambda_rcond PINNED AT 0.0, for the reason _SIM_PARITY_KNOBS exists: robosuite
    # has no conditioning term, so a nonzero default here would have every parity test
    # comparing a conditioned law against an unconditioned one. The harness's mass
    # matrix makes that worse than it sounds -- make_case builds `A @ A.T + 1.2 I`,
    # not a mass matrix, and its lambda_full is far worse conditioned than a real
    # arm's (median smallest normalised singular value 0.0090 against 0.0289), so a
    # conditioning that engages at 2.9% of physical poses engages at 12.7% of these.
    # test_lambda_conditioning_* below drive it deliberately instead.
    # cross_coupling is pinned off for the same reason: it is a term robosuite does
    # not have at all, so with it on every parity case would compare two different
    # laws. test_cross_coupling_* below drive it deliberately.
    # Wrench caps pinned off: robosuite has none. test_wrench_cap_* drives them.
    s.osc = OSCTorqueController(num_joints=7, uncouple_pos_ori=uncouple,
                                lambda_rcond=lambda_rcond,
                                cross_coupling_compensation=cross_coupling,
                                ee_force_max=np.inf, ee_moment_max=np.inf)
    s.joint = srv.JointImpedanceController(num_joints=7)
    s._last_cmd_seq = -1.0
    s._goal_ts = 0.0
    s._last_mode = None
    s._stale = False
    s._last_J = None
    s._last_J_q = None
    # Post-fault re-anchor flag and the torn-read fallback goal. Both are read on
    # the compute path, so object.__new__ must seed them or every OSC test errors.
    s._reanchor = False
    s._last_goal = None
    s._last_tau = np.zeros(7)
    s.clamp_trips = 0
    s.recovery_count = 0
    # uncoupling is an OSCTorqueController constructor arg (osc.py's own), set
    # above; only friction_kc still reaches the loop through the goal block.
    s._test_tuning = dict(friction_kc=friction_kc)
    return s


def _goal_block(session, goal_pos, goal_quat, kp, kd, ns):
    """Build the shared-memory goal the control process would have read."""
    g = np.zeros(_shm.GOAL_SIZE)
    t = session._test_tuning
    g[_shm.G_MODE] = _shm.MODE_OSC
    g[_shm.G_CMD_SEQ] = session._last_cmd_seq + 1.0     # force a fresh apply
    g[_shm.G_POS] = goal_pos
    g[_shm.G_QUAT] = goal_quat
    g[_shm.G_KP] = kp
    g[_shm.G_KD] = kd
    g[_shm.G_NULLSPACE] = np.zeros(7) if ns is None else ns
    g[_shm.G_FRICTION_KC_POS] = t["friction_kc"]
    g[_shm.G_FRICTION_KC_NEG] = t["friction_kc"]
    return g


def our_torque(robot, session, action, case, ignore_action=False):
    """Drive the real send_action -> goal block -> _compute_tau path."""
    robot.send_action(dict(action), ignore_action=ignore_action)
    g = _goal_block(session, *robot.robot_manager.osc_goals[-1]["r"])
    state = FakeState(case["q"], case["dq"], case["ee_pos"], case["R"])
    tau, _q, _dq, _ = session._compute_tau(state, g)
    return tau


# --------------------------------------------------------------------------
# robosuite reference
# --------------------------------------------------------------------------

class _FakeSim:
    def forward(self):
        pass


class RefOSC(_osc_mod.OperationalSpaceController):
    def __init__(self, case, **kw):
        self._case = case
        super().__init__(
            sim=_FakeSim(), eef_name="eef",
            actuator_range=(-np.full(7, 1e4), np.full(7, 1e4)),
            joint_indexes={"joints": list(range(7)), "qpos": list(range(7)), "qvel": list(range(7))},
            **kw,
        )

    def update(self, force=False):
        c = self._case
        tw = c["J"] @ c["dq"]
        self.ee_pos = np.array(c["ee_pos"])
        self.ee_ori_mat = np.array(c["R"])
        self.ee_pos_vel, self.ee_ori_vel = tw[:3], tw[3:]
        self.joint_pos, self.joint_vel = np.array(c["q"]), np.array(c["dq"])
        self.J_pos, self.J_ori, self.J_full = c["J"][:3], c["J"][3:], np.array(c["J"])
        self.mass_matrix = np.array(c["M"])
        self.new_update = False

    @property
    def torque_compensation(self):
        # libfranka gravity-compensates internally; the hardware analogue of
        # mujoco's qfrc_bias is the Coriolis term alone.
        return np.array(self._case["C"])


def ref_torque(case, dpos_norm, drot_norm, a_kp, a_kd, uncouple=True, absolute=None):
    ctrl = RefOSC(
        case, input_max=1, input_min=-1,
        output_max=(DELTA_POS_MAX,) * 3 + (DELTA_ROT_MAX,) * 3,
        output_min=(-DELTA_POS_MAX,) * 3 + (-DELTA_ROT_MAX,) * 3,
        kp=DEFAULT_KP, damping_ratio=DEFAULT_DAMPING_RATIO, impedance_mode="variable",
        kp_limits=KP_LIMITS, damping_ratio_limits=DAMPING_RATIO_LIMITS,
        control_ori=True, control_delta=absolute is None, uncouple_pos_ori=uncouple,
    )
    ctrl.initial_joint = np.array(case["q"])
    # The libero wrapper's exponential remap is what produces robosuite's raw gains.
    kp_raw = np.full(6, DEFAULT_KP * KP_EXP_SCALE ** a_kp)
    damp_raw = np.full(6, DEFAULT_DAMPING_RATIO * DAMPING_EXP_SCALE ** a_kd)
    if absolute is None:
        ctrl.set_goal(np.concatenate([damp_raw, kp_raw, dpos_norm, drot_norm]))
    else:
        ctrl.set_goal(np.concatenate([damp_raw, kp_raw, absolute[:3], absolute[3:]]))
    return ctrl.run_controller()


def ee_delta_action(dpos_norm, drot_norm, a_kp=0.0, a_kd=0.0):
    """The action BimanualFranka expects: deltas already in output units."""
    dq = Rotation.from_rotvec(np.asarray(drot_norm) * DELTA_ROT_MAX).as_quat()
    dp = np.asarray(dpos_norm) * DELTA_POS_MAX
    return {"r_x": dp[0], "r_y": dp[1], "r_z": dp[2],
            "r_qx": dq[0], "r_qy": dq[1], "r_qz": dq[2], "r_qw": dq[3],
            "r_gripper": 0.0, "kp": a_kp, "kd": a_kd}


def _rel(a, b):
    return float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1.0)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def test_gains_match_the_sim_wrapper():
    """resolve_gains == libero.py exponential remap + osc.py's clip."""
    for a_kp, a_kd in [(-1, -1), (-0.5, 0.3), (0, 0), (0.5, -0.5), (1, 1), (0.2, 0.9)]:
        kp, kd = resolve_gains(a_kp, a_kd)
        ref_kp = np.clip(DEFAULT_KP * KP_EXP_SCALE ** a_kp, 0, 1500)
        ref_ratio = np.clip(DEFAULT_DAMPING_RATIO * DAMPING_EXP_SCALE ** a_kd, 0, 10)
        assert np.allclose(kp, ref_kp), (a_kp, kp, ref_kp)
        assert np.allclose(kd, 2 * np.sqrt(ref_kp) * ref_ratio), (a_kd, kd)


def _sim_controller_block():
    """The sim's resolved controller gains, or None if multi-fast is absent.

    cfg/fast_default.yaml's controller block interpolates its gains out of the
    selected plant preset (`kp: ${plant.kp}`), so the values have to be followed
    into cfg/plant/<default>.yaml. The limits and the gain-map base stay literal
    in the controller block itself.
    """
    import re
    root = MULTIFAST_DIR / "cfg"
    cfg, plant = root / "fast_default.yaml", root / "plant" / "default.yaml"
    if not (cfg.exists() and plant.exists()):
        return None
    block = re.search(r"^controller:\n((?:[ \t]+.*\n|\n)+)", cfg.read_text(), re.M)
    assert block, "no controller: block in fast_default.yaml"

    def num(text, key, required=True):
        m = re.search(rf"^\s*{key}:\s*(\[.*?\]|[-\d.eE+]+)", text, re.M)
        assert m or not required, f"{key} missing from the sim controller/plant config"
        return eval(m.group(1)) if m else None  # noqa: S307 -- a float or list of floats

    text, plant_text = block.group(1), plant.read_text()
    return dict(
        kp=num(plant_text, "kp"),
        damping=num(plant_text, "damping"),
        kp_limits=num(text, "kp_limits"),
        damping_limits=num(text, "damping_limits"),
        gain_exp_base=num(text, "gain_exp_base"),
    )


def test_gain_constants_match_the_sim_controller_config():
    """The remap's SHAPE comes from the sim's own controller block.

    The limits and the exponential base define what a gain action means, so they
    must match the sim exactly. The base is the one that bit: libero.py pins it
    (`gain_exp_base`, default 10.0) and explicitly does NOT derive it from
    kp_limits[1]/kp, because a plant fit is allowed to move the default kp off 150
    and a gain action must keep meaning "log10 multiplier on the default". Deriving
    it here re-coupled the two, so default_kp 150 -> 125 silently took the base
    10 -> 12.

    default_kp itself is deliberately allowed to differ; see
    test_default_kp_matches_the_sim_plant.
    """
    sim = _sim_controller_block()
    if sim is None:
        return "skipped: multi-fast not checked out"

    from lerobot_robot_bimanual_franka.osc_torque_controller import (
        DAMPING_EXP_SCALE, DAMPING_RATIO_LIMITS, DEFAULT_DAMPING_RATIO, KP_EXP_SCALE,
    )
    assert tuple(KP_LIMITS) == tuple(sim["kp_limits"]), f"kp_limits {KP_LIMITS} vs sim {sim['kp_limits']}"
    assert tuple(DAMPING_RATIO_LIMITS) == tuple(sim["damping_limits"])
    assert DEFAULT_DAMPING_RATIO == sim["damping"], (
        f"damping ratio {DEFAULT_DAMPING_RATIO} vs sim {sim['damping']}")
    base = sim["gain_exp_base"]
    assert np.isclose(KP_EXP_SCALE, base), f"kp exp base {KP_EXP_SCALE} vs sim {base}"
    assert np.isclose(DAMPING_EXP_SCALE, base), f"kd exp base {DAMPING_EXP_SCALE} vs sim {base}"
    return (f"limits {sim['kp_limits']}/{sim['damping_limits']}, "
            f"gain_exp_base={base:g} (pinned, not derived)")


def test_default_kp_matches_the_sim_plant():
    """The ONE place the real arm's default stiffness is compared to the sim's.

    Deliberately its own test. default_kp is the only value under `torque:` that
    is a property of this arm rather than a copy of the sim's, so a deviation has
    to be visible -- but it must not surface as thirteen controller regressions,
    because the controller is not what deviated. Everything else in the gain path
    is pinned by test_gain_constants_match_the_sim_controller_config.
    """
    sim = _sim_controller_block()
    if sim is None:
        return "skipped: multi-fast not checked out"
    from lerobot_robot_bimanual_franka.osc_torque_controller import DEFAULT_KP

    sim_kp = sim["kp"]
    assert np.isscalar(sim_kp), (
        f"the sim plant's kp is a {type(sim_kp).__name__} ({sim_kp}); this stack's "
        "default_kp is a scalar, so a per-axis plant fit cannot be represented -- "
        "carry the split in tuning.kp_pos_scale / kp_ori_scale instead")
    if np.isclose(DEFAULT_KP, sim_kp):
        return f"kp={DEFAULT_KP:g}, matches the sim plant"
    return (f"DEVIATION (declared): default_kp={DEFAULT_KP:g} vs sim plant {sim_kp:g}. "
            f"A policy trained at {sim_kp:g} is driven at {DEFAULT_KP / sim_kp:.2f}x here.")


def test_gain_channels_sweep_against_robosuite():
    """kp and kd actions, swept in isolation against robosuite's real set_goal.

    The other tests randomise the gains alongside the delta; this pins the gain
    channel on its own -- both ends of the action range, both channels, at a
    fixed pose error -- so a remap error cannot hide behind a small delta.
    """
    rng = np.random.default_rng(77)
    case = make_case(rng)
    dpos, drot = np.array([0.6, -0.4, 0.3]), np.array([0.2, 0.5, -0.3])
    worst = 0.0
    for a_kp in (-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0):
        for a_kd in (-1.0, -0.4, 0.0, 0.4, 1.0):
            ours = our_torque(make_robot(case), make_session(case),
                              ee_delta_action(dpos, drot, a_kp, a_kd), case)
            ref = ref_torque(case, dpos, drot, a_kp, a_kd)
            err = _rel(ours, ref)
            assert err < 1e-5, f"a_kp={a_kp} a_kd={a_kd}: rel err {err:.2e}"
            worst = max(worst, err)

    # The endpoints are the pinned exponential map, then the sim's clip -- in that
    # order. They coincide with the clip limit only when default_kp * base happens
    # to equal it, which is NOT an invariant: the base is pinned at 10 and a plant
    # fit is free to move the default, so asserting saturation here was asserting
    # that the base is kp_limits[1]/default_kp -- the very coupling that drifted.
    kp_hi, kd_hi = resolve_gains(1.0, 1.0)
    kp_lo, _ = resolve_gains(-1.0, 0.0)
    kp_hi_want = min(DEFAULT_KP * KP_EXP_SCALE, KP_LIMITS[1])
    assert np.allclose(kp_hi, kp_hi_want), f"a_kp=+1 gave {kp_hi[0]}, not {kp_hi_want}"
    assert np.allclose(kp_lo, DEFAULT_KP / KP_EXP_SCALE)
    assert np.allclose(kd_hi, 2 * np.sqrt(kp_hi_want) * DAMPING_RATIO_LIMITS[1])
    return (f"35 (a_kp, a_kd) pairs, worst rel err {worst:.2e}; "
            f"a_kp=+1 -> kp {kp_hi_want:g} (limit {KP_LIMITS[1]:g})")


def test_kd_scales_damp_without_stiffening():
    """kd_*_scale is the knob for an axis that oscillates; kp_*_scale is not.

    The settling speed is v = (kp/kd)*delta. kp_*_scale re-derives the ratio as
    sqrt(kp6/kp), so kp/kd is invariant and raising it only stiffens an already
    lively axis. kd_*_scale multiplies the damping ratio, which is the only path
    that lowers kp/kd.
    """
    kp0, kd0 = resolve_gains(0.0, 0.0)

    # A kd scale: damping up by exactly the factor, stiffness untouched.
    for s in (1.5, 2.0, 4.0):
        kp, kd = resolve_gains(0.0, 0.0, kd_pos_scale=s)
        assert np.allclose(kp, kp0), "kd_pos_scale moved the stiffness"
        assert np.allclose(kd[:3], kd0[:3] * s), f"kd_pos_scale={s} did not scale kd"
        assert np.allclose(kd[3:], kd0[3:]), "kd_pos_scale leaked into orientation"
        assert np.allclose((kp[:3] / kd[:3]) * s, kp0[:3] / kd0[:3]), "slew rate wrong"

    kp, kd = resolve_gains(0.0, 0.0, kd_ori_scale=3.0)
    assert np.allclose(kd[3:], kd0[3:] * 3.0) and np.allclose(kd[:3], kd0[:3])
    assert np.allclose(kp, kp0), "kd_ori_scale moved the stiffness"

    # By contrast a kp scale cannot calm anything: kp/kd is unchanged.
    kp, kd = resolve_gains(0.0, 0.0, kp_pos_scale=4.0)
    assert np.allclose(kp[:3] / kd[:3], kp0[:3] / kd0[:3]), (
        "kp_pos_scale changed the slew rate; it is a stiffness knob only")
    assert np.all(kp[:3] > kp0[:3])

    # Per-axis, and still inside osc.py's damping_ratio_limits at the extreme.
    kp, kd = resolve_gains(0.0, 0.0, kd_pos_scale=(1.0, 2.0, 3.0))
    assert np.allclose(kd[:3] / kd0[:3], [1.0, 2.0, 3.0])
    _, kd_max = resolve_gains(0.0, 1.0, kd_pos_scale=100.0)   # ratio already at the cap
    assert np.allclose(kd_max[:3], 2 * np.sqrt(DEFAULT_KP) * DAMPING_RATIO_LIMITS[1]), (
        "a kd scale escaped the sim's damping_ratio_limits")
    return "damping-only, per axis, clipped at the sim's damping_ratio_limits"


def test_delta_scaling_matches_scale_action():
    """Our clip-at-output-bound == osc.py's clip-then-scale."""
    ref = RefOSC(make_case(np.random.default_rng(0)), input_max=1, input_min=-1,
                 output_max=(DELTA_POS_MAX,) * 3 + (DELTA_ROT_MAX,) * 3,
                 output_min=(-DELTA_POS_MAX,) * 3 + (-DELTA_ROT_MAX,) * 3,
                 kp=DEFAULT_KP, damping_ratio=DEFAULT_DAMPING_RATIO, impedance_mode="variable",
                 kp_limits=KP_LIMITS, damping_ratio_limits=DAMPING_RATIO_LIMITS)
    from lerobot_robot_bimanual_franka.osc_torque_controller import clip_delta
    rng = np.random.default_rng(5)
    for _ in range(50):
        raw = rng.uniform(-3, 3, 6)
        scaled = ref.scale_action(raw)
        ours_p, ours_r = clip_delta(raw[:3] * DELTA_POS_MAX, raw[3:] * DELTA_ROT_MAX)
        assert np.allclose(np.concatenate([ours_p, ours_r]), scaled, atol=1e-12)


def test_ee_delta_torque_matches_robosuite():
    """Whole EE_DELTA path vs robosuite's real controller, many states/actions."""
    rng = np.random.default_rng(1)
    worst = 0.0
    for i in range(40):
        case = make_case(rng)
        dpos = np.zeros(3) if i % 5 == 4 else rng.uniform(-1, 1, 3)
        drot = np.zeros(3) if i % 2 == 0 else rng.uniform(-1, 1, 3)
        a_kp, a_kd = rng.uniform(-1, 1), rng.uniform(-1, 1)

        robot = make_robot(case)
        session = make_session(case)
        ours = our_torque(robot, session, ee_delta_action(dpos, drot, a_kp, a_kd), case)
        ref = ref_torque(case, dpos, drot, a_kp, a_kd)
        worst = max(worst, _rel(ours, ref))
        assert _rel(ours, ref) < 1e-5, f"trial {i}: rel err {_rel(ours, ref):.2e}"
    assert worst < 1e-5
    return f"worst relative error {worst:.2e} over 40 states"


def test_ee_pos_torque_matches_robosuite():
    """EE_POS: absolute pose goal, control_delta=False on the reference."""
    rng = np.random.default_rng(2)
    worst = 0.0
    for i in range(20):
        case = make_case(rng)
        target_p = case["ee_pos"] + rng.uniform(-0.05, 0.05, 3)
        target_r = Rotation.from_rotvec(rng.uniform(-0.3, 0.3, 3)) * Rotation.from_matrix(case["R"])
        a_kp, a_kd = rng.uniform(-1, 1), rng.uniform(-1, 1)
        tq = target_r.as_quat()

        robot = make_robot(case, mode=ControlMode.EE_POS)
        session = make_session(case)
        action = {"r_x": target_p[0], "r_y": target_p[1], "r_z": target_p[2],
                  "r_qx": tq[0], "r_qy": tq[1], "r_qz": tq[2], "r_qw": tq[3],
                  "r_gripper": 0.0, "kp": a_kp, "kd": a_kd}
        ours = our_torque(robot, session, action, case)

        # robosuite absolute mode takes pos + axis-angle.
        absolute = np.concatenate([target_p, target_r.as_rotvec()])
        ref = ref_torque(case, None, None, a_kp, a_kd, absolute=absolute)
        worst = max(worst, _rel(ours, ref))
        assert _rel(ours, ref) < 1e-5, f"trial {i}: rel err {_rel(ours, ref):.2e}"
    return f"worst relative error {worst:.2e} over 20 states"


AXIS_LABELS = ("+X", "+Y", "+Z", "roll(X)", "pitch(Y)", "yaw(Z)")


def _per_axis_sweep(axis_index, is_rotation, uncouple, rng, trials=4):
    """Worst relative torque error for one isolated axis, swept over sign,
    magnitude, gains and robot configuration."""
    worst = 0.0
    for sign in (+1.0, -1.0):
        for mag in (0.1, 0.5, 1.0):
            for _ in range(trials):
                case = make_case(rng)
                dpos, drot = np.zeros(3), np.zeros(3)
                (drot if is_rotation else dpos)[axis_index] = sign * mag
                a_kp, a_kd = rng.uniform(-1, 1), rng.uniform(-1, 1)

                robot = make_robot(case)
                session = make_session(case, uncouple=uncouple)
                ours = our_torque(robot, session,
                                  ee_delta_action(dpos, drot, a_kp, a_kd), case)
                ref = ref_torque(case, dpos, drot, a_kp, a_kd, uncouple=uncouple)
                err = _rel(ours, ref)
                assert err < 1e-5, (
                    f"{AXIS_LABELS[axis_index + (3 if is_rotation else 0)]} "
                    f"sign={sign:+.0f} mag={mag} uncouple={uncouple}: rel err {err:.2e}"
                )
                worst = max(worst, err)
    return worst


def test_each_translation_axis_matches_robosuite():
    """+X, +Y, +Z in isolation, both signs, both uncouple_pos_ori settings."""
    rng = np.random.default_rng(41)
    notes = []
    for uncouple in (True, False):
        per = [_per_axis_sweep(i, False, uncouple, rng) for i in range(3)]
        notes.append("uncouple=%s " % uncouple
                     + " ".join(f"{AXIS_LABELS[i]} {per[i]:.1e}" for i in range(3)))
    return " | ".join(notes)


def test_each_rotation_axis_matches_robosuite():
    """roll, pitch, yaw in isolation -- the axes that stalled on hardware."""
    rng = np.random.default_rng(42)
    notes = []
    for uncouple in (True, False):
        per = [_per_axis_sweep(i, True, uncouple, rng) for i in range(3)]
        notes.append("uncouple=%s " % uncouple
                     + " ".join(f"{AXIS_LABELS[i + 3]} {per[i]:.1e}" for i in range(3)))
    return " | ".join(notes)


def test_each_axis_goal_pose_matches_robosuite():
    """The goal itself, per axis, not just the torque it produces.

    A goal built on the wrong axis could still yield a matching torque if the
    reference were fed the same wrong goal, so check the composition directly
    against set_goal_position / set_goal_orientation.
    """
    rng = np.random.default_rng(43)
    for axis in range(6):
        for sign in (+1.0, -1.0):
            case = make_case(rng)
            dpos, drot = np.zeros(3), np.zeros(3)
            if axis < 3:
                dpos[axis] = sign * 0.7
            else:
                drot[axis - 3] = sign * 0.7

            robot = make_robot(case)
            robot.send_action(ee_delta_action(dpos, drot))
            goal_p, goal_q = robot.robot_manager.osc_goals[-1]["r"][:2]

            ref = RefOSC(case, input_max=1, input_min=-1,
                         output_max=(DELTA_POS_MAX,) * 3 + (DELTA_ROT_MAX,) * 3,
                         output_min=(-DELTA_POS_MAX,) * 3 + (-DELTA_ROT_MAX,) * 3,
                         kp=DEFAULT_KP, damping_ratio=DEFAULT_DAMPING_RATIO, impedance_mode="variable",
                         kp_limits=KP_LIMITS, damping_ratio_limits=DAMPING_RATIO_LIMITS)
            ref.set_goal(np.concatenate([np.full(6, DEFAULT_DAMPING_RATIO), np.full(6, DEFAULT_KP), dpos, drot]))

            assert np.allclose(goal_p, ref.goal_pos, atol=1e-12), (
                f"{AXIS_LABELS[axis]} sign={sign:+.0f}: goal_pos {goal_p} vs {ref.goal_pos}")
            ours_R = Rotation.from_quat(goal_q).as_matrix()
            assert np.max(np.abs(ours_R - ref.goal_ori)) < 1e-5, (
                f"{AXIS_LABELS[axis]} sign={sign:+.0f}: goal_ori diverged")


def test_each_axis_moves_the_commanded_direction():
    """Sanity on the physics, not just agreement.

    With uncouple_pos_ori=False the task-space response is exactly the commanded
    acceleration, so a single-axis goal must produce acceleration on that axis
    and zero on the other five.

    Note the rotation channel is kp * orientation_error(), and osc.py's
    orientation_error is the sin-based 0.5*sum(rc_i x rd_i) formula -- for a
    single-axis rotation of angle t it returns sin(t), not t. At the 0.5 rad
    envelope bound that is a 4% shortfall. Faithful to sim, so expected here.
    """
    rng = np.random.default_rng(44)
    for axis in range(6):
        case = make_case(rng)
        case["dq"] = np.zeros(7)          # no damping term, isolate the kp response
        dpos, drot = np.zeros(3), np.zeros(3)
        if axis < 3:
            dpos[axis] = 1.0
        else:
            drot[axis - 3] = 1.0

        session = make_session(case, uncouple=False)
        tau = our_torque(make_robot(case), session, ee_delta_action(dpos, drot), case)
        accel = case["J"] @ np.linalg.inv(case["M"]) @ (tau - case["C"])

        if axis < 3:
            want = np.concatenate([dpos * DELTA_POS_MAX * DEFAULT_KP, np.zeros(3)])
        else:
            goal_R = Rotation.from_rotvec(drot * DELTA_ROT_MAX).as_matrix() @ case["R"]
            want = np.concatenate([np.zeros(3), DEFAULT_KP * rs_orientation_error(goal_R, case["R"])])
        assert np.allclose(accel, want, rtol=1e-6, atol=1e-6), (
            f"{AXIS_LABELS[axis]}: accel {np.round(accel, 3)} vs expected {np.round(want, 3)}")

        # The commanded channel must dominate; the other five must be zero.
        on_axis = accel[axis]
        off = np.delete(accel, axis)
        assert abs(on_axis) > 1e-6, f"{AXIS_LABELS[axis]}: no response on its own axis"
        assert np.max(np.abs(off)) < 1e-6 * max(abs(on_axis), 1.0), (
            f"{AXIS_LABELS[axis]}: cross-axis leak {np.max(np.abs(off)):.2e}")


def test_orientation_error_is_sin_based_like_robosuite():
    """Pin the behaviour the previous test's expectation depends on: our port
    and osc.py agree that a t-radian single-axis error reports sin(t)."""
    R0 = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    from lerobot_robot_bimanual_franka.osc_torque_controller import orientation_error as ours_oe
    for t in (0.05, 0.2, 0.5, 1.0):
        for axis in range(3):
            v = np.zeros(3); v[axis] = t
            goal = Rotation.from_rotvec(v).as_matrix() @ R0
            ours = ours_oe(goal, R0)
            theirs = rs_orientation_error(goal, R0)
            assert np.allclose(ours, theirs, atol=1e-12), (t, axis)
            assert np.isclose(ours[axis], np.sin(t), atol=1e-9), (
                f"expected sin({t})={np.sin(t):.4f}, got {ours[axis]:.4f}")


def _advance(case, tau, dt=0.01, dq_cap=1.5):
    """Integrate the arm forward one step and re-derive the pose from FK.

    Makes the trajectory test a genuine walk through configuration space rather
    than the same static comparison repeated. Both controllers are handed this
    same evolved state, so the comparison stays fair; M and C are held fixed
    because their physical accuracy is irrelevant to an equivalence check.
    """
    ddq = np.linalg.inv(case["M"]) @ (tau - case["C"])
    case["dq"] = np.clip(case["dq"] + ddq * dt, -dq_cap, dq_cap)
    case["q"] = case["q"] + case["dq"] * dt
    chain = fk_chain(case["q"])
    case["ee_pos"] = chain[7][:3, 3].copy()
    case["R"] = chain[7][:3, :3].copy()
    case["J"] = zero_jacobian(case["q"], ee_pos_base=case["ee_pos"])


def test_ee_delta_trajectory_over_all_axis_combinations():
    """A whole EE_DELTA trajectory: every combination of translation and rotation
    axis signs, driven step by step, with the arm state evolving between steps.

    This is the test that would catch a divergence the single-step cases cannot:
    goal_ori is carried across steps, so any disagreement about when it is
    rewritten compounds down the trajectory instead of cancelling.
    """
    rng = np.random.default_rng(61)
    case = make_case(rng)
    robot = make_robot(case)
    session = make_session(case)
    ref = RefOSC(case, input_max=1, input_min=-1,
                 output_max=(DELTA_POS_MAX,) * 3 + (DELTA_ROT_MAX,) * 3,
                 output_min=(-DELTA_POS_MAX,) * 3 + (-DELTA_ROT_MAX,) * 3,
                 kp=DEFAULT_KP, damping_ratio=DEFAULT_DAMPING_RATIO, impedance_mode="variable",
                 kp_limits=KP_LIMITS, damping_ratio_limits=DAMPING_RATIO_LIMITS)
    ref.initial_joint = case["q"].copy()

    levels = (-1.0, 0.0, 1.0)
    combos = [(np.array(t, dtype=float), np.array(r, dtype=float))
              for t in itertools.product(levels, repeat=3)
              for r in itertools.product(levels, repeat=3)]
    assert len(combos) == 3 ** 6 == 729

    worst, worst_at = 0.0, None
    worst_goal_ori = 0.0
    for step, (dpos, drot) in enumerate(combos):
        a_kp, a_kd = float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3))
        kp_raw, damp_raw = np.full(6, DEFAULT_KP * KP_EXP_SCALE ** a_kp), np.full(6, DEFAULT_DAMPING_RATIO * DAMPING_EXP_SCALE ** a_kd)

        ours = our_torque(robot, session, ee_delta_action(dpos, drot, a_kp, a_kd), case)
        ref.set_goal(np.concatenate([damp_raw, kp_raw, dpos, drot]))
        theirs = ref.run_controller()

        err = _rel(ours, theirs)
        if err > worst:
            worst, worst_at = err, (step, dpos.astype(int).tolist(), drot.astype(int).tolist())
        assert err < 1e-5, f"step {step} dpos={dpos} drot={drot}: rel err {err:.2e}"

        # The carried goal orientation must stay in lockstep too.
        ours_R = Rotation.from_quat(robot.robot_manager.osc_goals[-1]["r"][1]).as_matrix()
        goal_err = float(np.max(np.abs(ours_R - ref.goal_ori)))
        worst_goal_ori = max(worst_goal_ori, goal_err)
        assert goal_err < 1e-5, f"step {step}: goal_ori diverged by {goal_err:.2e}"

        _advance(case, ours)

    assert np.all(np.isfinite(case["q"])), "trajectory left the valid region"
    return (f"729 steps, worst tau {worst:.2e} at step {worst_at[0]} "
            f"dpos={worst_at[1]} drot={worst_at[2]}, worst goal_ori {worst_goal_ori:.2e}")


def test_ee_delta_trajectory_uncoupled_variant():
    """Same trajectory shape under uncouple_pos_ori=False, the setting teleop
    actually runs, over a shuffled walk so the state history differs."""
    rng = np.random.default_rng(62)
    case = make_case(rng)
    robot = make_robot(case)
    session = make_session(case, uncouple=False)
    ref = RefOSC(case, input_max=1, input_min=-1,
                 output_max=(DELTA_POS_MAX,) * 3 + (DELTA_ROT_MAX,) * 3,
                 output_min=(-DELTA_POS_MAX,) * 3 + (-DELTA_ROT_MAX,) * 3,
                 kp=DEFAULT_KP, damping_ratio=DEFAULT_DAMPING_RATIO, impedance_mode="variable",
                 kp_limits=KP_LIMITS, damping_ratio_limits=DAMPING_RATIO_LIMITS,
                 uncouple_pos_ori=False)
    ref.initial_joint = case["q"].copy()

    levels = (-1.0, 0.0, 1.0)
    combos = [(np.array(t, dtype=float), np.array(r, dtype=float))
              for t in itertools.product(levels, repeat=3)
              for r in itertools.product(levels, repeat=3)]
    rng.shuffle(combos)

    worst = 0.0
    for step, (dpos, drot) in enumerate(combos):
        ours = our_torque(robot, session, ee_delta_action(dpos, drot), case)
        ref.set_goal(np.concatenate([np.full(6, DEFAULT_DAMPING_RATIO), np.full(6, DEFAULT_KP), dpos, drot]))
        theirs = ref.run_controller()
        err = _rel(ours, theirs)
        worst = max(worst, err)
        assert err < 1e-5, f"step {step} dpos={dpos} drot={drot}: rel err {err:.2e}"
        _advance(case, ours)
    return f"729 shuffled steps, uncouple=False, worst tau {worst:.2e}"


def test_uncouple_flag_matches_robosuite_both_ways():
    rng = np.random.default_rng(3)
    for uncouple in (True, False):
        for i in range(10):
            case = make_case(rng)
            dpos, drot = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
            robot = make_robot(case)
            session = make_session(case, uncouple=uncouple)
            ours = our_torque(robot, session, ee_delta_action(dpos, drot), case)
            ref = ref_torque(case, dpos, drot, 0.0, 0.0, uncouple=uncouple)
            assert _rel(ours, ref) < 1e-5, f"uncouple={uncouple} trial {i}"


def test_goal_orientation_held_across_zero_rotation_steps():
    """osc.py rewrites goal_ori only on a nonzero rotation delta; so must we."""
    rng = np.random.default_rng(4)
    case = make_case(rng)
    robot = make_robot(case)
    ref = RefOSC(case, input_max=1, input_min=-1,
                 output_max=(DELTA_POS_MAX,) * 3 + (DELTA_ROT_MAX,) * 3,
                 output_min=(-DELTA_POS_MAX,) * 3 + (-DELTA_ROT_MAX,) * 3,
                 kp=DEFAULT_KP, damping_ratio=DEFAULT_DAMPING_RATIO, impedance_mode="variable",
                 kp_limits=KP_LIMITS, damping_ratio_limits=DAMPING_RATIO_LIMITS)
    kp_raw, damp_raw = np.full(6, DEFAULT_KP), np.full(6, DEFAULT_DAMPING_RATIO)

    seq = [([0.3, 0, 0], [0, 0, 0.4]), ([0.3, 0, 0], [0, 0, 0]),
           ([0, 0.2, 0], [0, 0, 0]), ([0, 0, 0.1], [0.2, 0, 0]), ([0, 0, 0], [0, 0, 0])]
    for dpos, drot in seq:
        robot.send_action(ee_delta_action(dpos, drot))
        ref.set_goal(np.concatenate([damp_raw, kp_raw, dpos, drot]))
        ours_q = robot.robot_manager.osc_goals[-1]["r"][1]
        ours_R = Rotation.from_quat(ours_q).as_matrix()
        # robosuite's quat2mat rounds through float32, hence the loose tol.
        assert np.max(np.abs(ours_R - ref.goal_ori)) < 1e-5, (dpos, drot)


def test_nullspace_reference_is_the_home_configuration():
    rng = np.random.default_rng(6)
    case = make_case(rng)
    robot = make_robot(case)
    robot.send_action(ee_delta_action([0.1, 0, 0], [0, 0, 0]))
    ns = robot.robot_manager.osc_goals[-1]["r"][4]
    assert np.allclose(ns, case["q"])


def test_control_decimation_matches_robosuite_substep_rate():
    """The law must run at the sim's rate, not the robot's.

    robosuite calls run_controller() once per mujoco substep -- 500 Hz at
    macros.SIMULATION_TIMESTEP = 2 ms -- while set_goal fires at the 20 Hz
    policy rate. Our RT loop ticks at 1 kHz, so it must recompute every 2nd
    tick to land on the same 500 Hz. Running it every tick is both less
    faithful and ~150 us/tick we do not have.
    """
    assert srv._CONTROL_DECIMATION == 2
    assert 1000.0 / srv._CONTROL_DECIMATION == 1.0 / 0.002


def test_impedance_mode_is_variable_not_fixed():
    """Gains must come from the action every step.

    Under osc.py's "fixed" mode the gain channels are ignored, so the two modes
    are distinguishable by whether changing action kp changes the torque. The
    sysid sim reference was generated under "fixed" -- identical at action 0,
    but a gain sweep against it compares a varying real arm to a constant sim.
    """
    from lerobot_robot_bimanual_franka.osc_torque_controller import IMPEDANCE_MODE
    assert IMPEDANCE_MODE == "variable"

    rng = np.random.default_rng(71)
    case = make_case(rng)
    lo = our_torque(make_robot(case), make_session(case),
                    ee_delta_action([0.5, 0, 0], [0, 0, 0], a_kp=-0.5), case)
    hi = our_torque(make_robot(case), make_session(case),
                    ee_delta_action([0.5, 0, 0], [0, 0, 0], a_kp=+0.5), case)
    assert not np.allclose(lo, hi), "action kp had no effect -- this is fixed-mode behaviour"

    # And the ratio is the gain ratio: kp scales the position-error term.
    kp_lo, _ = resolve_gains(-0.5, 0.0)
    kp_hi, _ = resolve_gains(+0.5, 0.0)
    assert np.isclose(kp_hi[0] / kp_lo[0], 10.0), "exponential remap is not 10**a"


def test_every_hardware_knob_is_pinned():
    """Every config field is classified, and the pinned ones actually land.

    Without this, adding a tuning knob quietly redefines parity as "the rig
    agrees with the rig": the harness inherits the rig's value, feeds it to both
    sides, and the comparison passes while the arm and the sim disagree.
    """
    import dataclasses
    fields = {f.name for f in dataclasses.fields(SingleArmFrankaConfig)}
    unclassified = fields - set(_SIM_PARITY_KNOBS) - _SESSION_KNOBS - _INERT_FIELDS
    assert not unclassified, (
        f"unclassified config fields: {sorted(unclassified)} -- add each to "
        "_SIM_PARITY_KNOBS (pinned at its sim value), _SESSION_KNOBS or _INERT_FIELDS")

    # And the pinning reaches the state send_action reads, not just the config.
    robot = make_robot(make_case(np.random.default_rng(0)))
    assert robot._trans_fudge == 1.0 and robot._rot_fudge == 1.0
    assert np.allclose(robot._kp_ori_scale, 1.0) and np.allclose(robot._kp_pos_scale, 1.0)
    assert robot._noise.pos_scale == robot._noise.rot_scale == robot._noise.joint_scale == 0.0


def test_ee_delta_goal_survives_a_round_trip_through_an_ee_pos_action():
    """An EE_DELTA goal, written as an EE_POS action, must command that same goal.

    This is what rollouts/replay_dataset.py --mode ee_pose relies on to relabel a
    delta dataset without changing what reaches the NUC. Two links have to hold:
    the EE_POS path must pass an absolute pose through untouched (it normalises
    the quaternion and adds a zero residual, both no-ops), and the FK the relabel
    uses to recover the anchor from recorded joint angles must be the same FK the
    control loop anchors on -- the repo carries two implementations.
    """
    from lerobot_robot_bimanual_franka.ee_goals import OSCGoalBuilder, delta_rotvec
    from lerobot_robot_bimanual_franka.franka_fk import franka_fk

    rng = np.random.default_rng(4)
    worst_fk_p = worst_fk_o = 0.0
    for _ in range(200):
        q = rng.uniform(-2.5, 2.5, 7)
        p_fk, quat_fk = franka_fk(q)
        T = fk_chain(q)[7]
        worst_fk_p = max(worst_fk_p, float(np.max(np.abs(p_fk - T[:3, 3]))))
        worst_fk_o = max(worst_fk_o, 1.0 - abs(float(np.dot(
            quat_fk, Rotation.from_matrix(T[:3, :3]).as_quat()))))
    assert worst_fk_p < 1e-12 and worst_fk_o < 1e-12, (
        f"franka_fk and fk_chain disagree ({worst_fk_p:.1e} m, {worst_fk_o:.1e}); the "
        "relabel would anchor on a different pose than the control loop")

    builder = OSCGoalBuilder(1.0, 1.0)
    worst = 0.0
    for step in range(300):
        q = rng.uniform(-2.0, 2.0, 7)
        ee_pos, ee_quat = franka_fk(q)
        if step == 0:
            builder.reset("r", ee_quat)
        dpos = rng.uniform(-DELTA_POS_MAX, DELTA_POS_MAX, 3)
        drot = rng.uniform(-DELTA_ROT_MAX, DELTA_ROT_MAX, 3)
        if step % 4 == 0:
            drot = np.zeros(3)          # exercise the latched-orientation branch too
        dquat = Rotation.from_rotvec(drot).as_quat()
        gp, gq = builder.from_delta("r", dpos, delta_rotvec(dquat), ee_pos, ee_quat)

        # The EE_POS path, as _osc_goal runs it with no cache_delta residual.
        rp, rq = OSCGoalBuilder.absolute(gp, gq)
        rp, rq = OSCGoalBuilder.offset((rp, rq), np.zeros(3), np.zeros(3))
        worst = max(worst, float(np.max(np.abs(rp - gp))), 1.0 - abs(float(np.dot(rq, gq))))
    assert worst < 1e-12, f"round trip lost {worst:.2e}"
    return f"FK {worst_fk_p:.1e} m, round trip {worst:.1e} over 300 steps"


def test_defaults_are_exact_parity():
    """Pin the deliberate deviations from osc.py.

    friction_kc cancels a plant term the sim lacks; the gain scales retune a
    block without leaving osc.py's own action space. Those are the only two
    deviations left -- everything else is bit-exact robosuite.
    """
    cfg = SingleArmFrankaConfig(r_server_ip="x", r_robot_ip="y", r_gripper_ip="y", r_port=1,
                                control_mode=ControlMode.EE_DELTA, cameras={}, depth=False,
                                depth_cam={})
    assert cfg.ee_translation_fudge == 1.0 and cfg.ee_rotation_fudge == 1.0, (
        f"delta fudge deviates from sim: translation={cfg.ee_translation_fudge} "
        f"rotation={cfg.ee_rotation_fudge}. The policy's own delta is being "
        "rescaled before it reaches the OSC goal, so the arm tracks a different "
        "command than the sim it was trained in.")
    # Above 1.0 the assist injects more than the friction it cancels, so the net
    # plant friction goes negative, and the band's incremental gain (1 + kc/0.20)
    # multiplies the OSC law -- and the measured dq inside it -- by that much.
    assert 0.0 <= cfg.friction_kc <= 1.0, (
        f"friction_kc={cfg.friction_kc} over-compensates: assist saturates at "
        f"{cfg.friction_kc:.1f}x breakaway against ~0.7x kinetic while sliding, and the "
        f"assist's incremental gain is {1.0 + cfg.friction_kc / 0.20:.0f}x "
        f"(vs {1.0 + 1.0 / 0.20:.0f}x at 1.0, {1.0:.0f}x at exact osc.py)")
    # Tuning is allowed, but only inside osc.py's action space.
    kp_tuned, kd_tuned = resolve_gains(0.0, 0.0, cfg.kp_ori_scale, cfg.kd_ori_scale,
                                       kp_pos_scale=cfg.kp_pos_scale,
                                       kd_pos_scale=cfg.kd_pos_scale)
    assert np.all(kp_tuned <= KP_LIMITS[1] + 1e-9)
    # The invariant that keeps a STIFFNESS tune from becoming a speed tune: the
    # kp scales must leave kp/kd alone, and the kd scales must move it by exactly
    # their own factor and nothing more.
    kp_sim, kd_sim = resolve_gains(0.0, 0.0)
    kd_scale6 = np.concatenate([np.broadcast_to(cfg.kd_pos_scale, 3),
                                np.broadcast_to(cfg.kd_ori_scale, 3)])
    assert np.allclose((kp_tuned / kd_tuned) * kd_scale6, kp_sim / kd_sim), (
        "a gain scale changed the slew rate by something other than kd_*_scale")
    kp, kd = resolve_gains(0.0, 0.0)
    assert np.allclose(kp, DEFAULT_KP) and np.allclose(kd, 2 * np.sqrt(DEFAULT_KP))


def test_hardware_knobs_only_perturb_when_enabled():
    """kp_ori_scale / friction leave translation untouched and are bounded."""
    rng = np.random.default_rng(7)
    case = make_case(rng)
    case["dq"] = np.zeros(7)   # with motion, kd_ori legitimately changes tau
    base = our_torque(make_robot(case), make_session(case),
                      ee_delta_action([0.5, 0, 0], [0, 0, 0]), case)
    scaled = our_torque(make_robot(case, kp_ori_scale=(1.0, 1.0, 10.0)), make_session(case),
                        ee_delta_action([0.5, 0, 0], [0, 0, 0]), case)
    # Pure translation with a held (zero-error) orientation: ori gains cannot matter.
    assert _rel(scaled, base) < 1e-9, "kp_ori_scale changed a pure-translation torque"

    fr = our_torque(make_robot(case), make_session(case, friction_kc=0.6),
                    ee_delta_action([0.5, 0, 0], [0, 0, 0]), case)
    bound = 0.6 * srv._FRICTION_COULOMB
    assert np.all(np.abs(fr - base) <= bound + 1e-9), "friction exceeded its saturation bound"


def test_torque_limits_are_the_only_thing_that_rescales_tau():
    """One layer, and it is _enforce_limits. Anything else that scales tau on its
    way to the joints is a second envelope the tuner cannot see: it makes a gain
    change stop mattering somewhere, with nothing in the log to say where.

    Asserted structurally, because a reintroduced guard would pass every
    numerical test in this file -- it only fires outside their range.
    """
    import inspect
    body = inspect.getsource(srv.ControlLoop.run)
    sends = [ln.strip() for ln in body.splitlines() if "writeOnce" in ln]
    assert len(sends) == 1, f"expected one write path, found {len(sends)}"
    # The tau that is written must come straight out of the limiter.
    assert "tau = self._enforce_limits(" in body
    assert "writeOnce(pylibfranka.Torques(tau.tolist()))" in sends[0]

    for name in dir(srv.ControlLoop):
        assert "guard" not in name and "brake" not in name, (
            f"ControlLoop.{name} looks like a second limit layer")
    for name in dir(srv):
        assert "VELOCITY" not in name and "BRAKE" not in name, (
            f"pylibfranka_control.{name} looks like a velocity envelope")

    # And the client cannot install one.
    from lerobot_robot_bimanual_franka import pylibfranka_server as _srv
    assert set(inspect.signature(_srv._ArmSession.set_tuning).parameters) == {
        "self", "friction_kc"}

    # Inside the law, the wrench cap is the one rescale, and it must be counted.
    law = inspect.getsource(_osc_ctrl_mod.OSCTorqueController.run_controller)
    clips = [ln.strip() for ln in law.splitlines() if "np.clip" in ln]
    assert clips == [], f"unexpected torque rescale inside the law: {clips}"
    caps = [ln.strip() for ln in law.splitlines() if "_cap_norm(" in ln]
    assert len(caps) == 2 and all("decoupled_wrench" in c for c in caps), caps
    assert "self.wrench_cap_ticks += 1" in law, "the wrench cap must be counted"


def test_wrench_cap_keeps_direction_and_is_counted():
    rng = np.random.default_rng(12)
    case = make_case(rng)
    J, M = case["J"], case["M"]
    T = fk_chain(case["q"])[7]

    def wrench(f_max, m_max, goal_dp, goal_dr):
        osc = OSCTorqueController(num_joints=7, lambda_rcond=0.0,
                                  ee_force_max=f_max, ee_moment_max=m_max)
        osc.set_goal(T[:3, 3] + goal_dp, Rotation.from_rotvec(goal_dr).as_matrix() @ T[:3, :3],
                     np.full(6, 1500.0), np.full(6, 2 * np.sqrt(1500.0)))
        tau = osc.run_controller(
            ee_pos=T[:3, 3], ee_ori_mat=T[:3, :3], ee_pos_vel=np.zeros(3),
            ee_ori_vel=np.zeros(3), J_full=J, q=case["q"], dq=np.zeros(7), mass_matrix=M,
            coriolis=np.zeros(7), use_nullspace=False)
        return np.linalg.lstsq(J.T, tau, rcond=None)[0], osc.wrench_cap_ticks

    big_p, big_r = np.array([0.05, -0.03, 0.04]), np.array([0.3, 0.2, -0.4])
    free, n_free = wrench(np.inf, np.inf, big_p, big_r)
    capped, n_cap = wrench(150.0, 15.0, big_p, big_r)
    assert np.linalg.norm(free[:3]) > 150.0 and np.linalg.norm(free[3:]) > 15.0, "case too small"
    assert np.isclose(np.linalg.norm(capped[:3]), 150.0) and np.isclose(np.linalg.norm(capped[3:]), 15.0)
    for a, b in ((capped[:3], free[:3]), (capped[3:], free[3:])):
        assert np.isclose(a @ b, np.linalg.norm(a) * np.linalg.norm(b)), "cap changed the direction"
    assert (n_free, n_cap) == (0, 1)

    small_p, small_r = np.array([0.002, 0.0, 0.0]), np.zeros(3)
    a, n_a = wrench(150.0, 15.0, small_p, small_r)
    b, _ = wrench(np.inf, np.inf, small_p, small_r)
    assert np.allclose(a, b) and n_a == 0, "a wrench under the cap was changed"
    return (f"|F| {np.linalg.norm(free[:3]):.0f} -> 150 N, "
            f"|T| {np.linalg.norm(free[3:]):.1f} -> 15 Nm, direction kept")


def test_bias_feedforward_is_a_plant_correction_not_a_command():
    """torque.bias.joint_nm must add to tau without the assist treating it as command.

    The bias replaces what franky's firmware velocity servo used to absorb. It is a
    constant, so if the friction assist saw it as commanded torque the tanh would
    saturate on it and summon a full Coulomb assist at zero command -- the exact
    walking failure the nullspace subtraction already had to fix once.
    """
    rng = np.random.default_rng(11)
    case = make_case(rng)
    case["dq"] = np.zeros(7)
    bias = np.array([0.3, 0.6, 0.4, -1.0, 0.05, -0.2, 0.2])
    action = ee_delta_action([0, 0, 0], [0, 0, 0])

    base = our_torque(make_robot(case), make_session(case, friction_kc=0.0), action, case)
    old = srv._BIAS_NM
    try:
        srv._BIAS_NM = bias
        off = our_torque(make_robot(case), make_session(case, friction_kc=0.0), action, case)
        on = our_torque(make_robot(case), make_session(case, friction_kc=0.9), action, case)
    finally:
        srv._BIAS_NM = old

    assert np.allclose(off - base, bias), (
        "bias did not reach tau, or did not arrive as a plain addition")
    # With kc on, the ONLY extra term may be the assist keyed off the task command --
    # which is zero here. So the bias must not have changed what the assist does.
    assert np.allclose(on, off), (
        f"the friction assist reacted to the bias (delta {np.max(np.abs(on - off)):.3f} "
        "Nm at zero command); it is being read as commanded torque")

    # And it is OSC-only: joint impedance has a restoring force and no sim counterpart.
    session = make_session(case, friction_kc=0.0)
    g = _goal_block(session, np.zeros(3), np.array([0.0, 0, 0, 1]), np.zeros(6),
                    np.zeros(6), case["q"])
    g[_shm.G_MODE] = _shm.MODE_JOINT
    g[_shm.G_JOINT_Q] = case["q"]
    g[_shm.G_JOINT_KP] = 1.0
    g[_shm.G_JOINT_RATIO] = 1.0
    state = FakeState(case["q"], case["dq"], case["ee_pos"], case["R"])
    plain = session._compute_tau(state, g.copy())[0]
    try:
        srv._BIAS_NM = bias
        session._last_cmd_seq = -1.0
        g[_shm.G_CMD_SEQ] += 1
        withbias = session._compute_tau(state, g.copy())[0]
    finally:
        srv._BIAS_NM = old
    assert np.allclose(plain, withbias), "bias leaked into a joint-impedance mode"


def test_uncoupling_is_plumbed_to_the_control_loop():
    """config's uncouple_pos_ori must REACH the loop, not sit next to it.

    Structural, because the failure is invisible numerically: ControlLoop built its
    OSC as `OSCTorqueController(num_joints=NUM_JOINTS)` while the constructor
    defaulted to True, so the yaml could say false and the arm still ran uncoupled --
    on both sides of a deploy, with the config dump printing the value that was being
    ignored. Every test in this file passed throughout, because they construct the
    controller directly and never exercise the loop's own wiring.
    """
    import inspect
    src = inspect.getsource(srv.ControlLoop.__init__)
    assert "uncouple_pos_ori=" in src, (
        "ControlLoop.__init__ does not pass uncouple_pos_ori; it is inheriting the "
        "constructor default and config/control.yaml cannot reach the control law")
    import franka_config as fc_
    from lerobot_robot_bimanual_franka.osc_torque_controller import (
        DEFAULT_UNCOUPLE_POS_ORI)
    assert DEFAULT_UNCOUPLE_POS_ORI == bool(fc_.control("torque.osc.uncouple_pos_ori"))


def test_every_exposed_rpc_has_a_plain_name_alias():
    """Structural, like the tau test: an exposed_ method without its alias is invisible.

    FrankaTorqueService keeps its SlaveService base so FrankaGripper's
    rpyc.classic.connect works, and SlaveService's allow_all_attrs _rpyc_getattr
    looks a name up DIRECTLY -- it never strips rpyc's exposed_ prefix. So an RPC
    added as exposed_foo alone resolves for nobody: the client asks for `foo`, the
    server has only `exposed_foo`, and the AttributeError names the method the caller
    asked for, which reads like a stale deploy rather than a missing alias. That cost
    a NUC redeploy to diagnose. The alias block right below the methods is the fix,
    and this is what stops the next one being forgotten.
    """
    import inspect

    from lerobot_robot_bimanual_franka import pylibfranka_server as _srv

    svc = _srv.FrankaTorqueService
    missing = []
    for name, _ in inspect.getmembers(svc, callable):
        if not name.startswith("exposed_"):
            continue
        plain = name[len("exposed_"):]
        if getattr(svc, plain, None) is not getattr(svc, name):
            missing.append(plain)
    # rpyc's own exposed_* helpers live on the base class and need no alias.
    missing = [m for m in missing if not hasattr(_srv.SlaveService, "exposed_" + m)]
    assert not missing, (
        f"exposed RPCs with no plain-name alias: {missing}. Add `{missing[0]} = "
        f"exposed_{missing[0]}` to FrankaTorqueService's alias block, or no client "
        f"can call it.")


def test_friction_feedforward_cannot_drive_an_idle_arm():
    """Zero commanded torque must mean zero assist -- the anti-walking invariant.

    EE_DELTA re-anchors goal_pos on the measured pose, so residual friction is
    the only thing holding the arm at zero command; a dq-signed assist cancels it
    and the arm walks.
    """
    kc = 0.9
    coriolis = np.full(7, 0.4)
    assert np.allclose(srv._friction_feedforward(kc, kc, coriolis.copy(), coriolis), 0.0), (
        "assist is nonzero with no control torque -- the arm can drive itself")

    # Direction follows the command, and it saturates so it can only ever assist.
    for sign in (+1.0, -1.0):
        ff = srv._friction_feedforward(kc, kc, coriolis + sign * 3.0, coriolis)
        assert np.all(sign * ff > 0.0), "assist did not follow the commanded torque"
        assert np.all(np.abs(ff) <= kc * srv._FRICTION_ASSIST_NM + 1e-12)

    # The target is the measured breakaway itself: at full assist the residual
    # friction is zero. friction_kc is the ceiling that keeps it below that.
    deep = srv._friction_feedforward(1.0, 1.0, coriolis + 50.0, coriolis)
    assert np.allclose(deep, srv._FRICTION_COULOMB, atol=1e-3), (
        "full assist does not cancel the measured breakaway")

    # Enough authority to matter: a command at the friction floor must clear what
    # is left of breakaway once the assist has done its part.
    cmd = 0.3 * srv._FRICTION_COULOMB
    total = cmd + srv._friction_feedforward(kc, kc, coriolis + cmd, coriolis)
    assert np.all(total > srv._FRICTION_COULOMB - kc * srv._FRICTION_ASSIST_NM), (
        "assist too weak to break away")

    assert np.allclose(srv._friction_feedforward(0.0, 0.0, coriolis + 3.0, coriolis), 0.0)


def test_no_op_action_puts_no_force_on_the_ee_away_from_home():
    """The same invariant, through the real path and away from the nullspace reference.

    The test above passes tau == the bias exactly, which is only true while the arm
    sits at its nullspace reference. Off it, the regulator contributes a standing
    joint torque; it is EE-invariant, but the assist saturates at 5% of breakaway,
    so an assist keyed off it is a near-full Coulomb vector that is NOT. That is
    live EE force under a strictly zero delta, and because EE_DELTA re-anchors
    goal_pos on the measured pose every step it integrates into drift instead of
    settling to an offset -- the no-op drift after a teleop move.
    """
    rng = np.random.default_rng(3)
    worst, exercised = 0.0, 0.0
    for _ in range(6):
        case = make_case(rng)
        case["dq"] = np.zeros(7)                       # genuinely idle
        for dev in (0.1, 0.25):
            ref = case["q"] + dev * rng.normal(size=7) / np.sqrt(7)
            taus = []
            for kc in (0.0, 0.7):
                robot = make_robot(case)
                robot._home_q["r"] = ref
                session = make_session(case, uncouple=False, friction_kc=kc)
                taus.append(our_torque(robot, session, ee_delta_action([0, 0, 0], [0, 0, 0]), case))
                exercised = max(exercised, np.linalg.norm(session.osc.nullspace_torque))

            # EE wrench the two torques produce: F = Lambda J M^-1 (tau - coriolis).
            J = srv.zero_jacobian(case["q"], ee_pos_base=case["ee_pos"])
            Mi = np.linalg.inv(case["M"])
            drive = np.linalg.inv(J @ Mi @ J.T) @ J @ Mi @ (taus[1] - taus[0])
            worst = max(worst, float(np.linalg.norm(drive[:3])))

    assert exercised > 0.5, (
        f"nullspace torque only reached {exercised:.2f} Nm -- the case never left the "
        "reference, so this asserts nothing")
    assert worst < 1e-9, (
        f"a zero delta drives the EE with {worst:.3f} N once the arm is off its "
        "nullspace reference: the friction assist is riding the nullspace regulator. "
        "Subtract it in _compute_tau before keying the assist off tau.")


def test_joint_damping_pole_is_inside_the_law_rate():
    """JOINT_POS / home() / hold damping must stay representable at 500 Hz.

    kp is deliberately not weighted by M (the wrist could not break away
    otherwise), but kd inherited that: at M_jj ~ 0.01-0.05 the raw kd puts the
    velocity pole at 600-1500 rad/s, so -kd*dq alternates sign tick to tick and
    the wrist bang-bangs its torque clamp. That is the homing vibration.
    """
    from lerobot_robot_bimanual_franka.osc_torque_controller import (
        DEFAULT_JOINT_KD, DEFAULT_JOINT_KP, JOINT_KD_POLE_MAX, JointImpedanceController,
    )
    # Representative FR3 inertia diagonal: heavy proximal joints, light wrist.
    M = np.diag([2.0, 2.0, 0.8, 0.6, 0.05, 0.02, 0.01])
    t_eff = srv._CONTROL_DECIMATION * 1e-3 + 1.5e-3     # law period + write-first delay

    ctrl = JointImpedanceController(num_joints=7)
    ctrl.set_goal(goal_q=np.zeros(7), kp=1.0, damping_ratio=1.0)
    dq = np.ones(7)
    tau = ctrl.run_controller(np.zeros(7), dq, M, np.zeros(7), position_hold=True)
    kd_eff = -tau                                        # zero error, zero coriolis

    crit = kd_eff * t_eff / np.diag(M)
    assert np.all(crit < 1.0), f"velocity loop not stable at 500 Hz: kd*T/M = {crit}"

    # Damping only. The stiffness must stay un-weighted or the wrist stalls.
    tau_e = ctrl.run_controller(np.full(7, 0.1), np.zeros(7), M, np.zeros(7),
                                position_hold=True)
    assert np.allclose(tau_e, DEFAULT_JOINT_KP * -0.1), "the cap touched the stiffness"

    # A cap, never a boost, and the heavy joints keep their tuned damping.
    assert np.all(kd_eff <= DEFAULT_JOINT_KD + 1e-9), "the cap raised a joint's damping"
    assert np.allclose(kd_eff[:4], DEFAULT_JOINT_KD[:4]), (
        f"cap bit a joint it should not have: {kd_eff[:4]}")

    zeta = kd_eff / (2.0 * np.sqrt(DEFAULT_JOINT_KP * np.diag(M)))
    assert np.all(zeta > 0.4), f"capped damping left a joint underdamped: {zeta}"

    # DEFAULT_JOINT_KD is now sized to sit just inside the cap at nominal
    # inertia, so the cap is a pose-varying safety net rather than the mechanism.
    # Keep it under test by handing it an inertia well below nominal.
    light = np.diag([2.0, 2.0, 0.8, 0.6, 0.005, 0.002, 0.001])
    tau_l = ctrl.run_controller(np.zeros(7), dq, light, np.zeros(7), position_hold=True)
    assert np.all(-tau_l[4:] < DEFAULT_JOINT_KD[4:]), "the cap did not bite on a light wrist"
    assert np.all(-tau_l * t_eff / np.diag(light) < 1.0), "still unstable at low inertia"
    return (f"kd {np.round(kd_eff, 2)}, zeta {np.round(zeta, 2)}, "
            f"worst kd*T/M {crit.max():.2f} (cap {JOINT_KD_POLE_MAX:.0f} rad/s)")


def test_homing_speed_budget_reaches_every_joint():
    """home()'s ramp must be able to drive every joint at a usable speed.

    The budget is qdot_max = frac*tau_limit/(kd*(1+margin)) -- it falls out of
    kd, so a kd sized for the proximal joints throttles the wrist. At kd=25 that
    was 0.13 rad/s on joint 6, and a 1 rad wrist move could not finish inside the
    5 s default max_time_s: homing reported 'failed to converge' while looking
    converged, because it genuinely had not arrived.
    """
    from lerobot_robot_bimanual_franka import homing
    from lerobot_robot_bimanual_franka.osc_torque_controller import (
        DEFAULT_JOINT_KP, JOINT_TORQUE_LIMITS,
    )
    # Read the SHIPPED budget rather than re-deriving the formula: a second copy of
    # it here is what let the two drift while both looked right.
    qdot_max = homing.speed_budget()

    assert np.all(qdot_max >= 0.4 * homing.MAX_QDOT), (
        f"a joint is throttled to {np.round(qdot_max, 3)} rad/s; the wrist cannot home")

    # The ramp's lead has to clear breakaway friction, or the joint never starts.
    tau_at_lead = DEFAULT_JOINT_KP * homing.max_lead()
    assert np.all(tau_at_lead > srv._FRICTION_COULOMB), (
        f"stall lead is under breakaway: {np.round(tau_at_lead, 2)} Nm "
        f"vs {srv._FRICTION_COULOMB} Nm")
    # ...without asking for more torque than the joint has.
    assert np.all(tau_at_lead <= np.asarray(JOINT_TORQUE_LIMITS) * homing.TAU_FRACTION + 1e-9)

    # And a full-scale move fits inside the default timeout with margin. Joints 5-7
    # bind at 0.35 rad/s -- the 11 Nm clamp against kd 10 -- so 1 rad genuinely
    # needs 2.8 s and homing.max_time_s has to leave room for it.
    import franka_config as fc_

    max_time_s = fc_.control("homing.max_time_s")
    slowest = float(np.min(qdot_max))
    assert 1.0 / slowest < 0.6 * max_time_s, (
        f"a 1 rad move takes {1.0 / slowest:.1f}s against the "
        f"{max_time_s:g} s default max_time_s")
    return (f"qdot_max {np.round(qdot_max, 3)} rad/s, "
            f"1 rad worst case {1.0 / slowest:.1f}s of {max_time_s:g}s")


def test_friction_assist_is_memoryless():
    """The assist must stay a pure function of (kc, tau, coriolis).

    Its incremental gain is 1 + kc/band -- 6x at the defaults -- so it multiplies
    the whole OSC law near the Coriolis level, and tau carries the measured dq.
    That genuinely does amplify encoder noise. The fix is NOT to filter it: a
    first-order lag inside a gain-(1+g) path is a lag network, pole at wc and
    zero at wc(1+g), and a 25 Hz corner costs 39 deg of phase at 52 Hz. Deployed
    to hardware that made the shake worse, not better. Reduce the gain instead
    (_FRICTION_TAU_EPS), or kc, which set_tuning can sweep live.
    """
    kc, coriolis = 0.9, np.zeros(7)
    hi = 3.0 * srv._FRICTION_COULOMB
    lo = -3.0 * srv._FRICTION_COULOMB

    # Same input, same output, whatever came before it.
    first = srv._friction_feedforward(kc, kc, hi, coriolis)
    for _ in range(50):
        srv._friction_feedforward(kc, kc, lo, coriolis)
    assert np.allclose(srv._friction_feedforward(kc, kc, hi, coriolis), first), (
        "the assist carries state across calls -- it must add no phase")

    # A reversal completes in one call rather than being approached over several.
    assert np.allclose(srv._friction_feedforward(kc, kc, lo, coriolis), -first), (
        "reversal is not instantaneous")

    # And the loop holds no assist state of its own.
    assert not hasattr(srv.ControlLoop, "_assist"), (
        "ControlLoop regained assist state; see _friction_feedforward")

    band = srv._FRICTION_TAU_EPS[0] / srv._FRICTION_COULOMB[0]
    return f"pure map, band {band:.2f}*Fc -> {1.0 + kc / band:.1f}x incremental gain"


def test_friction_assist_is_osc_only():
    """Joint impedance relies on friction to stay quiet; assisting there buzzes."""
    case = make_case(np.random.default_rng(11))
    case["dq"] = np.zeros(7)
    session = make_session(case, friction_kc=0.9)
    state = FakeState(case["q"], case["dq"], case["ee_pos"], case["R"])

    g = np.zeros(_shm.GOAL_SIZE)
    g[_shm.G_CMD_SEQ] = 1.0
    g[_shm.G_FRICTION_KC_POS] = 0.9
    g[_shm.G_FRICTION_KC_NEG] = 0.9
    g[_shm.G_JOINT_Q] = case["q"] + 0.05      # a standing hold error
    g[_shm.G_JOINT_KP], g[_shm.G_JOINT_RATIO] = 1.0, 1.0
    for mode in (_shm.MODE_JOINT, _shm.MODE_HOLD):
        session._last_cmd_seq = -1.0
        session._last_mode = None
        g[_shm.G_MODE] = mode
        tau = session._compute_tau(state, g.copy())[0]
        session._last_cmd_seq = -1.0
        session._last_mode = None
        g[_shm.G_FRICTION_KC_POS] = 0.0
        g[_shm.G_FRICTION_KC_NEG] = 0.0
        plain = session._compute_tau(state, g.copy())[0]
        g[_shm.G_FRICTION_KC_POS] = 0.9
        g[_shm.G_FRICTION_KC_NEG] = 0.9
        assert np.allclose(tau, plain), f"friction assist leaked into mode {mode}"


def test_friction_assist_is_directional():
    """Each joint carries two gains, selected by the sign of the COMMANDED torque.

    The hypothesis this exists for: breakaway on this arm differs by which way a
    joint turns, so a single symmetric gain either under-assists the hard
    direction or over-assists the easy one. Over-assist is negative damping, so
    the two failures are not symmetric and one gain cannot avoid both.
    """
    coriolis = np.full(7, 0.4)
    kc_pos = np.array([2.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    kc_neg = np.array([0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    drive = 10.0 * srv._FRICTION_TAU_EPS          # well past the tanh band

    push = srv._friction_feedforward(kc_pos, kc_neg, coriolis + drive, coriolis)
    pull = srv._friction_feedforward(kc_pos, kc_neg, coriolis - drive, coriolis)

    # Joint 0: 2.0 pushing, 0.5 pulling -> a 4x asymmetry, correctly oriented.
    assert push[0] > 0 and pull[0] < 0, "assist must follow the commanded direction"
    assert np.isclose(abs(push[0]) / abs(pull[0]), 4.0, rtol=1e-6), (
        f"expected the 2.0/0.5 gain split, got {abs(push[0]) / abs(pull[0]):.3f}")
    # Joint 1: zero gain one way, full gain the other. A per-direction zero must
    # be reachable -- that is what "this direction needs no help" looks like.
    assert np.isclose(push[1], 0.0), "kc_pos=0 must give no assist in + direction"
    assert abs(pull[1]) > 0.5 * srv._FRICTION_COULOMB[1]
    # Joints 2-6 are symmetric here and must stay symmetric.
    assert np.allclose(push[2:], -pull[2:]), "symmetric joints became asymmetric"


def test_directional_assist_is_continuous_through_zero():
    """Switching gain on the torque sign must not put a step at zero command.

    The gain switches exactly where tanh() is zero, so the product is continuous
    even though the two sides have different slopes. Selecting on dq instead
    would switch where the assist is at full magnitude, which IS a step -- and
    would also cancel the friction holding a still arm.
    """
    coriolis = np.zeros(7)
    kc_pos, kc_neg = np.full(7, 3.0), np.full(7, 0.2)     # a 15x split
    eps = 1e-9
    lo = srv._friction_feedforward(kc_pos, kc_neg, np.full(7, -eps), coriolis)
    hi = srv._friction_feedforward(kc_pos, kc_neg, np.full(7, +eps), coriolis)
    assert np.max(np.abs(hi - lo)) < 1e-6, (
        f"assist jumps by {np.max(np.abs(hi - lo)):.2e} Nm across zero command")
    assert np.allclose(srv._friction_feedforward(kc_pos, kc_neg, coriolis, coriolis), 0.0), (
        "zero command must still mean zero assist -- the anti-walk invariant")


def test_symmetric_directional_gains_reproduce_the_scalar_assist():
    """Equal gains both ways == the old single-gain behaviour, exactly.

    This is what makes the 14 parameters a strict generalisation: the config
    ships both vectors equal, so nothing changes until someone splits them.
    """
    rng = np.random.default_rng(17)
    coriolis = rng.normal(0, 0.3, 7)
    for kc_val in (0.0, 0.5, 1.0, 2.5):
        kc = np.full(7, kc_val)
        for _ in range(5):
            tau = coriolis + rng.normal(0, 2.0, 7)
            got = srv._friction_feedforward(kc, kc, tau, coriolis)
            want = kc * srv._FRICTION_ASSIST_NM * np.tanh(
                (tau - coriolis) / srv._FRICTION_TAU_EPS)
            assert np.allclose(got, want), f"symmetric gains diverged at kc={kc_val}"

    # The config ships NO split -- both vectors are all ones. Every directional fit
    # tried so far encoded a pose-dependent BIAS as friction: joint 1's asymmetry
    # reverses sign across a q1 sweep, which gravity cannot do. Joints 1-6 must stay
    # symmetric; a split appearing there is a bug, not a measurement.
    import franka_config as fc_
    pos = np.asarray(fc_.control("tuning.friction_kc_joint_pos"), dtype=np.float64)
    neg = np.asarray(fc_.control("tuning.friction_kc_joint_neg"), dtype=np.float64)
    assert np.allclose(pos[:6], neg[:6]), (
        f"the shipped config splits a joint other than 7 (pos={pos}, neg={neg}); only "
        "joint 7's directional breakaway is measured well enough to license one")

    # The invariant control.yaml states but nothing enforced until now. Above 1.0 the
    # assist exceeds the breakaway it cancels, which is negative damping -- it has
    # faulted joint 7 before. Note this bounds the PRODUCT: raising friction_kc is what
    # silently pushed a per-joint gain over the line the last time this moved.
    kc = float(fc_.control("tuning.friction_kc"))
    worst = float(np.max(kc * np.maximum(pos, neg)))
    assert worst <= 1.0 + 1e-9, (
        f"friction_kc ({kc}) * kc_joint peaks at {worst:.2f} > 1.0: the assist drives "
        "the joint instead of freeing it. Put the hard direction in "
        "torque.friction.coulomb_nm and scale the easy one down instead.")


def test_directional_gains_reach_the_control_loop():
    """The (2, 7) block survives config -> robot -> goal block -> assist.

    A widened shm field is exactly the kind of change that silently half-lands:
    the writer fills 14 floats and the reader still slices 7.
    """
    assert _shm.G_FRICTION_KC_POS.stop == _shm.G_FRICTION_KC_NEG.start
    assert _shm.G_FRICTION_KC_NEG.stop <= _shm.G_RUNNING, "friction field overruns G_RUNNING"
    assert _shm.G_RUNNING < _shm.GOAL_SIZE

    case = make_case(np.random.default_rng(5))
    pos = (2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    neg = (0.25, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    robot = make_robot(case, friction_kc=1.0,
                       friction_kc_joint_pos=pos, friction_kc_joint_neg=neg)
    kc = robot.friction_kc
    assert kc.shape == (2, 7), f"friction_kc is {kc.shape}, expected (2, 7)"
    assert np.allclose(kc[0], pos) and np.allclose(kc[1], neg)

    # And it lands in the goal block the loop reads, both rows distinct.
    g = np.zeros(_shm.GOAL_SIZE)
    g[_shm.G_FRICTION_KC_POS] = kc[0]
    g[_shm.G_FRICTION_KC_NEG] = kc[1]
    assert not np.allclose(g[_shm.G_FRICTION_KC_POS], g[_shm.G_FRICTION_KC_NEG])
    return f"(2, 7) through config -> robot -> shm, pos[0]={kc[0][0]} neg[0]={kc[1][0]}"


def test_directional_friction_estimator_and_its_confound():
    """The measurement math behind `measure_joint_friction.py --directional`.

    Synthesises sweeps with a KNOWN asymmetry and a KNOWN model bias and checks
    the estimator recovers them -- including the negative result, which is the
    important half: from a single pose the two are perfectly confounded and no
    amount of averaging separates them. That is why the script needs
    --gravity-flip-joint, and why its plain output is an upper bound.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_mjf", str(_REPO / "operate" / "measure_joint_friction.py"))
    mjf = importlib.util.module_from_spec(spec)
    sys.modules["_mjf"] = mjf
    spec.loader.exec_module(mjf)

    F_pos, F_neg, bias = 1.30, 0.70, 0.25     # ground truth
    sym_true, asym_true = 0.5 * (F_pos + F_neg), 0.5 * (F_pos - F_neg)

    # One pose: tau_up = +F_pos + b, tau_dn = -F_neg + b
    sym, half_sum = mjf.split_direction(F_pos + bias, -F_neg + bias)
    assert np.isclose(sym, sym_true), "symmetric friction must be bias-free"
    assert np.isclose(half_sum, asym_true + bias), "half-sum should carry asym + bias"

    # Single pose -> not separable, and the estimate is asym+bias, an upper bound.
    one = mjf.asymmetry_from_poses([half_sum], [+1.0])
    assert one["separable"] is False
    assert np.isclose(one["asymmetry"], asym_true + bias)
    assert one["asymmetry"] > asym_true, "the confounded figure must overstate, not understate"

    # Two poses with opposite gravity sign -> b flips, A does not, so both fall out.
    s_flip = asym_true - bias
    two = mjf.asymmetry_from_poses([half_sum, s_flip], [+1.0, -1.0])
    assert two["separable"] is True
    assert np.isclose(two["asymmetry"], asym_true), (
        f"recovered asymmetry {two['asymmetry']:.4f}, expected {asym_true:.4f}")
    assert np.isclose(two["bias"], bias), (
        f"recovered bias {two['bias']:.4f}, expected {bias:.4f}")

    # A genuinely symmetric joint under a large bias must NOT read as directional.
    sym2, hs2 = mjf.split_direction(1.0 + 0.9, -1.0 + 0.9)
    clean = mjf.asymmetry_from_poses([hs2, 0.0 - 0.9], [+1.0, -1.0])
    assert np.isclose(clean["asymmetry"], 0.0, atol=1e-9), (
        "a symmetric joint read as directional -- the bias leaked into the estimate")
    return (f"recovered asym {two['asymmetry']:.2f}/bias {two['bias']:.2f} from two poses; "
            f"one pose overstates as {one['asymmetry']:.2f}")


def test_set_tuning_failure_is_fatal_not_a_warning():
    """A failed tuning push must stop the run, not log and continue.

    Server sessions are keyed by robot_ip and outlive their client, so a
    swallowed set_tuning leaves the arm on whatever assist an earlier script
    set. BimanualFranka.connect() pushes unconditionally precisely to stop that
    -- but set_tuning used to route through _push, which downgrades every
    exception to a warning, so the guard did nothing. A real sysid run then
    continued against a stale NUC and would have measured a controller nobody
    configured.

    Every OTHER call in RobotDriver is best-effort on purpose: goal pushes are
    per-tick and the next one corrects a dropped one. This one is not.
    """
    import inspect
    from lerobot_robot_bimanual_franka import franka_process as fp

    # The call, not the word: the docstring explains why _push is wrong here.
    src = inspect.getsource(fp.RobotDriver.set_tuning)
    assert "self._push(" not in src, (
        "set_tuning routes through _push again, which swallows failures into a "
        "warning and lets a run proceed against an unconfigured controller")

    class _AngryRoot:
        def set_tuning(self, *a):
            raise ValueError("operands could not be broadcast together ... (14,) and (7,)")

    d = object.__new__(fp.RobotDriver)
    d.robot_ip, d._root = "1.2.3.4", _AngryRoot()
    try:
        d.set_tuning(friction_kc=np.ones((2, 7)))
    except RuntimeError as e:
        msg = str(e)
    else:
        raise AssertionError("set_tuning swallowed a server-side failure")
    assert "1.2.3.4" in msg, "the error must name which arm failed"
    assert "deploy_nuc_server" in msg, (
        "a 14-element rejection means a stale NUC; the error should say so rather "
        f"than surfacing a raw numpy broadcast message. Got: {msg}")
    return "raises RuntimeError naming the arm and the redeploy"


def test_torque_limit_and_rate_limit():
    """_enforce_limits clamps per joint and respects libfranka's 1000 Nm/s.

    This is now the ONLY bound between the control law and the joints, so a
    regression here has nothing behind it.
    """
    class _Dur:
        def to_sec(self):
            return 1e-3

    huge = np.array([500.0, -500, 500, -500, 500, -500, 500])
    g0 = np.zeros(7)
    out = srv.ControlLoop._enforce_limits(huge, np.zeros(7), _Dur(), g0)
    assert np.all(np.abs(out) <= 1.0 + 1e-12), "rate limit not applied from tau_prev=0"
    out2 = srv.ControlLoop._enforce_limits(huge, huge, _Dur(), g0)
    assert np.all(np.abs(out2) <= srv._TAU_LIMIT + 1e-9), "per-joint clamp not applied"
    nan = srv.ControlLoop._enforce_limits(np.full(7, np.nan), np.zeros(7), _Dur(), g0)
    assert np.all(np.isfinite(nan)), "NaN torque not sanitised"
    # The robot adds gravity after the clamp, so the clamp must bound tau + g.
    g = np.array([0.0, -50.0, 1.0, 21.0, 0.8, 2.2, 0.0])
    out3 = srv.ControlLoop._enforce_limits(huge, huge, _Dur(), g)
    assert np.all(np.abs(out3 + g) <= srv._TAU_LIMIT + 1e-9), "clamp ignores gravity"
    assert np.allclose(np.abs(out3 + g), srv._TAU_LIMIT), "clamp narrower than the limit"
    from lerobot_robot_bimanual_franka.osc_torque_controller import JOINT_TORQUE_LIMITS
    assert np.allclose(srv._TAU_LIMIT, JOINT_TORQUE_LIMITS)
    # Measured tau_J overshoots what was sent, so the clamp must sit under the rating.
    assert np.all(srv._TAU_LIMIT < srv._TAU_RATING), "clamp has no margin under the FR3 rating"


def test_worktable_brake_never_commands_below_the_floor():
    rng = np.random.default_rng(8)
    case = make_case(rng, ee_z=0.12)
    robot = make_robot(case, safety=True)
    robot.send_action(ee_delta_action([0, 0, -1.0], [0, 0, 0]))
    goal_pos, goal_quat = robot.robot_manager.osc_goals[-1]["r"][:2]
    # The floor is a WORLD-frame plane under the EE collision sphere's bottom,
    # not a base-frame goal z: the goal's own orientation decides where the
    # sphere sits, and the arm's base pose lifts it into world.
    bottom = robot.safety.sphere_bottom_world_z("r", goal_pos, goal_quat)
    assert bottom >= robot.safety.goal_z_floor - 1e-12


def test_ee_pos_goal_stays_within_lead_of_the_arm():
    from lerobot_robot_bimanual_franka.safety import EE_POS_LEAD_MAX_M, EE_POS_LEAD_MAX_RAD
    case = make_case(np.random.default_rng(9), ee_z=0.6)
    r0 = Rotation.from_matrix(case["R"])

    def dispatched(offset, turn):
        p = case["ee_pos"] + np.asarray(offset)
        q = (Rotation.from_rotvec(turn) * r0).as_quat()
        robot = make_robot(case, mode=ControlMode.EE_POS, safety=True)
        robot.send_action({"r_x": p[0], "r_y": p[1], "r_z": p[2], "r_qx": q[0], "r_qy": q[1],
                           "r_qz": q[2], "r_qw": q[3], "r_gripper": 0.0, "kp": 0.0, "kd": 0.0})
        gp, gq = robot.robot_manager.osc_goals[-1]["r"][:2]
        return gp - case["ee_pos"], (Rotation.from_quat(gq) * r0.inv()).as_rotvec(), robot

    far_p, far_r = np.array([0.18, 0.0, 0.24]), np.array([0.6, 0.0, 1.9])
    dp, dr, robot = dispatched(far_p, far_r)
    assert np.allclose(dp, far_p * EE_POS_LEAD_MAX_M / np.linalg.norm(far_p)), dp
    assert np.allclose(dr, far_r * EE_POS_LEAD_MAX_RAD / np.linalg.norm(far_r)), dr
    clip_m, clip_rad = robot._last_lead_clip["r"]
    assert np.isclose(clip_m, np.linalg.norm(far_p) - EE_POS_LEAD_MAX_M)
    assert np.isclose(clip_rad, np.linalg.norm(far_r) - EE_POS_LEAD_MAX_RAD)

    unit = lambda v: np.asarray(v) / np.linalg.norm(v)  # noqa: E731
    near_p = 0.6 * EE_POS_LEAD_MAX_M * unit([0.05, -0.04, 0.05])
    near_r = 0.6 * EE_POS_LEAD_MAX_RAD * unit([0.3, -0.2, 0.4])
    dp, dr, robot = dispatched(near_p, near_r)
    assert np.allclose(dp, near_p) and np.allclose(dr, near_r), "a goal inside the lead was moved"
    assert np.allclose(robot._last_lead_clip["r"], 0.0, atol=1e-7)


# --------------------------------------------------------------------------
# Sim-plant emulation
#
# Everything above compares tau against robosuite fed the SAME mass matrix, which
# proves the law was ported correctly and proves nothing about whether running it
# on the FR3's inertia reproduces robosuite. It does not, and cannot: osc.py's
# uncouple_pos_ori discards the translation/rotation coupling block, and how much
# that discards is a function of M. These tests cover the emulation, where the
# quantity that must match is the joint ACCELERATION, not tau.
# --------------------------------------------------------------------------

class RefOSCSim(RefOSC):
    """robosuite's controller on sim's plant: sim's M, sim's qfrc_bias."""

    def __init__(self, case, M_sim, bias, **kw):
        self._M_sim, self._bias = M_sim, bias
        super().__init__(case, **kw)

    def update(self, force=False):
        super().update(force)
        self.mass_matrix = np.array(self._M_sim)

    @property
    def torque_compensation(self):
        # mujoco's qfrc_bias -- Coriolis AND gravity, unlike the hardware path.
        return np.array(self._bias)


# --------------------------------------------------------------------------
# Structural bugs in the goal path (plan item 3). Each of these was reachable
# on hardware and invisible to every test above.
# --------------------------------------------------------------------------

def test_torn_goal_read_holds_the_last_good_goal():
    """A torn read must not latch. Re-reading the block unlocked can pair a bumped
    G_CMD_SEQ with a stale G_POS, and _compute_tau latches on the sequence."""
    case = make_case(np.random.default_rng(11))
    session = make_session(case)

    class _TearingChannel:
        """read_goal fails after the first call; goal keeps being written."""
        def __init__(self, block):
            self.goal = block
            self.calls = 0

        def read_goal(self):
            self.calls += 1
            return self.goal.copy() if self.calls == 1 else None

    good = _goal_block(session, np.array([0.4, 0.0, 0.5]),
                       np.array([0.0, 0.0, 0.0, 1.0]), np.full(6, 150.0),
                       np.full(6, 24.5), case["q"])
    session.ch = _TearingChannel(good)
    first = session._goal()
    # Now corrupt the block the way a torn write would: new sequence, garbage pose.
    session.ch.goal[_shm.G_CMD_SEQ] += 1
    session.ch.goal[_shm.G_POS] = [99.0, 99.0, 99.0]
    held = session._goal()

    assert held[_shm.G_CMD_SEQ] == first[_shm.G_CMD_SEQ], (
        "torn read advanced the command sequence, so the loop will latch a "
        "half-written goal")
    assert np.allclose(held[_shm.G_POS], [0.4, 0.0, 0.5]), (
        f"torn read leaked the corrupt pose {held[_shm.G_POS]}")


def test_seqlock_survives_a_raising_writer():
    """No try/finally left the counter odd forever, so every later read returned
    None and the loop ran permanently on its torn-read fallback."""
    ch = object.__new__(_shm.ShmChannel)
    ch.goal = np.zeros(_shm.GOAL_SIZE)

    def _boom(_b):
        raise ValueError("write failed mid-update")

    try:
        _shm.ShmChannel._write(ch.goal, _shm.G_SEQ, _boom)
    except ValueError:
        pass
    assert ch.goal[_shm.G_SEQ] % 2 == 0, (
        "seqlock counter latched odd after a failed write; read_goal is now "
        "permanently None")
    assert _shm.ShmChannel._read(ch.goal, _shm.G_SEQ) is not None


def test_session_settings_do_not_relatch_the_goal():
    """set_mode / set_tuning carry no pose. Bumping G_CMD_SEQ re-latches the whole
    OSC goal from stale G_POS and re-arms the stale-goal watchdog."""
    ch = object.__new__(_shm.ShmChannel)
    ch.goal = np.zeros(_shm.GOAL_SIZE)

    ch.write_goal(G_MODE=_shm.MODE_OSC, G_POS=np.array([0.4, 0.0, 0.5]))
    after_goal = ch.goal[_shm.G_CMD_SEQ]
    assert after_goal > 0, "a real goal push must bump the command sequence"

    ch.write_goal(new_command=False, G_MODE=_shm.MODE_HOLD)
    ch.write_goal(new_command=False, G_FRICTION_KC_POS=np.ones(7),
                  G_FRICTION_KC_NEG=np.ones(7))
    assert ch.goal[_shm.G_CMD_SEQ] == after_goal, (
        "a session setting bumped the command sequence")
    # The mode itself still lands -- it is read every tick, not on the sequence.
    assert ch.goal[_shm.G_MODE] == _shm.MODE_HOLD
    assert np.allclose(ch.goal[_shm.G_FRICTION_KC_POS], 1.0)


def test_server_settings_are_not_new_commands():
    """Structural: the two settings RPCs must pass new_command=False. A numerical
    test cannot see this -- re-latching the same goal produces the same tau."""
    import inspect
    import lerobot_robot_bimanual_franka.pylibfranka_server as _srvmod
    for name in ("set_mode", "set_tuning"):
        src = inspect.getsource(getattr(_srvmod._ArmSession, name))
        assert "new_command=False" in src, (
            f"_ArmSession.{name} bumps G_CMD_SEQ; it carries no pose, so it will "
            "re-latch the OSC goal and re-arm the stale-goal watchdog")


def test_missing_nullspace_reference_disables_the_term():
    """zeros(7) is the block's "unset" encoding, not a posture. Treating it as one
    pulls every joint toward the arm-straight-up configuration."""
    case = make_case(np.random.default_rng(12))
    session = make_session(case)
    ctrl = session.osc
    assert ctrl.initial_joint is None, "a fresh controller must have no reference"

    state = FakeState(case["q"], case["dq"], case["ee_pos"], case["R"])
    goal_quat = Rotation.from_matrix(case["R"]).as_quat()
    g = _goal_block(session, case["ee_pos"] + np.array([0.02, 0.0, 0.0]),
                    goal_quat, np.full(6, 150.0), np.full(6, 24.5), None)
    session._compute_tau(state, g)
    assert ctrl.initial_joint is None, (
        "an all-zero G_NULLSPACE was adopted as a nullspace reference")
    assert np.allclose(ctrl.nullspace_torque, 0.0), (
        "nullspace torque is nonzero with no reference set")

    # A real reference still lands, and still produces a nullspace term.
    g2 = _goal_block(session, case["ee_pos"] + np.array([0.02, 0.0, 0.0]),
                     goal_quat, np.full(6, 150.0), np.full(6, 24.5), case["q"])
    session._compute_tau(state, g2)
    assert np.allclose(ctrl.initial_joint, case["q"])


def test_kp_clip_carries_kd_with_it():
    """osc.py derives kd from the CLIPPED kp. Clipping kp alone silently changes
    the damping ratio for any caller that is not resolve_gains."""
    ctrl = OSCTorqueController(num_joints=7)
    ratio = 1.7
    kp_raw = np.array([500.0, 500.0, 500.0, 5000.0, 5000.0, 5000.0])
    kd_raw = 2.0 * np.sqrt(kp_raw) * ratio            # consistent with the RAW kp
    ctrl.set_goal(np.zeros(3), np.eye(3), kp_raw, kd_raw)

    assert np.allclose(ctrl.kp, np.clip(kp_raw, *KP_LIMITS))
    got = ctrl.kd / (2.0 * np.sqrt(ctrl.kp))
    assert np.allclose(got, ratio), (
        f"damping ratio drifted to {np.round(got, 3)} where KP_LIMITS bit; "
        "kd must be re-derived from the clipped kp")
    # And it is exactly a no-op where the clip did not bite.
    inside = np.full(6, 150.0)
    ctrl.set_goal(np.zeros(3), np.eye(3), inside, 2.0 * np.sqrt(inside))
    assert np.allclose(ctrl.kd, 2.0 * np.sqrt(inside))


def test_action_noise_does_not_defeat_the_orientation_hold():
    """Noise lands on the dispatched goal, never on the latched goal_ori: the
    "was a rotation commanded" test is an exact compare against zero, so noise
    reaching it would re-anchor the hold every step and nothing would hold the
    EE's orientation while it translated."""
    case = make_case(np.random.default_rng(13))
    robot = make_robot(case, noise_pos_scale=1e-3, noise_rot_scale=1e-3)
    # Establish the held orientation, then translate only.
    robot.send_action(ee_delta_action([0.0, 0.0, 0.0], [0.0, 0.0, 0.3]))
    held = robot._osc_goal_ori["r"].as_quat()
    for _ in range(4):
        robot.send_action(ee_delta_action([0.4, 0.0, 0.0], [0.0, 0.0, 0.0]))
    err = robot._osc_goal_ori["r"] * Rotation.from_quat(held).inv()
    assert err.magnitude() < 1e-12, (
        f"latched goal_ori moved {err.magnitude():.3e} rad across pure-translation "
        "steps with noise on; the hold is being re-anchored every step")
    sent = Rotation.from_quat(robot.robot_manager.osc_goals[-1]["r"][1])
    assert 0.0 < (sent * Rotation.from_quat(held).inv()).magnitude() < 1e-2, (
        "dispatched orientation should be the held one plus one noise draw")


def _noise_stats(robot, action, measure, n=2000):
    """Send `action` n times; `measure(robot)` -> this step's deviation from the
    clean goal. Also checks send_action hands the action back unmodified, since
    that is what a recording stores."""
    np.random.seed(21)
    dev = []
    for _ in range(n):
        returned = robot.send_action(dict(action))
        assert all(returned[k] == action[k] for k in action), "send_action altered the action"
        dev.append(measure(robot))
    return np.asarray(dev)


def _assert_gaussian(dev, sigma):
    n = len(dev)
    assert np.allclose(dev.std(axis=0), sigma, rtol=0.1), dev.std(axis=0)
    assert np.abs(dev.mean(axis=0)).max() < 4 * sigma / np.sqrt(n)


def test_ee_pos_noise_jitters_the_goal_at_the_configured_scales():
    """EE_POS: the COMPOSED goal is perturbed at the configured scales while the
    action -- what a recording stores -- is left as the leader emitted it. Off,
    an absolute pose passes through exactly."""
    rng = np.random.default_rng(21)
    case = make_case(rng)
    target_p = case["ee_pos"] + rng.uniform(-0.05, 0.05, 3)
    target_r = Rotation.from_rotvec(rng.uniform(-0.3, 0.3, 3)) * Rotation.from_matrix(case["R"])
    tq = target_r.as_quat()
    action = {"r_x": target_p[0], "r_y": target_p[1], "r_z": target_p[2],
              "r_qx": tq[0], "r_qy": tq[1], "r_qz": tq[2], "r_qw": tq[3],
              "r_gripper": 0.0, "kp": 0.0, "kd": 0.0}

    clean = make_robot(case, mode=ControlMode.EE_POS)
    clean.send_action(dict(action))
    gp, gq = clean.robot_manager.osc_goals[-1]["r"][:2]
    assert np.allclose(gp, target_p) and 1.0 - abs(float(gq @ tq)) < 1e-12

    pos_sigma, rot_sigma = 2e-3, 5e-3
    noisy = make_robot(case, mode=ControlMode.EE_POS,
                       noise_pos_scale=pos_sigma, noise_rot_scale=rot_sigma)
    dpos = _noise_stats(noisy, action, lambda r: r.robot_manager.osc_goals[-1]["r"][0] - target_p)
    drot = _noise_stats(noisy, action, lambda r: (
        Rotation.from_quat(r.robot_manager.osc_goals[-1]["r"][1]) * target_r.inv()).as_rotvec())
    _assert_gaussian(dpos, pos_sigma)
    _assert_gaussian(drot, rot_sigma)
    return (f"pos std {dpos.std(axis=0).mean():.2e} (set {pos_sigma:.0e}), "
            f"rot std {drot.std(axis=0).mean():.2e} (set {rot_sigma:.0e})")


def test_ee_delta_noise_lands_after_the_envelope():
    """EE_DELTA: noise is added to the composed goal, after clip_delta and the
    fudges, so a delta at the envelope bound still carries the full draw."""
    case = make_case(np.random.default_rng(22))
    action = ee_delta_action([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    clean = make_robot(case)
    clean.send_action(dict(action))
    goal_p = clean.robot_manager.osc_goals[-1]["r"][0].copy()

    sigma = 2e-3
    noisy = make_robot(case, noise_pos_scale=sigma)
    dpos = _noise_stats(noisy, action, lambda r: r.robot_manager.osc_goals[-1]["r"][0] - goal_p)
    _assert_gaussian(dpos, sigma)
    return f"pos std {dpos.std(axis=0).mean():.2e} (set {sigma:.0e})"


def test_joint_pos_noise_jitters_the_joint_goal():
    """JOINT_POS: each joint of the dispatched goal is perturbed, the action is
    not, and the gripper target is never noised."""
    case = make_case(np.random.default_rng(23))
    q = case["q"]
    action = {**{f"r_joint_{i + 1}": float(q[i]) for i in range(7)},
              "r_gripper": 0.5, "kp": 0.0, "kd": 0.0}
    clean = make_robot(case, mode=ControlMode.JOINT_POS)
    clean.send_action(dict(action))
    assert np.array_equal(clean.robot_manager.joint_goals[-1]["r"][0], q)

    sigma = 1e-2
    noisy = make_robot(case, mode=ControlMode.JOINT_POS, noise_joint_scale=sigma)
    dq = _noise_stats(noisy, action, lambda r: r.robot_manager.joint_goals[-1]["r"][0] - q)
    _assert_gaussian(dq, sigma)
    return f"joint std {dq.std(axis=0).mean():.2e} (set {sigma:.0e})"


def test_publish_rate_bounds_the_ee_delta_anchor():
    """EE_DELTA rebuilds goal = ee_pos + delta from the last PUBLISHED state, so
    the publish period is the floor on anchor staleness -- no re-read can beat it.
    It must also stay aligned to the law tick, or _publish misses its Jacobian
    cache on every call."""
    import franka_config as fc
    pub = int(fc.control("torque.loop.publish_decimation"))
    ctrl = int(fc.control("torque.loop.control_decimation"))
    assert pub % ctrl == 0, (
        f"publish_decimation {pub} is not a multiple of control_decimation {ctrl}; "
        "publish no longer lands on a law tick")
    # The anchor cost is REPORTED, not bounded. Lowering it means publishing faster,
    # and the 1 kHz loop cannot currently afford that -- 2 was tried and reverted
    # (see the note in control.yaml). Asserting a tight bound here would just make
    # this test fail for the RT loop's reasons, which is not what it is watching.
    eaten = 0.15 * (pub / 1000.0) / DELTA_POS_MAX
    assert eaten < 0.10, (
        f"publish_decimation {pub} lets the EE_DELTA anchor eat {eaten:.1%} of a "
        "full-scale delta before the goal is composed; past ~10% the anchor is a "
        "bigger error than anything the gain sweep is chasing")
    return f"publish {1000 / pub:.0f} Hz, anchor eats {eaten:.1%} of a full delta"


# --------------------------------------------------------------------------
# lambda_full conditioning (torque.osc.lambda_rcond). Pinned at 0.0 everywhere
# above, so these are the only tests that exercise it. They use a PHYSICAL mass
# matrix throughout -- make_case's synthetic SPD matrix is far worse conditioned
# than a real arm's and would make any rcond look either free or ruinous.
# --------------------------------------------------------------------------

_HOME_Q = np.array([0.0, -0.161037389, 0.0, -2.44459747, 0.0, 2.22675220, 0.7853981634])
_RCOND = 0.005


def _wrench_at(q, drot, rcond, cross=False):
    """Joint torque the law asks for at q under a rotation delta, on sim's plant."""
    T = fk_chain(q)[7]
    J = zero_jacobian(q, ee_pos_base=T[:3, 3])
    M = sim_dynamics.mass_matrix(q)
    osc = OSCTorqueController(num_joints=7, uncouple_pos_ori=bool(cross),
                              lambda_rcond=rcond, cross_coupling_compensation=cross,
                              ee_force_max=np.inf, ee_moment_max=np.inf)
    osc.set_goal(T[:3, 3], Rotation.from_rotvec(drot).as_matrix() @ T[:3, :3],
                 np.full(6, 125.0), np.full(6, 2 * np.sqrt(125.0)))
    tau = osc.run_controller(
        ee_pos=T[:3, 3], ee_ori_mat=T[:3, :3], ee_pos_vel=np.zeros(3),
        ee_ori_vel=np.zeros(3), J_full=J, q=q, dq=np.zeros(7), mass_matrix=M,
        coriolis=np.zeros(7), use_nullspace=False)
    return tau, osc.lambda_trunc_ticks


def _worst_conditioned_pose():
    """The near-singular pose the conditioning exists for, found the same way the
    arm finds it -- by wandering the envelope, not by construction."""
    rng = np.random.default_rng(7)
    scale = np.concatenate([np.ones(3), np.full(3, 0.15)])
    best, best_q = np.inf, None
    for _ in range(400):
        q = _HOME_Q + rng.normal(0, 0.35, 7)
        J = zero_jacobian(q, ee_pos_base=fk_chain(q)[7][:3, 3])
        A = J @ np.linalg.inv(sim_dynamics.mass_matrix(q)) @ J.T
        sv = np.linalg.svd(scale[:, None] * A * scale[None, :], compute_uv=False)
        if sv[-1] / sv[0] < best:
            best, best_q = sv[-1] / sv[0], q
    return best_q, best


def test_lambda_conditioning_is_a_no_op_where_the_arm_is_well_conditioned():
    """The whole claim to not being a seventh envelope: it cannot move the tuning,
    the sim match or a gain sweep anywhere the arm actually works."""
    for drot in ([0.0, 0.0, DELTA_ROT_MAX], [DELTA_ROT_MAX, 0.0, 0.0],
                 [0.2, -0.4, 0.3], [0.0, 0.0, 0.0]):
        off, _ = _wrench_at(_HOME_Q, np.asarray(drot), 0.0)
        on, ticks = _wrench_at(_HOME_Q, np.asarray(drot), _RCOND)
        assert ticks == 0, f"conditioning engaged at home_pose on drot={drot}"
        assert np.allclose(off, on, rtol=0, atol=1e-12), (
            f"drot={drot}: conditioning changed tau at a healthy pose by "
            f"{np.max(np.abs(off - on)):.3e} Nm")
    also, _ = _wrench_at(REAL_Q, np.array([0.0, 0.0, DELTA_ROT_MAX]), _RCOND)
    base, _ = _wrench_at(REAL_Q, np.array([0.0, 0.0, DELTA_ROT_MAX]), 0.0)
    assert np.allclose(base, also, rtol=0, atol=1e-12), "sysid anchor is not a no-op"
    return f"bit-identical at home_pose and the sysid anchor, rcond {_RCOND}"


def test_lambda_conditioning_bounds_the_near_singular_torque():
    """uncouple_pos_ori=false inverts a 6x6 built from a 6x7 Jacobian -- ONE degree
    of redundancy -- where the uncoupled path inverts two 3x3s with four. Near a
    singularity that difference is the whole fault: the law asks for kilonewton-metres,
    the sim ctrlrange truncates it per joint so the acceleration no longer points
    where it was asked, and the unmodelled rotor torque J_rotor*qddot lands in
    libfranka's external-torque estimate and trips the joint reflex on every joint.
    """
    q, sv = _worst_conditioned_pose()
    drot = np.array([0.0, 0.0, DELTA_ROT_MAX])
    off, off_ticks = _wrench_at(q, drot, 0.0)
    on, on_ticks = _wrench_at(q, drot, _RCOND)
    assert off_ticks == 0 and on_ticks == 1, (off_ticks, on_ticks)
    assert np.abs(off).max() > 500.0, (
        f"the near-singular blow-up this guards is gone ({np.abs(off).max():.0f} Nm); "
        "if that is real, lambda_rcond is no longer buying anything")
    assert np.abs(on).max() < np.abs(off).max() / 5.0, (
        f"conditioning only cut {np.abs(off).max():.0f} -> {np.abs(on).max():.0f} Nm")

    # And it stays inside the ONE limit layer rather than leaning on it: the
    # conditioned demand must not need the clamp, which is what saturating on
    # several joints at once does to the torque direction.
    hw = np.asarray(_osc_ctrl_mod.JOINT_TORQUE_LIMITS, dtype=np.float64)
    assert np.sum(np.abs(off) > hw) >= 2, "unconditioned demand no longer saturates"
    return (f"sigma_min-scaled sv {sv:.5f}: peak demand {np.abs(off).max():.0f} -> "
            f"{np.abs(on).max():.0f} Nm, joints past the clamp "
            f"{np.sum(np.abs(off) > hw)} -> {np.sum(np.abs(on) > hw)}")


def test_lambda_conditioning_is_never_silent():
    """The objection that deleted the previous six envelopes was that a change
    stopped mattering somewhere with nothing in the log to say where. The count is
    the answer, so it has to reach the workstation."""
    q, _ = _worst_conditioned_pose()
    _, ticks = _wrench_at(q, np.array([0.0, 0.0, DELTA_ROT_MAX]), _RCOND)
    assert ticks == 1, ticks
    assert _shm.S_LAMBDA_TRUNC < _shm.STATE_SIZE, "counter does not fit the state block"
    assert _shm.S_LAMBDA_TRUNC not in {
        _shm.S_CLAMP_TRIPS, _shm.S_TORQUE_TRIP, _shm.S_RECOVERY,
        _shm.S_SUCCESS_RATE, _shm.S_ALIVE, _shm.S_STATE_SEQ, _shm.S_SEQ,
    }, "S_LAMBDA_TRUNC collides with another state slot"
    for name in ("lambda_trunc_ticks",):
        assert hasattr(srv.OSCTorqueController, "__init__")
        assert hasattr(_fp.RobotDriver, name), f"RobotDriver.{name} missing"
        assert hasattr(_fp.MultiRobotWrapper, name), f"MultiRobotWrapper.{name} missing"
    return f"slot {_shm.S_LAMBDA_TRUNC}, readable through RobotDriver.lambda_trunc_ticks"




def test_saturation_profile_measures_without_touching_tau():
    """The profiler reads tau and the wrench; it must never change either. A capped
    wrench is attributed to the joint the UNcapped law would have loaded hardest."""
    import franka_config as fc_
    window = fc_.control("torque.loop.profile_window_law_ticks")
    law_hz = 1000 / fc_.control("torque.loop.control_decimation")
    assert window == law_hz / fc_.control_fps(), "profile window is not one policy step"
    assert _shm.S_PROF.stop <= _shm.STATE_SIZE and _shm.S_PROF.start >= _shm.S_F_EXT.stop
    assert _shm.S_PROF.stop - _shm.S_PROF.start == _shm.PROF_SIZE

    case = make_case(np.random.default_rng(12))
    T = fk_chain(case["q"])[7]
    goal = (T[:3, 3] + np.array([0.05, -0.03, 0.04]),
            Rotation.from_matrix(Rotation.from_rotvec([0.3, 0.2, -0.4]).as_matrix() @ T[:3, :3]).as_quat(),
            np.full(6, 1500.0), np.full(6, 2 * np.sqrt(1500.0)), None)
    state = FakeState(case["q"], case["dq"], case["ee_pos"], case["R"])

    def tau_at(f_max, m_max):
        s = make_session(case)
        s.osc.ee_force_max, s.osc.ee_moment_max = f_max, m_max
        s._sat, s._sat_i = np.zeros(_shm.PROF_SIZE), 0
        s._sat_ring = np.zeros((srv._PROFILE_WINDOW, 9))
        s._raw_tau = s._compute_tau(state, _goal_block(s, *goal))[0]
        return s

    free = tau_at(np.inf, np.inf)
    s = tau_at(150.0, 15.0)
    before = s._raw_tau.copy()
    s._profile_law_tick()
    assert np.array_equal(s._raw_tau, before), "the profiler changed tau"
    p, g = s._sat, s._gravity
    u = np.abs(before + g) / srv._TAU_LIMIT
    assert np.allclose(p[_shm.P_PEAK][:7], u)
    assert p[_shm.P_PEAK][7] > 1.0 and p[_shm.P_PEAK][8] > 1.0, "case does not cap"
    assert (p[_shm.P_LAW_TICKS], p[_shm.P_CAP_F], p[_shm.P_CAP_M]) == (1, 1, 1)
    assert np.array_equal(p[_shm.P_OVER], (u > 1.0).astype(float))
    want = int(np.argmax(np.abs(free._raw_tau + g) / srv._TAU_LIMIT))
    assert p[_shm.P_CAP_JOINT].sum() == 1 and p[_shm.P_CAP_JOINT][want] == 1, (
        p[_shm.P_CAP_JOINT], want)

    # The peak forgets a tick once a full window of quieter ticks has passed.
    s._raw_tau = -g
    for _ in range(srv._PROFILE_WINDOW):
        s._profile_law_tick()
    assert np.allclose(p[_shm.P_PEAK], 0.0) and p[_shm.P_LAW_TICKS] == 1 + srv._PROFILE_WINDOW
    return f"cap attributed to J{want + 1}, peak u {u.max():.1f}"


# --------------------------------------------------------------------------
# torque.osc.cross_coupling_compensation. Pinned off everywhere above, because
# robosuite has no such term at all.
# --------------------------------------------------------------------------

def _task_accel(q, F, T, uncouple, cross):
    """Realised task-space acceleration, which is (J M^-1 J^T) @ wrench.

    Formed from the controller's own wrench rather than re-derived, so a change to
    how the wrench is built cannot pass this by being wrong in both places.
    """
    J = zero_jacobian(q, ee_pos_base=fk_chain(q)[7][:3, 3])
    M = sim_dynamics.mass_matrix(q)
    Mi = np.linalg.inv(M)
    osc = OSCTorqueController(num_joints=7, uncouple_pos_ori=uncouple,
                              lambda_rcond=0.0, cross_coupling_compensation=cross,
                              ee_force_max=np.inf, ee_moment_max=np.inf)
    osc.goal_pos, osc.goal_ori = np.zeros(3), np.eye(3)
    osc.kp, osc.kd = np.ones(6), np.zeros(6)
    lf, lp, lo, _, _, B = _osc_ctrl_mod.opspace_matrices(M, J, J[:3], J[3:])
    if uncouple:
        f = F - B @ (lo @ T) if cross else F
        W = np.concatenate([lp @ f, lo @ T])
    else:
        W = lf @ np.concatenate([F, T])
    return (J @ Mi @ J.T) @ W


def test_cross_coupling_compensation_cancels_the_rotation_to_translation_leak():
    """The reason it exists: under plain uncoupling a pure roll/pitch/yaw walks the
    flange, because the wrench discards B = Jv M^-1 Jw^T. Compensated, the residual
    linear acceleration is zero to machine precision -- the same thing
    uncouple_pos_ori=false buys, without its 6x6 inverse."""
    rng = np.random.default_rng(31)
    leak_true = leak_cross = 0.0
    for _ in range(200):
        q = _HOME_Q + rng.normal(0, 0.35, 7)
        T = rng.normal(0, 40.0, 3)
        leak_true = max(leak_true, np.linalg.norm(_task_accel(q, np.zeros(3), T, True, False)[:3]))
        leak_cross = max(leak_cross, np.linalg.norm(_task_accel(q, np.zeros(3), T, True, True)[:3]))
    assert leak_true > 1.0, (
        f"plain uncoupling no longer leaks rotation into translation ({leak_true:.3f} "
        "m/s^2); if that is real this setting is pointless")
    assert leak_cross < 1e-9, f"compensated leak {leak_cross:.3e} m/s^2 is not zero"
    return (f"rotation-only command leaks {leak_true:.1f} m/s^2 uncompensated, "
            f"{leak_cross:.1e} compensated (200 poses)")


def test_cross_coupling_compensation_inverts_nothing_ill_conditioned():
    """The whole point of preferring it to uncouple_pos_ori=false. The compensation
    uses lambda_pos, lambda_ori and B; B takes no inverse, and the two 3x3s keep four
    DOF of redundancy. So at the poses where the 6x6 blows up, this does not."""
    q, _ = _worst_conditioned_pose()
    R = fk_chain(q)[7][:3, :3]
    T = 125.0 * _osc_ctrl_mod.orientation_error(
        Rotation.from_rotvec([0.0, 0.0, DELTA_ROT_MAX]).as_matrix() @ R, R)
    J = zero_jacobian(q, ee_pos_base=fk_chain(q)[7][:3, 3])
    Mi = np.linalg.inv(sim_dynamics.mass_matrix(q))

    peak = {}
    for lbl, unc, cross in (("false", False, False), ("true", True, False),
                            ("true+comp", True, True)):
        lf, lp, lo, _, _, B = _osc_ctrl_mod.opspace_matrices(
            sim_dynamics.mass_matrix(q), J, J[:3], J[3:])
        if unc:
            f = -B @ (lo @ T) if cross else np.zeros(3)
            W = np.concatenate([lp @ f, lo @ T])
        else:
            W = lf @ np.concatenate([np.zeros(3), T])
        peak[lbl] = np.abs(J.T @ W).max()

    assert peak["false"] > 500.0, (
        f"the 6x6 no longer blows up here ({peak['false']:.0f} Nm)")
    assert peak["true+comp"] < peak["true"] * 1.5, (
        f"compensation cost more torque than plain uncoupling "
        f"({peak['true+comp']:.0f} vs {peak['true']:.0f} Nm)")
    assert peak["true+comp"] < peak["false"] / 5.0, (
        f"compensation is no cheaper than the 6x6 ({peak['true+comp']:.0f} vs "
        f"{peak['false']:.0f} Nm)")
    return (f"peak demand at a near-singular pose: uncouple=false {peak['false']:.0f} Nm, "
            f"true {peak['true']:.0f} Nm, true+comp {peak['true+comp']:.0f} Nm")


def test_cross_coupling_compensation_is_one_sided_by_construction():
    """Documents the limit rather than hiding it.

    Cancelling BOTH directions is the 6x6 inverse: the symmetric form needs the
    Schur complement A - B C^-1 B^T, which is the object that goes singular. So
    translation still disturbs orientation here, and rotation comes out slower than
    commanded -- realised angular acceleration is (I - B^T Lp B Lo) t.

    That slowdown is bounded, and by the same Schur complement that forbids the
    symmetric form. J M^-1 J^T is PSD, so C - B^T A^-1 B >= 0, hence
    B^T Lp B <= Lo^-1, hence Lo^(1/2) B^T Lp B Lo^(1/2) <= I. The eigenvalues of
    (I - B^T Lp B Lo) therefore lie in [0, 1]: the compensation can slow a rotation
    or stall it, but it can never reverse one or speed one up. Asserted on the
    eigenvalues rather than on ||a||/||t||, which is NOT bounded by 1 -- the
    similarity above is not orthogonal, so a Euclidean ratio above 1 is expected
    for some t and says nothing about the sign.
    """
    rng = np.random.default_rng(32)
    lo_hi, ori_leak, worst_stall = 1.0, 0.0, 1.0
    for _ in range(200):
        q = _HOME_Q + rng.normal(0, 0.35, 7)
        J = zero_jacobian(q, ee_pos_base=fk_chain(q)[7][:3, 3])
        M = sim_dynamics.mass_matrix(q)
        _, lp, lo, _, _, B = _osc_ctrl_mod.opspace_matrices(M, J, J[:3], J[3:])
        ev = np.linalg.eigvals(np.eye(3) - B.T @ lp @ B @ lo).real
        lo_hi = min(lo_hi, ev.min())
        worst_stall = min(worst_stall, ev.min())
        assert ev.max() <= 1.0 + 1e-9, f"eigenvalue {ev.max():.6f} > 1: compensation adds rotation"
        assert ev.min() >= -1e-9, f"eigenvalue {ev.min():.6f} < 0: compensation reverses rotation"
        F = rng.normal(0, 6.0, 3)
        ori_leak = max(ori_leak, np.linalg.norm(_task_accel(q, F, np.zeros(3), True, True)[3:]))
    assert ori_leak > 1e-6, "translation no longer disturbs orientation; this is two-sided"
    return (f"rotation retention eigenvalues in [{worst_stall:.3f}, 1] over 200 poses; "
            f"translation->orientation leak retained (one-sided)")



def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    skipped = []
    reasons = []
    for name, fn in tests:
        try:
            note = fn()
            if isinstance(note, str) and note.startswith("skipped:"):
                skipped.append(name)
                reason = note[len("skipped:"):].strip()
                if reason not in reasons:
                    reasons.append(reason)
                print(f"  SKIP  {name}   [{note}]")
            else:
                print(f"  PASS  {name}" + (f"   [{note}]" if note else ""))
        except AssertionError as e:
            failed.append(name)
            print(f"  FAIL  {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    passed = len(tests) - len(failed) - len(skipped)
    print(f"\n{passed}/{len(tests)} passed"
          + (f", {len(skipped)} skipped" if skipped else "")
          + (f"  FAILED: {failed}" if failed else ""))
    if failed:
        return 1
    if skipped:
        print(f"SKIP: {len(skipped)} of {len(tests)} tests skipped: "
              + "; ".join(reasons))
        return 77
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
