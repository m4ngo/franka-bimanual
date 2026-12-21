"""Policy wrappers for the base (LeRobot ACT/diffusion) and residual policies.

Action spaces
-------------
Base policy output  : (T, 10) [x, y, z, qx, qy, qz, qw, gripper, kp, kd]
                      ABSOLUTE EE pose in the robot base frame (EE_POS), in the
                      physical units the lerobot postprocessor returns: metres and a
                      unit quaternion (xyzw). run_residual.py refuses a checkpoint
                      trained on per-step deltas (BasePolicy.action_space).
                    or (T, 9) [dx, dy, dz, rx, ry, rz, gripper, kp, kd] (CHUNK_RELATIVE,
                      policy/training/lerobot_train_chunkrel.py): each pose relative to
                      the pose at the latest observation, in metres and a rotvec (rad).

Residual input chunk: (_RESIDUAL_HORIZON, 9) [dx, dy, dz, rx, ry, rz, gripper, kp, kd]
                      Each base pose relative to the pose the base planned from:
                      position / 0.05 m, rotvec / 0.5 rad (env_wrapper.chunk_to_relative),
                      gripper in robosuite's [-1, 1] (env_wrapper.residual_input).

Residual output     : (_CHUNK_EXEC, 9) [damping, stiffness, dx, dy, dz, rx, ry, rz, grip_delta]
                      per step, normalised as the input. Gains first, damping before
                      stiffness (multi-fast convention). With the checkpoint's
                      `gripper_running_sum`, grip_delta is one frame's step of the
                      running sum (env_wrapper.GripperSum).
"""

import functools
import logging
from collections import deque
from pathlib import Path

import numpy as np
import torch

from policy.lerobot_inference import ChunkPolicy  # noqa: E402
from rollouts.residual.env_wrapper import _CHUNK_EXEC, _GAINS_MAG, _RESIDUAL_MAG, _STATE_OBS_KEYS  # noqa: E402
from lerobot.datasets import LeRobotDataset  # noqa: E402
from sysid.multifast import add_to_path  # noqa: E402
from lerobot_robot_bimanual_franka.lerobot_source import action_space as _action_space  # noqa: E402

logger = logging.getLogger(__name__)

# Where each sim proprio key sits in the 18-wide vector the runners build.
_PROPRIO_LAYOUT = {"robot0_eef_pos": (0, 3), "robot0_eef_quat": (3, 7), "robot0_gripper_qpos": (7, 9),
                   "controller_state": (9, 11), "robot0_eef_vel": (11, 17),
                   "gripper_offset": (17, 18)}
_DEFAULT_PROPRIO_KEYS = [k for k in _PROPRIO_LAYOUT if k != "gripper_offset"]


def _format_obs_for_policy(obs: dict) -> dict:
    """Raw robot obs -> the observation.* keys the lerobot preprocessor picks up,
    as the record loop's build_dataset_frame names them."""
    formatted = {"observation.state": np.array([obs[k] for k in _STATE_OBS_KEYS], dtype=np.float32)}
    for k, v in obs.items():
        if isinstance(v, np.ndarray) and v.ndim == 3:  # HWC camera image
            formatted[f"observation.images.{k}"] = v
    return formatted


class ObservationHistory:
    """A base policy's view of the episode: one observation per control step.

    Kept the way LeRobot's select_action keeps its queue -- the first
    observation repeated until n_obs_steps are held -- so a chunk inferred at a
    boundary plans from consecutive steps, not from the previous boundary.
    """

    n_obs_steps = 1
    chunk_relative = False  # infer() emits poses relative to the latest observation's
    _frames: "deque | tuple" = ()

    def reset(self) -> None:
        self._frames = ()

    def observe(self, obs: dict) -> None:
        if self._frames:
            self._frames.append(obs)
        else:
            self._frames = deque([obs] * self.n_obs_steps, maxlen=self.n_obs_steps)

    def window(self) -> list[dict]:
        """The last n_obs_steps observations, oldest first; a copy a worker thread can keep."""
        return list(self._frames)


class BasePolicy(ObservationHistory):
    """A pretrained lerobot ACT / diffusion policy, on the arm's observations.

    It sets the control loop's step budget; `amp` and `compile_mode` are the
    levers on its cost (policy/lerobot_inference.ChunkPolicy, which the sim's
    policy server shares, so a base plans identically on the arm and in sim).
    """

    def __init__(self, path: str, device: str = "cuda",
                 amp: str | None = None, compile_mode: str | None = None) -> None:
        self.core = ChunkPolicy(path, device=device, amp=amp, compile_mode=compile_mode)
        self.path = self.core.path
        self.device = self.core.device
        self.n_obs_steps = self.core.n_obs_steps
        self.n_action_steps = int(self.core.config.n_action_steps)  # rows infer() returns
        self.policy = self.core.policy

    def reset(self) -> None:
        super().reset()
        self.core.reset()

    @functools.cached_property
    def chunk_relative(self) -> bool:
        return self.action_space() == "CHUNK_RELATIVE"

    def action_space(self) -> str:
        """`EE_POS`, `EE_DELTA` or `CHUNK_RELATIVE`, read off the checkpoint's own unnormaliser
        stats: lerobot_source.action_space's rule, applied to the extremes of the action range."""
        from safetensors.numpy import load_file

        pattern = "policy_postprocessor_step_*_unnormalizer_processor.safetensors"
        root = self.path
        if not root.is_dir():  # a Hub repo id: the files sit in the HF cache
            from huggingface_hub import snapshot_download
            root = Path(snapshot_download(str(self.path), allow_patterns=[pattern]))
        files = sorted(root.glob(pattern))
        if not files:
            raise FileNotFoundError(f"no unnormaliser stats under {self.path}; cannot tell whether "
                                    "this checkpoint emits poses or deltas")
        stats = load_file(str(files[0]))
        # 9 wide is lerobot_train_chunkrel.py's [dpos, rotvec, gripper, kp, kd]; its range reads as EE_POS.
        if any(k.startswith("action.") and v.shape[-1] == 9 for k, v in stats.items()):
            return "CHUNK_RELATIVE"
        if "action.min" in stats and "action.max" in stats:
            corners = np.stack([stats["action.min"][:3], stats["action.max"][:3]])
        elif "action.mean" in stats and "action.std" in stats:
            mean, std = stats["action.mean"][:3], stats["action.std"][:3]
            corners = np.stack([mean - 3 * std, mean + 3 * std])
        else:
            raise KeyError(f"{files[0]} holds no action min/max or mean/std")
        rows = np.zeros((2, 7), dtype=np.float64)
        rows[:, :3] = corners
        return _action_space(rows)

    def infer(self, window: list[dict]) -> np.ndarray:
        """(T, 10) planned from `window` (ObservationHistory.window, oldest first)."""
        return self.core.infer_frames([_format_obs_for_policy(obs) for obs in window])

    def sample(self, window: list[dict], **guide) -> tuple[np.ndarray, np.ndarray]:
        """ChunkPolicy.sample on `window`: the whole trajectory, unnormalised and normalised."""
        return self.core.sample([_format_obs_for_policy(obs) for obs in window], **guide)


class Trajectory(ObservationHistory):
    """Episode 0 of a recording replayed as base chunks: 10 rows per call, advancing one chunk."""

    def __init__(self, path: str, device: str = "cuda") -> None:
        self.trajectory = np.array(LeRobotDataset(path, episodes=[0]).select_columns("action")["action"])
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.cur_step = 0

    def action_space(self) -> str:
        return _action_space(np.asarray(self.trajectory, dtype=np.float64))

    def infer(self, window: list[dict]) -> np.ndarray:
        chunk = self.trajectory[self.cur_step:self.cur_step + 10]
        self.cur_step += _CHUNK_EXEC
        return chunk


class ResidualPolicy:
    """The CrossAttentionPolicy student from a multi-fast best.pt.

    Preprocessing, output clips and the composition bound come from the
    checkpoint -- its data_kwargs and teacher stamp -- as eval_distill's
    StudentPredictor reads them; policy.yaml fills in only for an unstamped one.
    """

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        add_to_path()
        from utils.distill.policy import CrossAttentionPolicy

        self.device = torch.device(device)
        ckpt = torch.load(checkpoint_path, map_location=device)
        if "model_init_kwargs" not in ckpt:
            raise KeyError("Checkpoint missing 'model_init_kwargs'.")
        model_kwargs = ckpt["model_init_kwargs"]
        self.model = CrossAttentionPolicy(**model_kwargs)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()

        data_kwargs = ckpt.get("data_kwargs", {})
        if data_kwargs.get("use_rgb", False):
            raise ValueError("Checkpoint trained with use_rgb=True; the real cloud is xyz-only. "
                             "Retrain without RGB or use a different checkpoint.")
        keys = data_kwargs.get("proprio_keys") or _DEFAULT_PROPRIO_KEYS
        missing = [k for k in keys if k not in _PROPRIO_LAYOUT]
        if missing:
            raise ValueError(f"checkpoint proprio_keys {missing} have no real-robot source")
        self._proprio_idx = np.concatenate([np.arange(*_PROPRIO_LAYOUT[k]) for k in keys])
        if len(self._proprio_idx) != model_kwargs["proprio_dim"]:
            raise ValueError(f"proprio_keys {keys} give {len(self._proprio_idx)} values, model expects "
                             f"{model_kwargs['proprio_dim']} (history_len={data_kwargs.get('history_len')})")
        self.center_on_eef = bool(data_kwargs.get("center_on_eef", False))
        self.num_points = int(data_kwargs.get("num_points", 2048))
        crop = data_kwargs.get("crop_half_extent")
        self.crop_half_extent = None if crop is None else float(crop)
        self.teacher: dict | None = data_kwargs.get("teacher")
        self._read_bounds(self.teacher or {}, int(model_kwargs.get("output_chunk_size", _CHUNK_EXEC)))

        self.zero_residual = False  # ablation: keep the gains, drop position/rotation/gripper
        self.zero_gains = False     # ablation: keep position/rotation/gripper, stock gains
        self.last_network_pcd: np.ndarray | None = None  # the cloud the network saw last
        logger.info(
            "ResidualPolicy loaded: encoder=%s center_on_eef=%s num_points=%d crop_half_extent=%s "
            "(frame=%s proprio_keys=%s) teacher=%s -> clip gains %.2f residual %.2f, "
            "composed bound %.1f",
            model_kwargs.get("encoder_type", "pointnet_lite"), self.center_on_eef, self.num_points,
            self.crop_half_extent, data_kwargs.get("frame"), data_kwargs.get("proprio_keys"),
            self.teacher, self.gains_mag, self.residual_bound, self.composed_action_bound,
        )

    def _read_bounds(self, teacher: dict, chunk_size: int) -> None:
        if not teacher:
            logger.warning("checkpoint carries no teacher stamp; clipping with policy.yaml's "
                           "residual magnitudes, which may not be what it trained on")
        self.gains_mag = float(teacher.get("gains_mag") or _GAINS_MAG)
        residual_mag = float(teacher.get("residual_mag") or _RESIDUAL_MAG)
        # A cumulative teacher's labels are a cumsum over the chunk.
        self.residual_bound = residual_mag * (chunk_size if teacher.get("cumulative_residual") else 1)
        self.composed_action_bound = float(teacher.get("composed_action_bound") or 1.0)
        # Trained with the gripper summed frame by frame: its labels are one frame's step,
        # never a cumsum. An unstamped checkpoint keeps the old per-chunk sum.
        self.gripper_running_sum = bool(teacher.get("gripper_running_sum"))
        self.gripper_bound = residual_mag if self.gripper_running_sum else self.residual_bound

    def infer(self, obs: dict) -> np.ndarray:
        """(_CHUNK_EXEC, 9) [damping, stiffness, dpos(3), drot(3), dgrip], normalised and clipped.

        obs: "action_chunk" (horizon, 9) from env_wrapper.residual_input, whose kp/kd
        columns the model does not take; "proprio" (18,) [pose(7), finger qpos(2),
        damping, kp, twist(6), gripper offset]; "point_cloud" (N, 3) in the proprio pose's frame.
        The model sees only its checkpoint's proprio_keys; the cloud is centred on
        proprio[:3] either way.
        """
        proprio = obs["proprio"]
        pcd = self._prepare_pcd(obs["point_cloud"].astype(np.float32), proprio[:3])
        self.last_network_pcd = pcd
        base_action = obs["action_chunk"][:, :7].flatten().astype(np.float32)
        with torch.inference_mode():
            out = self.model(self._tensor(pcd), self._tensor(proprio[self._proprio_idx]),
                             self._tensor(base_action))

        result = out.squeeze(0).cpu().numpy().reshape(_CHUNK_EXEC, 9)
        result[:, :2] = np.clip(result[:, :2], -self.gains_mag, self.gains_mag)
        result[:, 2:8] = np.clip(result[:, 2:8], -self.residual_bound, self.residual_bound)
        result[:, 8] = np.clip(result[:, 8], -self.gripper_bound, self.gripper_bound)
        if self.zero_residual:
            result[:, 2:] = 0.0
        if self.zero_gains:
            result[:, :2] = 0.0
        return result

    def _prepare_pcd(self, pcd: np.ndarray, eef_pos: np.ndarray) -> np.ndarray:
        """Crop, resample, center: the sim dataset path's order."""
        pcd = pcd[:, :3]
        if self.crop_half_extent is not None:
            mask = np.all(np.abs(pcd - eef_pos) <= self.crop_half_extent, axis=1)
            if mask.any():
                pcd = pcd[mask]
        if len(pcd) != self.num_points:
            idx = np.random.choice(len(pcd), self.num_points, replace=len(pcd) < self.num_points)
            pcd = pcd[idx]
        pcd = pcd.copy()
        if self.center_on_eef:
            pcd -= eef_pos
        return pcd

    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0)
