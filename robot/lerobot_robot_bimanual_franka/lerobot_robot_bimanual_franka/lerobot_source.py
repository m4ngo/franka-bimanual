"""Read a recorded LeRobot dataset from its parquet shards, without decoding
camera streams. Shared by the sysid export and the baseline converters."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# The EE_POS action schema, in feature order.
EE_KEYS = ("x", "y", "z", "qx", "qy", "qz", "qw", "gripper")
POS, QUAT = slice(0, 3), slice(3, 7)
GRIPPER, KP, KD = 7, 8, 9

# Reach bounds separating an absolute goal from a delta. The delta envelope is
# +/-0.05 m per axis (norm <= 0.0866) and the FR3 works at 0.3-0.8 m of reach, so
# nothing legitimate lands between them.
_DELTA_MAX_NORM = 0.10
_ABS_MIN_NORM = 0.15

def _data_root() -> Path | None:
    """The data root, or None when neither FRANKA_DATA_ROOT nor franka_config gives one.
    Resolved when a lookup runs, never at import."""
    try:
        from runs import data_root
        return data_root()
    except (ImportError, RuntimeError):
        return None


def _newest_recording(root: Path, spec: str) -> Path | None:
    """Newest `<root>/recordings/<dataset segment>/*/dataset` holding meta/info.json,
    by the timestamp in the run folder's name (any label: record, replay, filter, strip)."""
    from runs import dataset_segment
    runs_dir = root / "recordings" / dataset_segment(spec)
    found = [d for d in runs_dir.glob("*/dataset") if (d / "meta" / "info.json").is_file()]
    return max(found, key=lambda d: d.parent.name) if found else None


def resolve_root(spec: str) -> Path:
    """Dataset root from a path or a repo id, without touching the network.

    An explicit path wins; then the newest recording of that repo id under the data
    root; then `<data root>/<spec>` and the HuggingFace cache.
    """
    data_root = _data_root()
    hf_cache = Path.home() / ".cache/huggingface/lerobot"
    search_dirs = [d for d in (data_root, hf_cache) if d is not None]
    candidates = [Path(spec).expanduser()]
    recorded = _newest_recording(data_root, spec) if data_root is not None else None
    if recorded is not None:
        candidates.append(recorded)
    candidates += [d / spec for d in search_dirs]
    candidates += [d / spec.split("/")[-1] for d in search_dirs]
    for path in candidates:
        if (path / "meta" / "info.json").is_file():
            return path.resolve()
    raise FileNotFoundError(
        f"no LeRobot dataset for {spec!r}; looked in "
        + ", ".join(str(c) for c in candidates)
    )


def load_frames(root: Path) -> tuple[pd.DataFrame, dict]:
    """Every data shard, concatenated, plus the dataset's info.json.

    The parquet is read directly rather than through `LeRobotDataset`: nothing
    here needs an image, and the dataset class would decode camera streams to
    reach seven joint angles.
    """
    info = json.loads((root / "meta" / "info.json").read_text())
    shards = sorted((root / "data").rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no data/**/*.parquet under {root}")
    df = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    return df, info


def task_names(root: Path) -> dict[int, str]:
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    return {int(idx): str(name) for name, idx in tasks["task_index"].items()}


def arm_prefix(info: dict) -> str:
    """The single `l_`/`r_` prefix this action carries; rejects bimanual."""
    names = list(info["features"]["action"]["names"])
    prefixes = sorted({n.rsplit("_", 1)[0] for n in names if n.endswith("_x")})
    if len(prefixes) != 1:
        raise ValueError(
            f"expected exactly one arm in the action, found {prefixes or names}; "
            "this converter is single-arm."
        )
    prefix = prefixes[0]
    expected = [f"{prefix}_{k}" for k in EE_KEYS] + ["kp", "kd"]
    if names != expected:
        raise ValueError(f"unexpected action schema {names}, expected {expected}")
    return prefix


def action_space(actions: np.ndarray) -> str:
    """`EE_POS` or `EE_DELTA`, decided by reach.

    Both modes emit the SAME feature names, so the recording cannot say which
    one ran, and reading one as the other is not a small error: an absolute
    pose taken as a delta clips to the envelope and re-anchors on the arm
    every step, i.e. "5 cm further and 0.5 rad more from wherever you are".
    """
    norms = np.linalg.norm(actions[:, POS], axis=1)
    if float(np.median(norms)) > _ABS_MIN_NORM:
        return "EE_POS"
    if float(np.max(norms)) < _DELTA_MAX_NORM:
        return "EE_DELTA"
    raise ValueError(
        f"cannot classify the action space: |action_pos| median "
        f"{float(np.median(norms)):.3f} m, max {float(np.max(norms)):.3f} m."
    )


def check_action_space(actions: np.ndarray) -> None:
    """Refuse anything but an EE_POS recording."""
    if action_space(actions) == "EE_DELTA":
        raise ValueError(
            "this looks like an EE_DELTA recording (max |action_pos| = "
            f"{float(np.max(np.linalg.norm(actions[:, POS], axis=1))):.3f} m); record "
            "with EE_POS instead, or relabel with rollouts/replay_dataset.py --mode ee_pose."
        )


class DatasetRun:
    """The run folder for a dataset written by a replay, filter or strip script.

    With no explicit target (`explicit_root=None`) the run is
    `recordings/<repo id>/<ts>-<label>/` and the dataset goes in its `dataset/`
    subfolder; `root` is that path, which LeRobot must create itself. An explicit
    target keeps winning: the folder it names gets a nested-rule manifest, written by
    `attach()` once the dataset exists (LeRobot refuses a root that already exists).
    Use as a context manager so the run ends `done`, `failed` or `interrupted`.
    """

    def __init__(self, label: str, repo_id: str, explicit_root=None, *, moves_arm: bool,
                 inputs=(), output_args=(), data_root=None):
        import runs
        self._runs = runs
        self.label, self.repo_id = label, repo_id
        self.moves_arm, self.inputs = moves_arm, list(inputs)
        self.output_args = list(output_args)
        self.run = None
        self.explicit = Path(explicit_root).expanduser() if explicit_root else None
        if self.explicit is None:
            self.run = runs.new_run("recordings", repo_id, label, moves_arm=moves_arm,
                                    inputs=self.inputs, output_args=self.output_args,
                                    root=data_root)
        self.root = self.explicit if self.explicit else self.run.path / "dataset"

    def attach(self) -> None:
        """Write the manifest into an explicit target, after the dataset was created."""
        if self.explicit is not None and self.run is None:
            self.run = self._runs.attach_run(
                self.explicit, "recordings", self.label, dataset=self.repo_id,
                moves_arm=self.moves_arm, inputs=self.inputs, output_args=self.output_args)

    def __enter__(self) -> "DatasetRun":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.run is not None:
            return self.run.__exit__(exc_type, exc, tb)
        return False
