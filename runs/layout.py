"""Where run folders live and what they are called. Standard library only."""

from __future__ import annotations

import os
import time
from pathlib import Path

KINDS = ("recordings", "training", "rollouts", "sysid", "eval", "calibration")


def data_root(override: str | Path | None = None) -> Path:
    """The data root: an explicit override, else $FRANKA_DATA_ROOT, else config/paths.yaml.

    Only called when a path is needed, never at import: franka_config is imported
    here and nowhere else, so the baseline venvs can import `runs` without it.
    """
    if override:
        return Path(override).expanduser()
    env = os.environ.get("FRANKA_DATA_ROOT")
    if env:
        return Path(env).expanduser()
    try:
        import franka_config as fc
        return fc.data_root()
    except ImportError as exc:
        raise RuntimeError(
            "cannot find the data root: the `franka_config` package is not importable "
            "and FRANKA_DATA_ROOT is not set. Install it "
            "(uv pip install --no-deps -e config/franka_config -C editable_mode=compat) "
            "or export FRANKA_DATA_ROOT."
        ) from exc


def dataset_segment(text: str) -> str:
    """One path segment from a dataset id: `org/name` -> `org__name`, so every run
    sits exactly three levels below the root. Unsafe characters become `-`."""
    flat = str(text).strip().replace("/", "__")
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in flat).strip(".-")
    return cleaned if cleaned and cleaned not in (".", "..") else "unknown"


def _safe_segment(text: str) -> str:
    """The old relative path from a dataset id (keeps `org/name` as two levels).
    Re-exported for old callers only; new paths use `dataset_segment`."""
    parts = []
    for raw in text.strip().split("/"):
        cleaned = "".join(
            ch if (ch.isalnum() or ch in "._-") else "-" for ch in raw
        ).strip(".-")
        if cleaned and cleaned not in (".", ".."):
            parts.append(cleaned)
    return "/".join(parts) or "unknown"


def stamp(when: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(when))


def make_folder(parent: Path, label: str, when: float | None = None) -> Path:
    """Create `<parent>/<YYYYmmdd_HHMMSS>-<label>/`, never merging into an existing one.

    A same-second collision (parallel sweep units) takes the next second, up to 30
    tries. With an explicit `when` there is no retry: the caller asked for that time.
    """
    label = dataset_segment(label)
    for attempt in range(30):
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(when))
        path = Path(parent) / f"{ts}-{label}"
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError as exc:
            if when is not None or attempt == 29:
                raise FileExistsError(
                    f"{path} already exists. Two runs of {label!r} within the same "
                    "second cannot be told apart; wait a second and start again."
                ) from exc
            time.sleep(1.0)
    raise AssertionError("unreachable")


def newest_folder(parent: Path, label: str) -> Path | None:
    """The newest `<ts>-<label>` folder under `parent`, by the timestamp in its name."""
    label = dataset_segment(label)
    found = [p for p in Path(parent).glob(f"[0-9]*_[0-9]*-{label}") if p.is_dir()]
    return max(found, key=lambda p: p.name) if found else None
