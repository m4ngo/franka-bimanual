"""Episode files of a run: the main layout, the companion file, and how they join.

Main files (`episodes.hdf5`, `sim_replay.hdf5`) follow docs/EPISODE_HDF5.md and are read
through multi-fast's `utils.sysid.episode_hdf5`; nothing new goes in them. Fields the
page needs that the main layout does not allow live in `episodes_extra.hdf5`:

    root attr schema = "franka_episodes_extra/1"
    data/<episode>/{gripper, gripper_goal (T,), chunk_base, chunk_total (T,H,3),
                    chunk_index (T,)}        attr video = path relative to the run folder

The companion is written atomically (temp file, then rename) and joined per episode;
a missing or wrong-length entry costs the page its companion sections and one warning,
never an error.

numpy only at import; h5py and episode_hdf5 are imported inside the functions.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

MAIN_FILE = "episodes.hdf5"
SIM_FILE = "sim_replay.hdf5"
EXTRA_FILE = "episodes_extra.hdf5"
EXTRA_SCHEMA = "franka_episodes_extra/1"

# field name -> trailing shape rank after the time axis
FIELDS = {"gripper": 0, "gripper_goal": 0, "chunk_base": 2, "chunk_total": 2, "chunk_index": 0}
_GROUP = "data"


def write_companion_episode(run_dir, name: str, fields: dict, video: str | None = None) -> Path:
    """Upsert `data/<name>/` into `<run_dir>/episodes_extra.hdf5`, atomically."""
    import h5py

    unknown = sorted(set(fields) - set(FIELDS))
    if unknown:
        raise ValueError(f"unknown companion field(s) {unknown}; allowed: {sorted(FIELDS)}")
    arrays = {}
    for key, value in fields.items():
        arr = np.asarray(value)
        if key == "chunk_index":
            arr = arr.astype(np.int64)
        else:
            arr = arr.astype(np.float32)
        if arr.ndim != 1 + FIELDS[key] or (FIELDS[key] and arr.shape[-1] != 3):
            want = "(T,)" if not FIELDS[key] else "(T, H, 3)"
            raise ValueError(f"companion field {key} must be {want}, got {arr.shape}")
        arrays[key] = arr
    rows = {len(a) for a in arrays.values()}
    if len(rows) > 1:
        raise ValueError(f"companion fields of {name} differ in row count: {sorted(rows)}")

    run_dir = Path(run_dir)
    path = run_dir / EXTRA_FILE
    tmp = run_dir / (EXTRA_FILE + ".tmp")
    if path.is_file():
        tmp.write_bytes(path.read_bytes())
    elif tmp.exists():
        tmp.unlink()
    try:
        with h5py.File(tmp, "a") as f:
            f.attrs["schema"] = EXTRA_SCHEMA
            grp = f.require_group(_GROUP)
            if name in grp:
                del grp[name]
            g = grp.create_group(name)
            for key, arr in arrays.items():
                g.create_dataset(key, data=arr)
            if video is not None:
                g.attrs["video"] = str(video)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def read_companion(run_dir) -> dict:
    """{episode name: {field: array, ..., "video": str | None}}; {} without the file."""
    path = Path(run_dir) / EXTRA_FILE
    if not path.is_file():
        return {}
    import h5py

    out = {}
    with h5py.File(path, "r") as f:
        grp = f[_GROUP] if _GROUP in f else {}
        for name in grp:
            g = grp[name]
            entry = {k: np.asarray(g[k]) for k in g if isinstance(g[k], h5py.Dataset)}
            video = g.attrs.get("video")
            if isinstance(video, bytes):
                video = video.decode()
            entry["video"] = None if video is None else str(video)
            out[name] = entry
    return out


def join_extra(main_episode_T: int, name: str, companion: dict, warn=print) -> dict | None:
    """The companion entry for one episode, or None with ONE warning when it is
    missing or any field's row count differs from the main file's T."""
    entry = companion.get(name)
    if entry is None:
        warn(f"episode {name}: no entry in {EXTRA_FILE}; drawing it without the companion sections")
        return None
    for key, value in entry.items():
        if key != "video" and len(value) != int(main_episode_T):
            warn(f"episode {name}: {EXTRA_FILE} field {key} has {len(value)} rows, "
                 f"{MAIN_FILE} has {int(main_episode_T)}; drawing it without the companion sections")
            return None
    return entry


def has_per_step_data(run_dir) -> bool:
    return (Path(run_dir) / MAIN_FILE).is_file()


def find_main_dir(path) -> Path:
    """A run directory, or the path of its episodes.hdf5 -> the run directory."""
    p = Path(path).expanduser()
    return p.parent if p.is_file() else p


def load_episodes(run_dir, which: str = "main") -> list:
    """[(name, arrays, attrs, curve)] from episodes.hdf5 ("main") or sim_replay.hdf5
    ("sim"), exactly as episode_hdf5.read_episodes returns them."""
    from sysid.multifast import add_to_path

    add_to_path()
    from utils.sysid import episode_hdf5

    if which not in ("main", "sim"):
        raise ValueError(f"which must be 'main' or 'sim', not {which!r}")
    name = episode_hdf5.REAL_FILE if which == "main" else episode_hdf5.SIM_FILE
    path = Path(run_dir) / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    return episode_hdf5.read_episodes(path)
