"""Per-run policy chunk log: chunks.npz, written by the SAIL / B-Spline rollouts.

Copied from rollout_viz.py, which stays until the old scripts are deleted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CHUNKS_FILE = "chunks.npz"


class ChunkLog:
    """Every episode's plans for one run, as chunks.npz.

    chunk_step_003 (K,) is the dispatch step each of episode 3's K plans arrived
    at; chunk_pose_003 (K, N, 7) the plans as base-frame [xyz, quat_xyzw] poses,
    NaN-padded to the longest. Rewritten whole per episode, as ForceLog is.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.arrays: dict[str, np.ndarray] = {}

    def add(self, episode: int, chunks: list[tuple[int, np.ndarray]]) -> None:
        if not chunks:
            return
        pose = np.full((len(chunks), max(len(c) for _, c in chunks), 7), np.nan, np.float32)
        for i, (_, c) in enumerate(chunks):
            pose[i, :len(c)] = c
        self.arrays[f"chunk_step_{episode:03d}"] = np.array([s for s, _ in chunks], np.int64)
        self.arrays[f"chunk_pose_{episode:03d}"] = pose
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **self.arrays)
        tmp.replace(self.path)


def read_chunks(run_dir) -> dict:
    """Every array of `<run_dir>/chunks.npz` (chunk_step_NNN, chunk_pose_NNN); {} without it."""
    path = Path(run_dir) / CHUNKS_FILE
    return dict(np.load(path)) if path.is_file() else {}
