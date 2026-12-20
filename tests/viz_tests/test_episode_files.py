#!/usr/bin/env python3
"""viz/episode_files: companion write / read / upsert, atomic rename, joins that warn.

Run: python tests/viz_tests/test_episode_files.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

try:
    import h5py  # noqa: F401
except ImportError:
    print("SKIP: h5py is not installed")
    sys.exit(0)

from viz import episode_files as ef


def _fields(T=5, H=4):
    return {"gripper": np.linspace(0, 1, T), "gripper_goal": np.ones(T),
            "chunk_base": np.zeros((T, H, 3)), "chunk_total": np.ones((T, H, 3)),
            "chunk_index": np.arange(T)}


def test_write_read_roundtrip_and_upsert():
    with tempfile.TemporaryDirectory() as tmp:
        assert ef.read_companion(tmp) == {}
        ef.write_companion_episode(tmp, "episode_000", _fields(5), video="videos/e0.mp4")
        ef.write_companion_episode(tmp, "episode_001", {"gripper": np.zeros(3)})
        ef.write_companion_episode(tmp, "episode_000", {"gripper": np.ones(7)})
        got = ef.read_companion(tmp)
        assert sorted(got) == ["episode_000", "episode_001"]
        assert got["episode_000"]["gripper"].shape == (7,)
        assert "chunk_base" not in got["episode_000"]          # replaced, not merged
        assert got["episode_000"]["video"] is None
        assert got["episode_001"]["video"] is None
        ef.write_companion_episode(tmp, "episode_002", _fields(2), video="videos/e2.mp4")
        e2 = ef.read_companion(tmp)["episode_002"]
        assert e2["video"] == "videos/e2.mp4" and e2["chunk_total"].shape == (2, 4, 3)
        import h5py
        with h5py.File(Path(tmp) / ef.EXTRA_FILE, "r") as f:
            assert f.attrs["schema"] == ef.EXTRA_SCHEMA
        assert sorted(p.name for p in Path(tmp).iterdir()) == [ef.EXTRA_FILE]   # no temp left


def test_failed_write_keeps_the_old_file():
    with tempfile.TemporaryDirectory() as tmp:
        ef.write_companion_episode(tmp, "a", {"gripper": np.zeros(2)})
        before = (Path(tmp) / ef.EXTRA_FILE).read_bytes()
        try:
            ef.write_companion_episode(tmp, "b", {"gripper": np.zeros(2), "nope": np.zeros(2)})
        except ValueError:
            pass
        else:
            raise AssertionError("unknown field accepted")
        assert (Path(tmp) / ef.EXTRA_FILE).read_bytes() == before
        assert sorted(p.name for p in Path(tmp).iterdir()) == [ef.EXTRA_FILE]


def test_unknown_field_and_bad_shape_raise():
    with tempfile.TemporaryDirectory() as tmp:
        for bad in ({"speed": np.zeros(3)}, {"chunk_base": np.zeros((3, 4))},
                    {"gripper": np.zeros(3), "gripper_goal": np.zeros(4)}):
            try:
                ef.write_companion_episode(tmp, "a", bad)
            except ValueError:
                continue
            raise AssertionError(f"accepted {list(bad)}")
        assert not (Path(tmp) / ef.EXTRA_FILE).exists()


def test_join_matches_warns_once_and_never_raises():
    with tempfile.TemporaryDirectory() as tmp:
        ef.write_companion_episode(tmp, "e", _fields(5))
        comp = ef.read_companion(tmp)
        msgs = []
        assert ef.join_extra(5, "e", comp, warn=msgs.append) is comp["e"] and msgs == []
        assert ef.join_extra(6, "e", comp, warn=msgs.append) is None and len(msgs) == 1
        assert ef.join_extra(5, "missing", comp, warn=msgs.append) is None and len(msgs) == 2
        assert ef.join_extra(5, "e", {}, warn=msgs.append) is None and len(msgs) == 3


def test_missing_file_and_main_helpers():
    with tempfile.TemporaryDirectory() as tmp:
        assert ef.read_companion(tmp) == {}
        assert not ef.has_per_step_data(tmp)
        (Path(tmp) / ef.MAIN_FILE).write_bytes(b"")
        assert ef.has_per_step_data(tmp)
        assert ef.find_main_dir(Path(tmp) / ef.MAIN_FILE) == Path(tmp)
        assert ef.find_main_dir(tmp) == Path(tmp)
        try:
            ef.load_episodes(tmp, which="sim")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing sim file did not raise")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok {t.__name__}")
    print(f"{len(tests)} passed")
