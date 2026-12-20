"""`python -m viz package` and `collect` over synthetic real runs (unregistered in run_all.py).

Run: PYTHONPATH=<repo>:<repo>/sysid/multi-fast python tests/viz_tests/test_package.py
"""
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
tmp = Path(tempfile.mkdtemp())
os.environ["FRANKA_DATA_ROOT"] = str(tmp)

DATASET = "Org/task-a"


def make_run(ts, method, speed=None, residual=None, sweep=None, eps=20):
    d = tmp / "rollouts" / "Org__task-a" / f"{ts}-{method}"
    d.mkdir(parents=True)
    doc = {"run_id": d.name, "status": "finished", "run": {"method": method, "sweep": sweep},
           "environment": {"physical_arm": "left", "task": "task-a"},
           "parameters": {"speed_up_times": speed},
           "policy": {"residual_enabled": residual, "control_mode": "EE_POS",
                      "checkpoint": {"path": "/ckpt"}, "base_policy": {"path": "/b"}},
           "summary": {"episodes": eps, "successes": eps // 2, "success_rate": 0.5,
                       "median_time_to_success_s": 4.0, "mean_time_to_success_s": 4.2}}
    (d / "manifest.json").write_text(json.dumps(doc))
    (d / "episodes.jsonl").write_text("".join(
        json.dumps({"episode": i, "success": i % 2 == 0, "wall_time_s": 4.0}) + "\n" for i in range(eps)))
    (d / "episode_000.html").write_text("<html></html>")
    (d / "videos").mkdir()
    (d / "videos" / "ep0_success.mp4").write_bytes(b"x")
    (d / "videos" / "ep1_fail.mp4").write_bytes(b"y")
    return d


make_run("20261001_000000", "bspline", 1.0, sweep="s1")
make_run("20261001_010000", "bspline", 2.0, sweep="s1")
make_run("20261001_020000", "multifast", residual=True, sweep="s1")
make_run("20261001_030000", "multifast", residual=False, eps=3)    # too few episodes: skipped

from viz import cli  # noqa: E402

out = tmp / "bundle"
assert cli.main(["package", DATASET, "--no-videos", "--out", str(out)]) == 0
for rel in ("summary.html", "summary.txt", "stats/runs.json", "viz/B-Spline_1x/episode_000.html",
            "viz/base_dp_plus_ZAP/episode_000.html"):
    assert (out / rel).is_file(), rel
assert (out / "manifest.json").is_file()
assert not (out / "viz" / "base_dp").exists()
labels = [r["label"] for r in json.loads((out / "stats/runs.json").read_text())]
assert labels == ["B-Spline 1x", "B-Spline 2x", "base dp + ZAP"], labels
assert out.with_suffix(".zip").is_file() and zipfile.ZipFile(out.with_suffix(".zip")).testzip() is None
assert cli.main(["package", DATASET, "--no-videos", "--out", str(out)]) == 2   # never replaced

col = tmp / "collected"
assert cli.main(["collect", str(col), "s1"]) == 0
idx = json.loads((col / "index.json").read_text())
assert len(idx) == 3 and all(r["videos_success"] == 1 and r["videos_timeout"] == 1 for r in idx)
assert (col / "videos/s1/task-a/success/ep0_success.mp4").is_file()
assert (col / "videos/s1/task-a/timeout/ep1_fail.mp4").is_file()
assert (col / "summary.html").is_file() and (col / "s1.summary.txt").is_file()
print("ok")
