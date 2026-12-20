"""`python -m viz collect <out-dir> <sweep-id> [...]`: one folder for a set of sweeps.

Gathers the summary sheet, each sweep's text table and the rollout videos, so a run
can be handed over as a single folder:

    python -m viz collect ~/report sail_100_20 bsp_1x bsp_2x

Videos are copied as videos/<sweep>/<task>/<success|timeout>/<original name>. The
summary sheet is `summary.html`; each sweep's table is `<sweep>.summary.txt`; `index.json`
lists what came from where. Only reads the rollouts; nothing touches the robot.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
from pathlib import Path


def add_arguments(p) -> None:
    p.add_argument("out_dir", type=Path, help="folder to gather into (created if missing)")
    p.add_argument("sweeps", nargs="+", help="sweep ids (as evaluate.py prints them)")


def osc_of(env: dict) -> dict | None:
    osc = (env or {}).get("osc")
    return osc or None


def run(args) -> int:
    import runs
    from viz import summary as S
    from viz import summary_html, summary_text

    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    sweeps = list(args.sweeps)

    found = [(p, m) for p, m in runs.iter_runs("rollouts")
             if (m.get("run") or {}).get("sweep") in sweeps]
    if not found:
        print(f"no runs tagged {sweeps!r} under {runs.data_root() / 'rollouts'}")
        return 1

    for sweep in sweeps:
        items = [(p, m) for p, m in found if m["run"]["sweep"] == sweep]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            summary_text.render_sweep(sweep, items)
        (out / f"{sweep}.summary.txt").write_text(buf.getvalue())

    infos = [S.load_run(p, m) for p, m in found]
    (out / "summary.html").write_text(
        summary_html.render(f"Sweep: {', '.join(sweeps)}", infos, out, "the collected sweeps"))

    index, total = [], 0
    for path, doc in found:
        sweep = doc["run"]["sweep"]
        task = (doc.get("environment") or {}).get("task") or path.parent.name
        vids = sorted((path / "videos").glob("*.mp4"))
        n_ok = 0
        for v in vids:
            # The rollout names each file with its outcome; the successful ones are what anyone watches.
            verdict = "success" if v.stem.endswith("_success") else "timeout"
            dest = out / "videos" / sweep / task / verdict
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(v, dest / v.name)
            n_ok += verdict == "success"
        total += len(vids)
        s = doc.get("summary") or {}
        index.append({"sweep": sweep, "method": doc["run"]["method"], "task": task,
                      "run": doc["run_id"], "run_dir": str(path), "osc": osc_of(doc.get("environment")),
                      **{k: s.get(k) for k in ("episodes", "successes", "success_rate",
                                               "mean_time_to_success_s", "median_time_to_success_s",
                                               "ee_force_n")},
                      "videos": len(vids), "videos_success": n_ok, "videos_timeout": len(vids) - n_ok})
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    ok = sum(r["videos_success"] for r in index)
    print(f"{len(index)} runs, {total} videos ({ok} success / {total - ok} timeout) -> {out}")
    print(f"collected into {out}")
    for f in sorted(out.iterdir()):
        print(f.name)
    return 0
