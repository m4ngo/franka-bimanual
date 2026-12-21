"""The episode page: one self-contained HTML per episode of a run (PLAN S3).

    render_run_pages(run_dir, out_dir=None, episode=None) -> [Path]

A run with `episodes.hdf5` gets the full page (header, 3D view, video when the companion
names one, panels, overlay and `errors.json` when `sim_replay.hdf5` has the episode). A run
with neither that file nor `dataset/` gets the reduced page (header, video, force, outcome).
Plotly is loaded from its CDN, as the old pages did, so a page needs network once.

Heavy imports (plotly, h5py, multi-fast) are inside the functions that use them.
"""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

import numpy as np

from viz import episode_files, geometry
from viz import page_data as pd_
from viz.labels import config_label

CSS = """
*{box-sizing:border-box}body{margin:0;font:12px/1.35 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#1d2125;background:#fff}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px}.muted{color:#5b6570}
a{color:#1a5fb4;text-decoration:none}
header{padding:10px 16px 8px;border-bottom:1px solid #c4cbd2}
.top{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap}.title{font-size:18px;font-weight:700}
.badge{border:1px solid #1d2125;padding:0 6px;font-weight:600}.pill{color:#fff;padding:1px 8px;font-weight:600}
.nav{margin-left:auto}.prov{margin-top:6px;line-height:1.5}
#sec-figure{position:relative;padding:0 6px}
#sec-video{position:absolute;border:1px dashed #9aa5b1;background:#fff;padding:4px;overflow:hidden}
#sec-video video{width:100%;max-height:calc(100% - 20px);background:#2a2f36}
section.block{margin:10px 16px;border:1px dashed #9aa5b1;padding:6px 10px}
section.block h2{font-size:13px;margin:0 0 4px}
.note{margin:10px 16px;padding:8px 10px;background:#f4f6f8;border-left:3px solid #9aa5b1}
table.kv td{padding:1px 14px 1px 0}
"""
OUTCOME_COLORS = {"success": "#1f7a3d", "failure": "#b3261e", "timeout": "#b3261e",
                  "aborted": "#8a6d00"}


# ---------------------------------------------------------------- shared header

def _esc(x) -> str:
    return html.escape(str(x))


def episode_file_name(name: str) -> str:
    return f"episode_{name}.html"


def _outcome(ep_attrs: dict, row: dict | None) -> tuple[str, str]:
    """(label, css key): the verdict from episodes.jsonl, else the `success` attr."""
    verdict = (row or {}).get("verdict")
    if verdict:
        return str(verdict).upper(), str(verdict)
    ok = (row or {}).get("success", ep_attrs.get("success"))
    if ok is None:
        return "NO VERDICT", "none"
    return ("SUCCESS", "success") if ok else ("FAILURE", "failure")


def _command_text(manifest: dict) -> str:
    cmd = manifest.get("command") or {}
    sessions = manifest.get("sessions")
    if not cmd and sessions:
        cmd = sessions[-1].get("command") or {}
    argv = cmd.get("argv")
    if argv:
        return " ".join(str(a) for a in argv)
    return str(cmd.get("entry") or "") if isinstance(cmd, dict) else str(cmd)


def _checkpoint(manifest: dict) -> str | None:
    inputs = manifest.get("inputs")
    items = inputs.values() if isinstance(inputs, dict) else (inputs or [])
    for it in items:
        if isinstance(it, dict) and it.get("kind") == "checkpoint":
            return str(it.get("path"))
    return None


def _task(manifest: dict, attrs: dict) -> str:
    env = manifest.get("environment") or {}
    for v in (attrs.get("task"), env.get("task"), (manifest.get("parameters") or {}).get("task"),
              manifest.get("dataset")):
        if v:
            return str(v)
    return "-"


def header_html(run: pd_.Run, name: str, attrs: dict, *, steps: int | None, fps: float,
                peak_force: float | None, has_sim: bool, sim_note: str | None,
                out_dir: Path, others: list[str], warnings=(), notes=()) -> str:
    m = run.manifest
    num = pd_.episode_number(name, attrs)
    row = run.jsonl.get(num) if num is not None else None
    label, key = _outcome(attrs, row)
    color = OUTCOME_COLORS.get(key, "#5b6570")
    domain = _domain(run)
    badges = f'<span class="badge">{domain.upper()}</span>'
    if has_sim:
        badges += ' <span class="badge" style="color:#8e44ad;border-color:#8e44ad">+ SIM REPLAY</span>'
    stats = []
    if steps and fps:
        stats.append(f"duration {steps / fps:.1f} s &middot; {steps} steps at {fps:g} Hz")
    elif row and row.get("steps"):
        stats.append(f"{row['steps']} steps")
    if peak_force is not None:
        stats.append(f"peak force {peak_force:.1f} N")
    pos = others.index(name) if name in others else -1
    rel = os.path.relpath(run.path / "manifest.json", out_dir)
    nav = []
    if pos > 0:
        nav.append(f'<a href="{_esc(episode_file_name(others[pos - 1]))}">&larr; ep {_esc(others[pos - 1])}</a>')
    if 0 <= pos < len(others) - 1:
        nav.append(f'<a href="{_esc(episode_file_name(others[pos + 1]))}">ep {_esc(others[pos + 1])} &rarr;</a>')
    if (run.path / "manifest.json").is_file():
        nav.append(f'<a href="{_esc(rel)}">manifest.json</a>')
    git = m.get("git") or {}
    commit = (git.get("commit") or "-")[:7]
    dirty = "yes" if git.get("dirty") else "no"
    env = m.get("environment") or {}
    prov = [f'<span class="muted">command</span> {_esc(_command_text(m) or "-")}<br>',
            f'<span class="muted">commit</span> {_esc(commit)} (dirty: {dirty}) &nbsp;&nbsp; ']
    ck = _checkpoint(m)
    if ck:
        prov.append(f'<span class="muted">checkpoint</span> {_esc(ck)} &nbsp;&nbsp; ')
    prov.append(f'<span class="muted">run</span> {_esc(run.path)}')
    if env.get("rig_profile"):
        prov.append(f' &nbsp;&nbsp; <span class="muted">rig</span> {_esc(env["rig_profile"])}')
    if sim_note:
        prov.append(f'<br><span class="muted">sim replay</span> {_esc(sim_note)}')
    banner = "".join(f'<div style="color:#b3261e;font-weight:700">{_esc(w)}</div>' for w in warnings)
    banner += "".join(f'<div class="muted">{_esc(n)}</div>' for n in notes)
    total = len(others)
    of = f" of {total}" if total > 1 else ""
    return (
        '<header id="sec-header"><div class="top">'
        f'<div class="title">{_esc(config_label(m))}</div>{badges}'
        f'<div>task <b>{_esc(_task(m, attrs))}</b></div><div>episode <b>{_esc(name)}</b>{of}</div>'
        f'<span class="pill" style="background:{color}">{_esc(label)}</span>'
        f'<span class="muted">{" &middot; ".join(stats)}</span>'
        f'<div class="nav">{" &nbsp; ".join(nav)}</div></div>'
        f'<div class="mono prov">{"".join(prov)}</div>{banner}</header>')


def _domain(run: pd_.Run) -> str:
    import runs

    return runs.domain_of(run.manifest, run.path)


def _sim_note(run: pd_.Run, sim: dict) -> str:
    bits = [episode_files.SIM_FILE]
    root = run.sim_root_attrs
    if root.get("producer"):
        bits.append(f"from {root['producer']}")
    mode = sim["attrs"].get("mode")
    if mode:
        bits.append(f"mode {mode}")
    return ", ".join(bits)


def _page(title: str, body: str, sections: list, head_extra: str = "") -> str:
    return ("<!doctype html><html><head><meta charset=\"utf-8\">"
            f"<title>{_esc(title)}</title><style>{CSS}</style>{head_extra}</head><body>{body}"
            f'<script type="application/json" id="page-sections">{json.dumps(sections)}</script>'
            "</body></html>")


_SYNC_JS = """
var gd = document.getElementById('{id}'); var v = document.getElementById('video-el');
var fps = {fps}, stride = {stride};
function seek(i){{ if(v && isFinite(i)) v.currentTime = i / fps; }}
gd.on('plotly_animatingframe', function(e){{ seek(parseInt(e.frame.name) * stride); }});
gd.on('plotly_sliderchange', function(e){{ seek(parseInt(e.step.label)); }});
"""


def _video_html(video: str | None, run: pd_.Run, out_dir: Path, box: dict | None) -> str:
    if not video:
        return ""
    src = os.path.relpath(run.path / video, out_dir)
    style = ""
    if box:
        m = {"l": 10, "r": 10, "t": 20, "b": 110}
        h = box["height"]
        style = (f"left:calc({m['l']}px + {box['left']:.4f}*(100% - {m['l'] + m['r']}px) + 6px);"
                 f"width:calc({box['width']:.4f}*(100% - {m['l'] + m['r']}px));"
                 f"bottom:{m['b']}px;height:calc({h:.4f}*(var(--figh) - {m['t'] + m['b']}px));")
    return (f'<section id="sec-video" style="{style}"><b>Camera frame</b>'
            f'<video id="video-el" src="{_esc(src)}" controls muted preload="metadata"></video></section>')


def _full_page(run: pd_.Run, ep: dict, sim: dict | None, out_dir: Path, others: list,
               extra_sections=(), html_sections=()) -> tuple[str, dict | None]:
    """(page html, errors summary or None) for one episode with per-step data."""
    from viz.page_figure import build_episode_figure

    name, at = ep["name"], ep["attrs"]
    arm = pd_.resolve_arm(at, run.manifest)
    n = int(at.get("num_samples", len(ep["arrays"]["eef_pos"])))
    comp = episode_files.join_extra(n, name, run.companion, warn=pd_.warn) if run.companion else None
    if not run.companion:
        pd_.warn(f"episode {name}: no {episode_files.EXTRA_FILE}; drawing it without the companion sections")
    d = pd_.episode_arrays(ep, arm, comp, run.forces)
    s = pd_.sim_arrays(sim, arm) if sim is not None else None
    errors = None
    if s is not None:
        errors = {"episode": name, **pd_.compute_reach_errors(d, s, ep, sim)}
    video = d.get("video")
    fps = d["fps"] or None
    fig = build_episode_figure(d, ep, s, sim, arm=arm, fps=fps, has_video=bool(video),
                               extra_sections=extra_sections)
    meta = fig.layout.meta
    peak = float(np.linalg.norm(d["force"], axis=1).max()) if len(d["force"]) else None
    head = header_html(run, name, at, steps=meta["steps"], fps=meta["fps"], peak_force=peak,
                       has_sim=sim is not None, sim_note=_sim_note(run, sim) if sim else None,
                       out_dir=out_dir, others=others, warnings=meta["warnings"], notes=meta["notes"])
    div_id = "episode-figure"
    post = _SYNC_JS.format(id=div_id, fps=meta["fps"], stride=meta["stride"]) if video else ""
    fig_html = fig.to_html(full_html=False, include_plotlyjs=True, div_id=div_id, post_script=post,
                           config={"responsive": True})
    vid = _video_html(video, run, out_dir, meta["video_box"])
    sections = [{"id": "header", "title": "Header"}] + list(meta["sections"])
    body = [head, f'<div id="sec-figure" style="--figh:{meta["height"]}px">{fig_html}{vid}</div>']
    for k, fn in enumerate(html_sections):
        sec_id, title, frag = fn(run, ep, d, s)
        body.append(f'<section class="block" id="sec-{_esc(sec_id)}"><h2>{_esc(title)}</h2>{frag}</section>')
        sections.append({"id": sec_id, "title": title})
    return _page(f"{config_label(run.manifest)} episode {name}", "".join(body), sections), errors


# ------------------------------------------------------------------ reduced page

_REDUCED_NOTE = ("<b>Reduced page.</b> This run recorded no per-step arm data (only video, "
                 "force and the outcome), so the 3D view, EE position and orientation, gripper "
                 "and gain panels are not drawn.")


def _find_video(run_dir: Path, num: int | None) -> str | None:
    vdir = run_dir / "videos"
    if num is None or not vdir.is_dir():
        return None
    hits = sorted(vdir.glob(f"*ep{num:03d}*.mp4")) or sorted(vdir.glob(f"*{num:03d}*.mp4"))
    return hits[0].relative_to(run_dir).as_posix() if hits else None


def _reduced_page(run: pd_.Run, name: str, num: int | None, out_dir: Path, others: list) -> str:
    import plotly.graph_objects as go

    row = run.jsonl.get(num) if num is not None else None
    head = header_html(run, name, {}, steps=None, fps=0.0, peak_force=None, has_sim=False,
                       sim_note=None, out_dir=out_dir, others=others)
    sections = [{"id": "header", "title": "Header"}]
    body = [head, f'<div class="note" id="sec-note">{_REDUCED_NOTE}</div>']
    video = _find_video(run.path, num)
    fig_html = ""
    if video:
        src = os.path.relpath(run.path / video, out_dir)
        body.append(f'<section class="block" id="sec-video"><h2>Video</h2>'
                    f'<video id="video-el" src="{_esc(src)}" controls muted style="max-width:100%"></video></section>')
        sections.append({"id": "video", "title": "Video"})
    key = None if num is None else f"ee_force_{num:03d}"
    if key and key in run.forces and len(run.forces[key]):
        f = np.linalg.norm(np.asarray(run.forces[key], dtype=np.float64).reshape(-1, 3), axis=1)
        t = run.forces.get(f"time_{num:03d}")
        if t is None or len(t) != len(f):
            rate = float(run.forces["control_freq"]) if "control_freq" in run.forces else 20.0
            t = np.arange(len(f)) / rate
        i = int(np.argmax(f))
        fig = go.Figure(go.Scatter(x=t, y=f, mode="lines", line=dict(color="firebrick"), name="|F|"))
        fig.update_layout(height=280, margin=dict(l=40, r=10, t=10, b=40), xaxis_title="s",
                          yaxis_title="N", shapes=[dict(type="line", xref="x", yref="paper",
                                                        x0=0, x1=0, y0=0, y1=1,
                                                        line=dict(color="red", width=1))])
        post = ("var gd=document.getElementById('force-fig'),v=document.getElementById('video-el');"
                "if(v){v.addEventListener('timeupdate',function(){Plotly.relayout(gd,"
                "{'shapes[0].x0':v.currentTime,'shapes[0].x1':v.currentTime});});}")
        fig_html = fig.to_html(full_html=False, include_plotlyjs=True, div_id="force-fig",
                               post_script=post)
        body.append(f'<section class="block" id="sec-force"><h2>EE force '
                    f'<span class="muted">peak {f[i]:.1f} N at {t[i]:.1f} s</span></h2>{fig_html}</section>')
        sections.append({"id": "force", "title": "EE force"})
    cells = [("result", (row or {}).get("verdict") or "-"), ("steps", (row or {}).get("steps", "-")),
             ("time", f"{row['wall_time_s']:.1f} s" if row and row.get("wall_time_s") else "-"),
             ("instruction", (row or {}).get("instruction") or (row or {}).get("task") or "-"),
             ("seed", (row or {}).get("seed", "-")), ("episode record", f"{pd_.JSONL} line {num}")]
    rows = "".join(f"<tr><td class='muted'>{k}</td><td>{_esc(v)}</td></tr>" for k, v in cells)
    body.append(f'<section class="block" id="sec-outcome"><h2>Outcome</h2><table class="kv">{rows}</table></section>')
    sections.append({"id": "outcome", "title": "Outcome"})
    return _page(f"{config_label(run.manifest)} episode {name}", "".join(body), sections)


# --------------------------------------------------------------------- entry point

def render_run_pages(run_dir, out_dir=None, episode=None, *, sim=None, extra_sections=(),
                     html_sections=()) -> list[Path]:
    """Write `episode_<name>.html` for each episode of the run into `out_dir` (default the
    run folder); returns the paths. `episode` selects one by name or number.

    A paired `sim_replay.hdf5` adds the overlay and writes `errors.json` beside the pages;
    `sim` names one kept elsewhere (the file or its folder).
    Raises ValueError for a run with nothing to draw or one that still needs `viz convert`.
    """
    run = pd_.load_run(run_dir, sim)
    out_dir = Path(out_dir) if out_dir else run.path
    out_dir.mkdir(parents=True, exist_ok=True)
    want = None if episode is None else str(episode)

    def selected(name, attrs=None):
        if want is None:
            return True
        num = pd_.episode_number(name, attrs)
        return want == name or (num is not None and want.isdigit() and int(want) == num)

    written, summaries = [], []
    if run.episodes:
        names = [e["name"] for e in run.episodes]
        for ep in run.episodes:
            if not selected(ep["name"], ep["attrs"]):
                continue
            page, errors = _full_page(run, ep, run.sims.get(ep["name"]), out_dir, names,
                                      extra_sections, html_sections)
            path = out_dir / episode_file_name(ep["name"])
            path.write_text(page)
            written.append(path)
            if errors is not None:
                summaries.append(errors)
                if "by_gain" in errors:
                    from sysid.multifast import add_to_path

                    add_to_path()
                    from utils.sysid.gains import format_gain_table

                    print(f"{ep['name']} error by gain tercile (sim {errors['sim_impedance_mode']}):")
                    print(format_gain_table(errors["by_gain"]))
        if summaries:
            print(f"errors -> {pd_.write_errors_json(out_dir / 'errors.json', summaries)}")
    else:
        if (run.path / "dataset").is_dir():
            raise ValueError(f"{run.path} has dataset/ but no {episode_files.MAIN_FILE}; "
                             f"run `python -m viz convert {run.path}` first")
        nums = sorted(set(run.jsonl) | {int(k.rsplit("_", 1)[1]) for k in run.forces
                                         if k.startswith("ee_force_")})
        if not nums:
            raise ValueError(f"{run.path} has no {episode_files.MAIN_FILE}, {pd_.JSONL} or "
                             f"{pd_.FORCES}: nothing to draw")
        names = [f"{n:03d}" for n in nums]
        for n, name in zip(nums, names):
            if not selected(name):
                continue
            path = out_dir / episode_file_name(name)
            path.write_text(_reduced_page(run, name, n, out_dir, names))
            written.append(path)
    if want is not None and not written:
        raise ValueError(f"no episode {want!r} in {run.path}")
    return written
