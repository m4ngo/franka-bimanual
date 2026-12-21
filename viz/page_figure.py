"""The episode page's figure: a 3D world-frame scene and stacked panels on ONE slider.

`build_episode_figure(d, ep, ...)` takes the arrays `viz.page_data` produced and returns a
plotly figure whose frames move the arm, the trails, the EE triad, the forecasts and a time
cursor in every panel together. Panels whose data is absent are not built at all (no empty
box). The sections the page offers are listed in `fig.layout.meta["sections"]`.

Extra panels (the sysid page adds its own) go in `extra_sections`: each is a `Panel`, or a
`(title, draw)` pair, and `draw(builder, row, col) -> note | None` draws time series with
`builder.line(...)`. Panels with other content (bars, tables) go in the page's HTML
sections instead (`viz.page.render_episode_page(..., html_sections=...)`).

plotly at import (the page layer imports this lazily).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial.transform import Rotation

from viz import geometry

C_SIM = "#8e44ad"
XYZ_COLORS = ("crimson", "seagreen", "steelblue")
ROW_PX = 300
MARGIN = dict(l=10, r=10, t=20, b=110)
COLUMN_WIDTHS = (0.40, 0.30, 0.30)
H_SPACING, V_SPACING = 0.05, 0.10
MAX_FRAMES = 400


@dataclass
class Panel:
    id: str
    title: str
    draw: Callable            # (builder, row, col) -> note or None
    secondary: bool = False   # the cell gets a second y axis


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "extra"


def _yrange(vals, pad=0.05):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (-1.0, 1.0)
    lo, hi = float(arr.min()), float(arr.max())
    span = max(hi - lo, 1e-3)
    return lo - span * pad, hi + span * pad


class Builder:
    """What a panel's `draw` sees: the arrays `d` (real) and `s` (sim or None), the time
    axis `ts`, and `line`."""

    def __init__(self, fig, d, s, ts, cells, secondary):
        self.fig, self.d, self.s, self.ts = fig, d, s, ts
        self.cells, self.secondary = cells, secondary
        self.ranges: dict = {}

    def legend_for(self, row, col) -> str:
        return f"legend{self.cells.index((row, col)) + 2}"

    def line(self, row, col, x, y, name, color="black", dash="solid", width=2,
             secondary=False, legend=True, **kw):
        y = np.asarray(y, dtype=np.float64)
        has_second = (row, col) in self.secondary
        if not (secondary and has_second):
            self.ranges.setdefault((row, col), []).append(y)
        self.fig.add_trace(
            go.Scatter(x=np.asarray(x), y=y, mode="lines", name=name,
                       line=dict(color=color, width=width, dash=dash),
                       legend=self.legend_for(row, col), showlegend=legend, **kw),
            row=row, col=col, secondary_y=secondary if has_second else None)


def _angle_deg(q_a, q_b):
    n = min(len(q_a), len(q_b))
    if not n:
        return np.zeros(0)
    return np.degrees((Rotation.from_quat(q_a[:n]) * Rotation.from_quat(q_b[:n]).inv()).magnitude())


# --------------------------------------------------------------- built-in panels

def _panel_position(b, row, col):
    d, s, ts = b.d, b.s, b.ts
    for i, (ax, c) in enumerate(zip("xyz", XYZ_COLORS)):
        b.line(row, col, ts[:len(d["trace"])], d["trace"][:, i], ax, c)
        if len(d["commanded"]):
            b.line(row, col, ts[:len(d["commanded"])], d["commanded"][:, i],
                   f"goal {ax}", c, dash="dot", width=1.5, legend=(i == 0))
        if s is not None and len(s["trace"]):
            n = min(len(ts), len(s["trace"]))
            b.line(row, col, ts[:n], s["trace"][:n, i], "sim", C_SIM, dash="dash", width=1.5,
                   legend=(i == 0))


def _panel_orientation(b, row, col):
    d, s, ts = b.d, b.s, b.ts
    real = _angle_deg(d["ee_quat"], d["commanded_quat"])
    b.line(row, col, ts[:len(real)], real, "real angle error", "royalblue")
    if s is not None:
        sim = _angle_deg(s["ee_quat"], s["commanded_quat"])
        if len(sim):
            b.line(row, col, ts[:len(sim)], sim, "sim", C_SIM, dash="dash", width=1.5)


def _panel_gripper(b, row, col):
    d, ts = b.d, b.ts
    if len(d["gripper"]):
        b.line(row, col, ts[:len(d["gripper"])], d["gripper"], "measured", "seagreen")
    if len(d["gripper_goal"]):
        g = d["gripper_goal"]
        b.line(row, col, ts[:len(g)], g, "command", "black", dash="dash", width=1.5)
        flips = np.where(np.diff((g > 0.5).astype(int)) != 0)[0] + 1
        if len(flips):
            b.fig.add_trace(go.Scatter(
                x=ts[flips], y=g[flips], mode="markers", name="gripper event",
                marker=dict(color="goldenrod", size=8, symbol="diamond"),
                legend=b.legend_for(row, col), showlegend=True), row=row, col=col)


def _panel_gains(b, row, col):
    d, s, ts = b.d, b.s, b.ts
    kp, kd = d["kp"], d["kd"]
    n = len(kp)
    b.line(row, col, ts[:n], kp[:, :3].mean(axis=1), "kp pos", "darkorange")
    b.line(row, col, ts[:n], kp[:, 3:].mean(axis=1), "kp ori", "goldenrod", width=1.5)
    b.line(row, col, ts[:n], kd[:, :3].mean(axis=1), "kd pos", "steelblue", dash="dash",
           secondary=True)
    b.line(row, col, ts[:n], kd[:, 3:].mean(axis=1), "kd ori", "slateblue", dash="dash",
           width=1.5, secondary=True)
    if s is not None and len(s["kp"]):
        m = min(len(s["kp"]), len(ts))
        b.line(row, col, ts[:m], s["kp"][:m, :3].mean(axis=1), "sim kp pos", C_SIM, dash="dot")


def _panel_force(b, row, col):
    d, ts = b.d, b.ts
    f = np.linalg.norm(d["force"], axis=1)
    t = d["force_t"] if len(d["force_t"]) else ts[:len(f)]
    b.line(row, col, t, f, "|F|", "firebrick")
    i = int(np.argmax(f))
    return f"peak {f[i]:.1f} N at {t[i]:.1f} s"


def _panel_error(b, row, col):
    d, s, ts = b.d, b.s, b.ts
    n = min(len(d["trace"]), len(s["trace"]))
    err_cm = np.linalg.norm(s["trace"][:n] - d["trace"][:n], axis=1) * 100.0
    b.line(row, col, ts[:n], err_cm, "EE position error (cm)", C_SIM, width=2.5)
    if len(d["ee_quat"]) >= n and len(s["ee_quat"]) >= n:
        b.line(row, col, ts[:n], _angle_deg(s["ee_quat"][:n], d["ee_quat"][:n]),
               "orientation error (deg)", "goldenrod", secondary=True)
    return f"mean {err_cm.mean():.1f} cm, max {err_cm.max():.1f} cm"


def standard_panels(d: dict, s: dict | None, T: int) -> list[Panel]:
    """The panels the data supports, in the mockup's order."""
    panels = []
    if T:
        panels.append(Panel("position", "EE position: real vs sim" if s is not None
                            else "EE position vs goal", _panel_position))
        if len(d["ee_quat"]) == T and len(d["commanded_quat"]) == T:
            panels.append(Panel("orientation", "EE orientation error vs goal" if s is not None
                                else "EE orientation vs goal", _panel_orientation))
    if len(d["gripper"]) == T and T or len(d["gripper_goal"]) == T and T:
        panels.append(Panel("gripper", "Gripper", _panel_gripper))
    kp, kd = d["kp"], d["kd"]
    if T and len(kp) == T and len(kd) == T and (np.ptp(kp, axis=0).max() > 1e-9
                                                or np.ptp(kd, axis=0).max() > 1e-9):
        panels.append(Panel("gains", "Gains kp / kd", _panel_gains, secondary=True))
    if len(d["force"]):
        panels.append(Panel("force", "EE force", _panel_force))
    if s is not None and T and len(s["trace"]):
        panels.append(Panel("error", "Sim vs real: per-step error", _panel_error, secondary=True))
    return panels


# ------------------------------------------------------------------------ scene

def _skeletons(arm, qpos):
    return [geometry.to_world_real(geometry.skeleton_points(q), arm) for q in qpos]


def _plane(x_range, y_range, z, color, name, opacity=0.2):
    return go.Surface(x=np.asarray(x_range, dtype=np.float64), y=np.asarray(y_range, dtype=np.float64),
                      z=np.full((2, 2), float(z)), colorscale=[[0.0, color], [1.0, color]],
                      showscale=False, opacity=opacity, name=name, showlegend=True,
                      hoverinfo="skip")


def _sphere(centre, radius, color, name, opacity=0.14, n=20):
    u, v = np.linspace(0.0, 2.0 * np.pi, n), np.linspace(0.0, np.pi, n)
    return go.Surface(
        x=centre[0] + radius * np.outer(np.cos(u), np.sin(v)),
        y=centre[1] + radius * np.outer(np.sin(u), np.sin(v)),
        z=centre[2] + radius * np.outer(np.ones_like(u), np.cos(v)),
        colorscale=[[0.0, color], [1.0, color]], showscale=False, opacity=opacity,
        name=name, showlegend=True, hoverinfo="skip")


def _reach_context(arm, has_curve):
    """(floor z, keep-out sphere, success radius) for a reach episode; the table brake
    plane alone otherwise. Missing config just drops the item."""
    import franka_config as fc

    floor = keep = succ = None
    try:
        if has_curve:
            from viz.page_data import reach_geometry

            rg = reach_geometry()

            floor, keep = rg.safety_z_floor_world(arm), rg.keep_out_sphere(arm)
            succ = float(fc.section("reach")["task"]["success_threshold_m"])
        else:
            floor = float(fc.worktable_height_m())
    except Exception:
        pass
    return floor, keep, succ


def build_episode_figure(d: dict, ep: dict, s: dict | None = None, sim: dict | None = None, *,
                         arm: str = "left", fps: float | None = None, frame_stride: int | None = None,
                         has_video: bool = False, extra_sections=()) -> go.Figure:
    """One episode as an animated figure, sim drawn over real when `s` is given.

    `d` / `s` are `page_data.episode_arrays` / `sim_arrays` results. Time alignment is
    index for index, truncated to the shorter side; nothing is warped.
    """
    from viz.page_data import apply_start

    fps = float(fps or d.get("fps") or 20.0)
    d, s, _ = apply_start(d, s)
    trace, cmd, quat, qpos = d["trace"], d["commanded"], d["ee_quat"], d["qpos"]
    T = len(trace)
    ts = np.arange(T, dtype=np.float64) / fps
    goal, wp = d["goal"], d["waypoints"]
    has_curve = goal is not None
    skels = _skeletons(arm, qpos) if len(qpos) == T and T else []
    poses = np.hstack([trace, quat]) if len(quat) == T and T else np.zeros((0, 7))
    sim_trace = s["trace"] if s else np.zeros((0, 3))
    sim_skels = _skeletons(arm, s["qpos"]) if s is not None and len(s["qpos"]) else []
    sim_poses = (np.hstack([sim_trace, s["ee_quat"]])
                 if s is not None and len(s["ee_quat"]) == len(sim_trace) and len(sim_trace)
                 else np.zeros((0, 7)))
    chunks = d["chunk_total"] if len(d["chunk_total"]) == T and d["chunk_total"].size else None
    chunks_base = d["chunk_base"] if len(d["chunk_base"]) == T and d["chunk_base"].size else None
    floor, keep, succ = _reach_context(arm, has_curve)

    pts = ([wp, goal[None, :]] if has_curve else []) + [a for a in (trace, cmd, sim_trace) if len(a)]
    pts += skels + sim_skels
    if keep is not None:
        pts.append(np.array([keep[0] - keep[1], keep[0] + keep[1]]))
    all_xyz = np.concatenate(pts, axis=0) if pts else np.zeros((1, 3))
    mn, mx = all_xyz.min(0), all_xyz.max(0)
    if floor is not None:
        mn[2] = min(mn[2], floor)
    pad = float(max((mx - mn).max() * 0.05, 0.01))
    mn, mx = mn - pad, mx + pad
    ext = mx - mn
    ext_max = float(ext.max()) or 1.0

    panels = standard_panels(d, s, T)
    for extra in extra_sections:
        panels.append(extra if isinstance(extra, Panel)
                      else Panel(_slug(extra[0]), extra[0], extra[1]))
    P = len(panels)
    R = max(1, -(-P // 2))
    if has_video:
        R = max(R, 2)
    height = ROW_PX * R + MARGIN["t"] + MARGIN["b"]
    cells = [(1 + k // 2, 2 + k % 2) for k in range(P)]
    spans = R - 1 if has_video else R
    specs = [[{"type": "scene", "rowspan": spans} if r == 1 else None,
              {"type": "xy"}, {"type": "xy"}] for r in range(1, R + 1)]
    secondary = {cell for cell, p in zip(cells, panels) if p.secondary}
    for r in range(R):
        for c in (1, 2):
            if (r + 1, c + 1) in secondary:
                specs[r][c] = {"type": "xy", "secondary_y": True}
    fig = make_subplots(rows=R, cols=3, specs=specs, column_widths=list(COLUMN_WIDTHS),
                        horizontal_spacing=H_SPACING, vertical_spacing=V_SPACING)

    def add3d(tr):
        fig.add_trace(tr, row=1, col=1)

    # static scene
    if has_curve:
        add3d(go.Scatter3d(x=wp[:, 0], y=wp[:, 1], z=wp[:, 2], mode="lines",
                           line=dict(color="mediumvioletred", width=3), name="commanded curve"))
        add3d(go.Scatter3d(x=[goal[0]], y=[goal[1]], z=[goal[2]], mode="markers",
                           marker=dict(size=6, color="mediumvioletred", symbol="x"), name="goal"))
        if succ:
            add3d(_sphere(goal, succ, "mediumvioletred", f"success radius {succ*1000:.0f} mm"))
        if keep is not None:
            add3d(_sphere(keep[0], keep[1], "firebrick", f"keep-out r={keep[1]:.3f} m", 0.10))
    if floor is not None:
        add3d(_plane((mn[0], mx[0]), (mn[1], mx[1]), floor, "slategray", f"floor z={floor:.3f}"))
    for arr, color, dash, name in ((trace, "royalblue", "solid", "EE path (full)"),
                                   (cmd, "darkorange", "dot", "goal path (full)"),
                                   (sim_trace, C_SIM, "dash", "sim EE (full)")):
        if len(arr):
            add3d(go.Scatter3d(x=arr[:, 0], y=arr[:, 1], z=arr[:, 2], mode="lines", opacity=0.25,
                               line=dict(color=color, width=2, dash=dash), name=name,
                               showlegend=False))

    b = Builder(fig, d, s, ts, cells, secondary)
    notes = {}
    for (row, col), p in zip(cells, panels):
        notes[p.id] = p.draw(b, row, col)

    # animated traces
    anim: list[int] = []

    def add_anim(tr, row=1, col=1, **kw):
        fig.add_trace(tr, row=row, col=col, **kw)
        anim.append(len(fig.data) - 1)

    def skeleton(i, arr, color, width, size, name):
        p = arr[min(i, len(arr) - 1)]
        return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines+markers",
                            line=dict(color=color, width=width), marker=dict(size=size, color=color),
                            name=name)

    def trail(arr, i, color, dash, name, width=4):
        p = arr[:min(i, len(arr) - 1) + 1]
        return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines",
                            line=dict(color=color, width=width, dash=dash), name=name)

    def forecast(arr, i, color, dash, name):
        p = arr[i]
        return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines",
                            line=dict(color=color, width=3, dash=dash), name=name)

    def anim_data(i):
        out = []
        if skels:
            out.append(skeleton(i, skels, "dimgray", 6, 4, "arm"))
        out.append(trail(trace, i, "royalblue", "solid", "EE path so far"))
        if len(cmd):
            out.append(trail(cmd, i, "darkorange", "dot", "goal path"))
        if len(poses):
            out.extend(geometry.pose_axes_traces(poses[i:i + 1], "EE frame", legendgroup="EE frame"))
        if chunks_base is not None:
            out.append(forecast(chunks_base, i, "#2a9d8f", "dot", "base forecast"))
        if chunks is not None:
            out.append(forecast(chunks, i, "#e76f51", "solid", "total forecast"))
        if s is not None:
            if sim_skels:
                out.append(skeleton(i, sim_skels, "#b39ddb", 4, 3, "sim arm"))
            if len(sim_trace):
                out.append(trail(sim_trace, i, C_SIM, "dash", "sim EE"))
            if len(sim_poses):
                j = min(i, len(sim_poses) - 1)
                out.extend(geometry.pose_axes_traces(
                    sim_poses[j:j + 1], "sim EE frame", colors=geometry.SIM_AXIS_COLORS,
                    width=4, legendgroup="sim EE frame"))
        return out

    stride = frame_stride or max(1, -(-T // MAX_FRAMES))
    indices = list(range(0, T, stride))
    cursor_yr = {}
    if indices:
        for tr in anim_data(indices[0]):
            add_anim(tr)
        for cell in cells:
            cursor_yr[cell] = _yrange(np.concatenate(b.ranges[cell] + [np.zeros(1)])
                                      if b.ranges.get(cell) else [-1, 1])

        def cursor(t, lo, hi):
            return go.Scatter(x=[t, t], y=[lo, hi], mode="lines", showlegend=False,
                              line=dict(color="red", width=1), hoverinfo="skip")

        for cell in cells:
            kw = dict(secondary_y=False) if cell in secondary else {}
            add_anim(cursor(0.0, *cursor_yr[cell]), row=cell[0], col=cell[1], **kw)
        fig.frames = [
            go.Frame(data=anim_data(i) + [cursor(float(ts[i]), *cursor_yr[c]) for c in cells],
                     traces=anim, name=str(fi))
            for fi, i in enumerate(indices)]

    # layout
    fig.update_layout(
        height=height, margin=MARGIN, showlegend=True,
        legend=dict(x=0.0, y=1.0, bgcolor="rgba(255,255,255,0.7)", font=dict(size=9)),
        scene=dict(
            xaxis=dict(range=[mn[0], mx[0]], autorange=False, title="x (m)"),
            yaxis=dict(range=[mn[1], mx[1]], autorange=False, title="y (m)"),
            zaxis=dict(range=[mn[2], mx[2]], autorange=False, title="z (m)"),
            aspectmode="manual",
            aspectratio=dict(x=float(ext[0] / ext_max), y=float(ext[1] / ext_max),
                             z=float(ext[2] / ext_max))))
    if indices:
        ms = int(round(1000.0 / max(fps, 1.0)) * stride)
        fig.update_layout(
            updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=0.0, xanchor="left",
                              yanchor="top", pad=dict(t=50),
                              buttons=[dict(label="play", method="animate", args=[None, dict(
                                  frame=dict(duration=ms, redraw=True), fromcurrent=True,
                                  transition=dict(duration=0))]),
                                       dict(label="pause", method="animate", args=[[None], dict(
                                           frame=dict(duration=0, redraw=False), mode="immediate")])])],
            sliders=[dict(active=0, x=0.12, len=0.88, pad=dict(t=50),
                          currentvalue=dict(prefix="step: "),
                          steps=[dict(method="animate", label=str(i), args=[[str(fi)], dict(
                              mode="immediate", frame=dict(duration=0, redraw=True),
                              transition=dict(duration=0))]) for fi, i in enumerate(indices)])])
    for k, ((row, col), p) in enumerate(zip(cells, panels)):
        sub = fig.get_subplot(row, col)
        xd, yd = sub.xaxis.domain, sub.yaxis.domain
        fig.update_xaxes(title_text="s", row=row, col=col, range=[0.0, float(ts[-1]) + 0.05])
        fig.layout[f"legend{k + 2}"] = dict(x=xd[0], y=yd[1], xanchor="left", yanchor="top",
                                            orientation="h", bgcolor="rgba(255,255,255,0.6)",
                                            font=dict(size=9))
        text = f"<b>{p.title}</b>" + (f"  <span style='color:#5b6570'>{notes[p.id]}</span>"
                                     if notes.get(p.id) else "")
        fig.add_annotation(text=text, x=xd[0], y=yd[1], xref="paper", yref="paper",
                           xanchor="left", yanchor="bottom", showarrow=False, yshift=4,
                           font=dict(size=12))
    scene = fig.get_subplot(1, 1)
    sx, sy = scene.domain.x, scene.domain.y
    fig.add_annotation(text="<b>3D view: arm, EE path, goal</b>", x=sx[0], y=sy[1], xref="paper",
                       yref="paper", xanchor="left", yanchor="bottom", showarrow=False, yshift=4,
                       font=dict(size=12))
    fig.add_annotation(text="always", x=sx[1], y=sy[1], xref="paper", yref="paper",
                       xanchor="right", yanchor="bottom", showarrow=False, yshift=4,
                       font=dict(size=10, color="#5b6570"))
    video_box = None
    if has_video:
        cw = np.array(COLUMN_WIDTHS) / sum(COLUMN_WIDTHS) * (1 - H_SPACING * 2)
        rh = (1 - V_SPACING * (R - 1)) / R
        video_box = {"left": 0.0, "width": float(cw[0]), "bottom": 0.0, "height": float(rh)}
    warnings, notes = [], []
    transport = sim["attrs"].get("goal_transport_max_m") if sim is not None else None
    if transport is not None and transport > 1e-9:
        # Sim modified the command it was handed; every sim-vs-real number is meaningless.
        warnings.append(f"REPLAY NOT FAITHFUL: goal transport {transport:.2e} m")
    if s is not None and d.get("timing_shifted"):
        notes.append("real trace was read right after each send (one step stale); "
                     "shifted one step to align with sim")
    fig.layout.meta = {
        "warnings": warnings, "notes": notes, "fps": fps, "stride": stride, "steps": T, "height": height, "margin": MARGIN,
        "video_box": video_box,
        "sections": ([{"id": "3d", "title": "3D view: arm, EE path, goal"}]
                     + ([{"id": "video", "title": "Camera frame"}] if has_video else [])
                     + [{"id": p.id, "title": p.title} for p in panels]),
    }
    return fig
