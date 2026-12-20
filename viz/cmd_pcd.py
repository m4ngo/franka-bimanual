"""Policy-input point clouds: the npz dump run_residual.py writes, and the HTML that overlays dumps.

Each npz (`<episode>_policy_pcd.npz`) holds the exact per-inference clouds the residual
network received. Overlaying dumps from different rollouts (e.g. real vs sim) makes
distribution gaps visible directly in the network's input space.

    python -m viz pcd real.npz sim.npz --labels real sim -o compare.html
    python -m viz pcd episode_policy_pcd.npz          # single rollout

`save_policy_pcd_npz` and `save_policy_pcd_html` are importable by callers (run_residual.py).
plotly is imported inside the functions that draw, so `--help` needs numpy only.
"""

from __future__ import annotations

import os
import sys

import numpy as np


def save_policy_pcd_npz(
    events: list[dict],
    path: str,
    center_on_eef: bool = False,
    fps: float = 20.0,
) -> None:
    """Save per-inference network-input clouds for offline comparison plotting.

    Companion to `python -m viz pcd`, which overlays any number of these dumps
    (e.g. real vs sim rollouts) in one animated HTML.

    Args:
        events:        recorder.policy_pcd_events — list of {"step", "pcd"}.
        path:          output .npz path.
        center_on_eef: whether the clouds are EE-centered (from the checkpoint).
        fps:           control-loop fps, stored for animation timing.
    """
    if not events:
        return
    np.savez_compressed(
        path,
        pcds=np.stack([ev["pcd"][:, :3] for ev in events]).astype(np.float32),
        steps=np.array([ev["step"] for ev in events], dtype=np.int64),
        center_on_eef=np.bool_(center_on_eef),
        fps=np.float64(fps),
    )


_SERIES_COLORS = ("dimgray", "crimson", "royalblue", "darkorange", "seagreen", "purple")


def save_policy_pcd_html(
    series: list[tuple[str, list[dict]]],
    path: str,
    title: str = "Network-input point cloud",
    frame_stride: int = 1,
    fps: float = 20.0,
) -> None:
    """Write an animated Plotly HTML overlaying network-input clouds per series.

    One frame per inference event. Each series (e.g. a real rollout and a sim
    rollout) gets a flat color; a series shorter than the longest one holds its
    last cloud for the remaining frames.

    Args:
        series:       list of (label, events) where events is a list of
                      {"step", "pcd"} dicts as recorded by record_policy_pcd.
        path:         output HTML path.
        title:        figure title.
        frame_stride: animate every Nth inference event.
        fps:          control-loop fps; sets frame duration via the chunk period.
    """
    import plotly.graph_objects as go

    stride = max(1, int(frame_stride))
    series = [(label, events[::stride]) for label, events in series if events]
    if not series:
        return
    n_frames = max(len(events) for _, events in series)
    # Slider labels come from the longest series' step indices.
    label_events = max(series, key=lambda s: len(s[1]))[1]

    # Shared cubic axis range across all frames so the animation doesn't rescale.
    all_pts = np.concatenate(
        [ev["pcd"][:, :3] for _, events in series for ev in events], axis=0
    )
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    center = (lo + hi) / 2.0
    half = max(float((hi - lo).max()) / 2.0, 0.05) * 1.05
    x_range = [float(center[0] - half), float(center[0] + half)]
    y_range = [float(center[1] - half), float(center[1] + half)]
    z_range = [float(center[2] - half), float(center[2] + half)]

    def _series_trace(s_idx: int, label: str, pts: np.ndarray) -> "go.Scatter3d":
        return go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers",
            marker=dict(size=4, color=_SERIES_COLORS[s_idx % len(_SERIES_COLORS)], opacity=0.55),
            name=label,
        )

    def _frame_data(i: int) -> list:
        # Hold the last cloud when a series has fewer events than the longest.
        return [
            _series_trace(s, label, events[min(i, len(events) - 1)]["pcd"])
            for s, (label, events) in enumerate(series)
        ]

    # Traces 0..M-1: animated clouds. Trace M: static origin marker — the EE
    # position for center_on_eef checkpoints, the world origin otherwise.
    fig = go.Figure(
        data=[
            *_frame_data(0),
            go.Scatter3d(
                x=[0.0], y=[0.0], z=[0.0], mode="markers",
                marker=dict(size=8, color="gold", symbol="diamond"),
                name="origin / EE",
            ),
        ],
        frames=[
            go.Frame(data=_frame_data(i), traces=list(range(len(series))), name=str(i))
            for i in range(n_frames)
        ],
    )

    # Real time between inference events (one chunk = _CHUNK_EXEC steps).
    frame_duration_ms = int(1000.0 * 5 * frame_stride / max(fps, 1e-6))
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(range=x_range, autorange=False, title="x (m)"),
            yaxis=dict(range=y_range, autorange=False, title="y (m)"),
            zaxis=dict(range=z_range, autorange=False, title="z (m)"),
            aspectmode="cube",
        ),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.0, y=0.0, xanchor="left", yanchor="top",
            buttons=[
                dict(
                    label="Play",
                    method="animate",
                    args=[None, dict(
                        frame=dict(duration=frame_duration_ms, redraw=True),
                        fromcurrent=True,
                        transition=dict(duration=0),
                    )],
                ),
                dict(
                    label="Pause",
                    method="animate",
                    args=[[None], dict(
                        frame=dict(duration=0, redraw=False),
                        mode="immediate",
                    )],
                ),
            ],
        )],
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="step: "),
            pad=dict(t=40),
            steps=[dict(
                method="animate",
                args=[[str(i)], dict(
                    mode="immediate",
                    frame=dict(duration=0, redraw=True),
                    transition=dict(duration=0),
                )],
                label=str(label_events[min(i, len(label_events) - 1)]["step"]),
            ) for i in range(n_frames)],
        )],
    )

    fig.write_html(path, include_plotlyjs="cdn")


def _load_events(path: str) -> tuple[list[dict], bool, float]:
    data = np.load(path)
    events = [
        {"step": int(step), "pcd": pcd}
        for step, pcd in zip(data["steps"], data["pcds"])
    ]
    return events, bool(data["center_on_eef"]), float(data["fps"])


def add_arguments(parser) -> None:
    parser.add_argument("npz", nargs="+", help="policy_pcd npz dump(s) from run_residual.py")
    parser.add_argument("--labels", nargs="*", default=None,
                        help="One label per npz (default: file basenames)")
    parser.add_argument("-o", "--output", default="policy_pcd_compare.html",
                        help="Output HTML path")
    parser.add_argument("--stride", type=int, default=1,
                        help="Animate every Nth inference event")


def run(args) -> int:
    labels = args.labels or [os.path.splitext(os.path.basename(f))[0] for f in args.npz]
    if len(labels) != len(args.npz):
        print(f"error: got {len(labels)} labels for {len(args.npz)} npz files", file=sys.stderr)
        return 2

    series: list[tuple[str, list[dict]]] = []
    centered_flags: list[bool] = []
    fps = 20.0
    for label, path in zip(labels, args.npz):
        events, centered, fps = _load_events(path)
        series.append((label, events))
        centered_flags.append(centered)
        print(f"{label}: {len(events)} inference events from {path}"
              f" ({'EE-centered' if centered else 'world frame'})")

    if len(set(centered_flags)) > 1:
        print("WARNING: mixing EE-centered and world-frame dumps - "
              "clouds are in different frames and will not align")

    frame = "EE-centered" if centered_flags[0] else "world frame"
    save_policy_pcd_html(
        series, args.output,
        title=f"network input ({frame}) - {' vs '.join(labels)}",
        frame_stride=args.stride, fps=fps,
    )
    print(f"wrote {args.output}")
    return 0
