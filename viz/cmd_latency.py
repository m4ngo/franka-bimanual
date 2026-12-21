"""Policy latency page: per-chunk inference timing and how far the arm moved meanwhile.

run_residual.py calls `save_latency_html(recorder.latency_events, path, title)` with
`--viz-latency-debug`. The same page can be rebuilt from a saved list of those events:

    python -m viz latency events.json -o latency.html [--title "inference latency"]

The input is a JSON list of event dicts (or a JSONL file, one event per line). Each event
has `step` and any of `base_ms`, `residual_ms`, `obs_to_send_ms`, `drift_mm`,
`backtrack_mm`; other keys are ignored.

plotly is imported inside `save_latency_html`, so `--help` needs numpy only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from viz import theme


def save_latency_html(events: list[dict], path: str, title: str = "inference latency") -> None:
    """Per-chunk timing and how far the arm moved while the chunk was inferred."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if not events:
        return
    steps = [e["step"] for e in events]
    col = lambda k: [e.get(k) for e in events]
    theme.use_plotly()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("inference time per chunk (ms)",
                                        "arm motion during inference (mm)"))
    fig.add_trace(go.Bar(x=steps, y=col("base_ms"), name="base", marker_color=theme.BASE), row=1, col=1)
    fig.add_trace(go.Bar(x=steps, y=col("residual_ms"), name="residual", marker_color=theme.RESIDUAL), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=col("obs_to_send_ms"), mode="lines+markers",
                             name="observation -> first goal sent", line_color=theme.INK), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=col("drift_mm"), mode="lines+markers",
                             name="drift: observation -> first send", line_color=theme.MAGENTA), row=2, col=1)
    fig.add_trace(go.Scatter(x=steps, y=col("backtrack_mm"), mode="lines+markers",
                             name="backtrack: first goal behind the arm", line_color=theme.YELLOW), row=2, col=1)
    fig.update_layout(barmode="stack", title=title)
    fig.update_xaxes(title_text="step", row=2, col=1)
    fig.write_html(path, include_plotlyjs=True)


def load_events(path: Path) -> list[dict]:
    """Events from a JSON list or a JSONL file."""
    text = Path(path).read_text().strip()
    if not text:
        return []
    if text.startswith("["):
        return list(json.loads(text))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def add_arguments(parser) -> None:
    parser.add_argument("events", type=Path, help="JSON list (or JSONL) of latency events")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="HTML to write (default: <events>_latency.html beside the input)")
    parser.add_argument("--title", default="inference latency", help="figure title")


def run(args) -> int:
    if not args.events.is_file():
        print(f"error: {args.events} not found", file=sys.stderr)
        return 2
    events = load_events(args.events)
    if not events:
        print(f"error: {args.events} holds no events", file=sys.stderr)
        return 2
    out = args.output or args.events.with_name(args.events.stem + "_latency.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_latency_html(events, str(out), title=args.title)
    print(f"wrote {out} ({len(events)} events)")
    return 0
