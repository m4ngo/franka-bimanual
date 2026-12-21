"""The summary sheet's charts as PNGs, sized to drop into a slide or a Slack post.

`write` makes, beside `summary.html`:

    summary.png              one 16:9 image: success rate, time, successes per minute, force
    summary_<number>.png     one 16:9 image per chart, larger text
    summary-<sweep>*.png     the same for a sweep the sheet charts on its own

The numbers, order and colours are the sheet's (`viz.summary_charts`, `viz.theme`).
matplotlib is imported inside the functions, so the sheet still builds without it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from viz import summary as S
from viz import summary_charts as C
from viz import theme

DPI, WIDE, HIGH = 160, 12.0, 6.75          # 1920 x 1080
MAX_BARS = 12                              # past this many bars a panel, the image grows taller


@dataclass
class Chart:
    key: str
    title: str
    note: str
    values: list
    labels: list[str]                      # the text at the end of each bar
    best: set
    dots: list = field(default_factory=list)
    top: float | None = None


def charts_of(bars: list[C.Bar]) -> list[Chart]:
    """The charts these bars have numbers for, in the sheet's order."""
    es = [e for _, _, e in bars]
    out = []

    def add(key, title, note, values, text, pick, dots=(), top=None):
        if any(v is not None for v in values):
            labels = ["n/a" if v is None else text(v, e) for v, e in zip(values, es)]
            out.append(Chart(key, title, note, values, labels, C._best(bars, values, pick), list(dots), top))

    add("success", "Success rate", "higher is better", [e.rate for e in es],
        lambda v, e: f"{S._pct(v)}  ({e.successes}/{e.episodes})", max, top=1.0)
    add("time", "Completion time", "successful episodes, lower is better", [e.mean_s for e in es],
        lambda v, e: f"{v:.1f} s", min, [e.success_times for e in es])
    add("throughput", "Successes per minute", "higher is better", [e.successes_per_min for e in es],
        lambda v, e: f"{v:.2f}", max)
    add("force", "Peak contact force", "lower is gentler", [e.peak_force_n for e in es],
        lambda v, e: f"{v:.1f} N", min, [e.episode_peaks for e in es])
    return out


def _positions(bars: list[C.Bar]) -> list[float]:
    """y of each bar, 1 apart within a method and with a gap between methods."""
    ys, y, last = [], 0.0, None
    for label, _, _ in bars:
        y += 0.0 if last is None else 1.0 if label == last else 1.5
        ys.append(y)
        last = label
    return ys


def _draw(ax, chart: Chart, bars: list[C.Bar], size: float) -> None:
    ys = _positions(bars)
    seen = [v for v in chart.values if v is not None] + [d for ds in chart.dots for d in ds]
    top = chart.top or C.nice_max(max(seen))
    ax.barh(ys, [v or 0 for v in chart.values], height=0.82, color=[theme.DOMAIN[d] for _, d, _ in bars])
    for i, (y, (_, _, e)) in enumerate(zip(ys, bars)):
        if chart.key == "success" and e.rate is not None:
            lo, hi = C.wilson(e.successes, e.episodes)
            ax.errorbar([e.rate], [y], xerr=[[max(0, e.rate - lo)], [max(0, hi - e.rate)]], color=theme.INK,
                        elinewidth=1.2, capsize=size * 0.25, capthick=1.2)
        if chart.dots and chart.dots[i]:
            ax.scatter(chart.dots[i], [y] * len(chart.dots[i]), s=size * 1.1, color=theme.INK, alpha=0.55,
                       edgecolor=theme.SURFACE, linewidth=0.4, zorder=3)
        ax.text(1.02, y, chart.labels[i], transform=ax.get_yaxis_transform(), va="center", fontsize=size,
                fontweight="bold" if i in chart.best else "normal",
                color=theme.MUTED if chart.values[i] is None else theme.INK)
    rows: dict[str, list[float]] = {}
    for y, (label, _, _) in zip(ys, bars):
        rows.setdefault(label, []).append(y)
    names = [n if len(n) <= 24 else n[:23] + "…" for n in rows]
    ax.set_yticks([sum(v) / len(v) for v in rows.values()], names, fontsize=size, color=theme.INK)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=size * 0.8, length=0)
    ax.set_xlim(0, top)
    ax.set_xticks([0, top / 2, top])
    unit = {"success": "", "time": " s", "throughput": "", "force": " N"}[chart.key]
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%" if chart.key == "success" else f"{v:g}{unit}")
    ax.set_ylim(ys[-1] + 0.7, -0.7)
    ax.grid(True, axis="x")
    ax.spines["bottom"].set_visible(False)
    ax.set_title(chart.title, loc="left", fontsize=size * 1.25, fontweight="bold", pad=size * 1.75)
    ax.text(0, 1, chart.note, transform=ax.transAxes, fontsize=size * 0.85, color=theme.MUTED,
            va="bottom", ha="left")


def _figure(path: Path, title: str, charts: list[Chart], bars: list[C.Bar], size: float) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cols = min(2, len(charts))
    rows = -(-len(charts) // cols)
    high = HIGH * max(1.0, len(bars) / MAX_BARS)
    fig, axes = plt.subplots(rows, cols, figsize=(WIDE, high), dpi=DPI, squeeze=False, layout="constrained")
    fig.get_layout_engine().set(rect=(0.015, 0.05 * HIGH / high, 0.97, 1 - 0.155 * HIGH / high),
                                hspace=0.04, wspace=0.06)
    for ax, chart in zip(axes.flat, charts):
        _draw(ax, chart, bars, size)
    for ax in list(axes.flat)[len(charts):]:
        ax.axis("off")
    if len(title) > 70:
        title = title[:69] + "…"
    fig.text(0.02, 1 - 0.03 * HIGH / high, title, fontsize=20, fontweight="bold", va="top")
    domains = [d for d in S.DOMAINS if any(d == b[1] for b in bars)]
    fig.legend(handles=[Patch(color=theme.DOMAIN[d], label=d) for d in domains], loc="upper right",
               bbox_to_anchor=(0.985, 1 - 0.015 * HIGH / high), ncols=len(domains), frameon=False, fontsize=14)
    notes = []
    if any(c.key == "success" for c in charts):
        notes.append("black lines: 95% interval")
    if any(any(c.dots) for c in charts):
        notes.append("dots: single episodes")
    if any(c.key == "throughput" for c in charts):
        notes.append("per minute of episode time, failures included, resets not")
    if any(c.best for c in charts):
        notes.append("bold: best")
    fig.text(0.02, 0.018 * HIGH / high, "   ·   ".join(notes), fontsize=10.5, color=theme.MUTED, va="bottom")
    fig.savefig(path)
    plt.close(fig)
    return path


def write(out: Path, title: str, groups: list[tuple[str | None, list[C.Bar]]]) -> list[Path]:
    """Write every image into `out`; `groups` is `summary_html.chart_groups`. Returns the
    paths, each group's combined image first."""
    theme.use_matplotlib()
    made = []
    for sweep, bars in groups:
        stem = "summary" if sweep is None else f"summary-{re.sub(r'[^A-Za-z0-9._-]+', '_', sweep)}"
        head = title if sweep is None else f"Sweep: {sweep}"
        charts = charts_of(bars)
        if not charts:
            continue
        made.append(_figure(out / f"{stem}.png", head, charts, bars, 10.5 if len(charts) > 2 else 14))
        if len(charts) > 1:
            made += [_figure(out / f"{stem}_{c.key}.png", head, [c], bars, 17) for c in charts]
    return made
