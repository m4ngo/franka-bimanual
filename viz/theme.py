"""Every colour and font a visualisation uses. No other file may spell one out:
`tests/viz_tests/test_theme.py` fails on a colour literal anywhere else.

These colours are reserved: each means one thing on every page, sheet and image.

    SIM blue, REAL orange           where a run or a trace comes from
    BASE aqua, RESIDUAL violet      the base policy alone, and with the ZAP residual
    OUTCOME                         how an episode ended
    AXES red, green, blue           x, y, z
    INK                             commands and goal paths (dotted or dashed); TARGET, the
                                    planned curve and end goal they are drawn beside
    SERIES                          everything else: episodes, gains, forces, errors.
                                    None of them is a reserved colour

plotly and matplotlib are imported inside the functions that need them.
"""

from __future__ import annotations

INK, MUTED = "#1d2125", "#5b6570"                  # text; captions and tick labels
GRID, LINE, AXIS = "#e6e9ec", "#c4cbd2", "#8a96a3"  # gridlines; borders; axis lines
SURFACE, PANEL = "#ffffff", "#f4f6f8"              # page and plots; table heads and notes
LINK, HIGHLIGHT = "#1a5fb4", "#e3eefc"             # links; the chosen row of a table
CLEAR = "rgba(0,0,0,0)"
VEIL = "rgba(255,255,255,0.7)"                     # legend background over a plot

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
RED, GREEN = "#ec4647", "#008a17"
YELLOW, PLUM, OLIVE, PINK, BROWN = "#f2a600", "#a03a7c", "#7f9a1a", "#ee7fac", "#a9601a"
SERIES = (YELLOW, PLUM, OLIVE, PINK, BROWN)
SLATE = "#5f7d95"                                  # bars and boxes of a single series
SLATE_FILL = "rgba(95,125,149,0.15)"
RAMP = ("#dfe6ec", "#bccad6", "#96abbc", "#7490a6", "#56728a", "#3b5468", "#223444")   # magnitude
BLUE_LIGHT = "#84b9f3"

SIM, REAL, SIM_LIGHT = BLUE, ORANGE, BLUE_LIGHT
DOMAIN = {"sim": SIM, "real": REAL, "unknown": SLATE}
BASE, RESIDUAL, DEMOS = AQUA, VIOLET, AXIS
METHOD = {"diffusion": BASE, "bspline": YELLOW, "sail": PINK}
TARGET, FORCE, MOMENT, ERROR = PINK, BROWN, OLIVE, PLUM

GOOD, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"
OUTCOME = {"success": GOOD, "failure": BAD, "timeout": WARN, "aborted": AXIS, "other": LINE}

AXES = (RED, GREEN, BLUE)
AXES_LIGHT = ("#f59a9a", "#7cc487", BLUE_LIGHT)    # a second triad beside the first

FONT = "-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
MONO = "ui-monospace,Menlo,Consolas,monospace"

# The colours as CSS variables; every page's style starts with this.
ROOT_CSS = (":root{" + "".join(f"--{k}:{v};" for k, v in {
    "ink": INK, "muted": MUTED, "grid": GRID, "line": LINE, "axis": AXIS, "surface": SURFACE,
    "panel": PANEL, "link": LINK, "highlight": HIGHLIGHT, "sim": SIM, "real": REAL, "force": FORCE,
    "moment": MOMENT, "slate": SLATE, "slate-fill": SLATE_FILL, "good": GOOD, "warn": WARN, "bad": BAD,
    "ramp0": RAMP[0], "ramp1": RAMP[-1], "font": FONT, "mono": MONO}.items()) + "}\n")


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def bgr(color: str) -> tuple[int, int, int]:
    """The colour as OpenCV takes it."""
    return _rgb(color)[::-1]


def text_on(color: str) -> str:
    """White or ink, whichever reads better on a fill of `color`."""
    r, g, b = _rgb(color)
    return SURFACE if 0.299 * r + 0.587 * g + 0.114 * b < 150 else INK


def series(n: int) -> list[str]:
    """One colour per series: the fixed order up to five, then light to dark by order."""
    if n <= len(SERIES):
        return list(SERIES[:n])
    out, ramp = [], RAMP[1:]
    for i in range(n):
        x = i / (n - 1) * (len(ramp) - 1)
        k = min(int(x), len(ramp) - 2)
        a, b = _rgb(ramp[k]), _rgb(ramp[k + 1])
        out.append("#" + "".join(f"{round(p + (q - p) * (x - k)):02x}" for p, q in zip(a, b)))
    return out


def labelled(labels: list[str]) -> list[str]:
    """One colour per named series: a label starting with `sim` or `real` gets that colour,
    the others the fixed order."""
    def of(label):
        return next((c for k, c in (("sim", SIM), ("real", REAL)) if label.lower().startswith(k)), None)
    k, out = 0, []
    for label in labels:
        if of(label) and of(label) not in out:
            out.append(of(label))
        else:
            out.append(SERIES[k % len(SERIES)])
            k += 1
    return out


def colorscale(ramp) -> list[list]:
    """A ramp as plotly's `colorscale`."""
    return [[i / (len(ramp) - 1), c] for i, c in enumerate(ramp)]


def use_plotly() -> None:
    """Make this theme the default of every plotly figure created afterwards."""
    import plotly.graph_objects as go
    import plotly.io as pio

    if "franka" not in pio.templates:
        axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=LINE)
        scene = dict(axis, backgroundcolor=SURFACE, showbackground=True)
        pio.templates["franka"] = go.layout.Template(layout=dict(
            font=dict(family=FONT, color=INK), colorway=list(SERIES),
            paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, xaxis=axis, yaxis=axis,
            scene=dict(xaxis=scene, yaxis=scene, zaxis=scene),
            colorscale=dict(sequential=colorscale(RAMP))))
    pio.templates.default = "franka"


def use_matplotlib() -> None:
    """The same theme for matplotlib, drawing to files only."""
    import matplotlib
    matplotlib.use("Agg")
    from cycler import cycler
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Helvetica", "Arial", "Liberation Sans") if f in have), "DejaVu Sans")
    matplotlib.rcParams.update({
        "font.family": family, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
        "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.prop_cycle": cycler(color=SERIES)})
