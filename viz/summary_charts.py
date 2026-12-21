"""The bar charts at the top of the summary sheet: inline SVG, no script, no plotting library.

One panel per number, one row per method in the order of the table below, and one bar per
domain in that row, so sim and real can be compared directly. A panel whose number no run
recorded is left out. Hovering a bar or a dot shows the exact numbers behind it.
"""

from __future__ import annotations

import html
import math

from viz import summary as S
from viz.theme import AXIS, DOMAIN, GRID, INK, MUTED, OUTCOME, SURFACE, text_on

WIDTH, PLOT_X, PLOT_W = 500, 172, 226     # method and domain names left, value right
BAR, BAR_STEP, ROW_GAP, TOP = 12, 17, 9, 4

CSS = """
.charts{display:flex;flex-wrap:wrap;gap:12px;margin:0 16px 16px}
.chart{width:526px;border:1px solid var(--line);padding:8px 12px 6px}
.chart svg{display:block;font:11px var(--font)}
.chart h3{font-size:13px;margin:0}.chart p{margin:1px 0 6px;font-size:11px;color:var(--muted);min-height:30px}
.key{display:inline-block;width:9px;height:9px;margin:0 3px 0 8px}
"""

Bar = tuple[str, str, S.Entry]            # (method, domain, entry)


def esc(x) -> str:
    return html.escape(str(x))


def wilson(ok: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a success rate: where the true rate plausibly lies."""
    p, d = ok / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def nice_max(v: float) -> float:
    """The smallest 1, 2, 3, 4, 5, 6 or 8 times a power of ten that is >= v."""
    if v <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(v))
    return next((m * p for m in (1, 2, 3, 4, 5, 6, 8) if m * p >= v * (1 - 1e-9)), 10 * p)


def _text(x, y, s, fill=INK, anchor="start", bold=False) -> str:
    weight = ' font-weight="700"' if bold else ''
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" text-anchor="{anchor}"{weight}>{s}</text>'


def _panel(title: str, note: str, bars: list[Bar], top: float, tick, draw) -> str:
    """The frame every chart shares: method and domain names, gridlines, ticks.
    `draw(i, entry, domain, y, x)` returns one bar's marks and its value label."""
    tagged = len({d for _, d, _ in bars}) > 1
    ys, y, last = [], TOP, None
    for label, _, _ in bars:
        if last is not None and label != last:
            y += ROW_GAP
        ys.append(y)
        y, last = y + BAR_STEP, label
    bottom = y + 2

    def x(v: float) -> float:
        return PLOT_X + PLOT_W * v / top

    out = []
    for f in (0, 0.5, 1):
        out.append(f'<line x1="{x(f * top):.1f}" x2="{x(f * top):.1f}" y1="0" y2="{bottom}" '
                   f'stroke="{GRID if f else AXIS}"/>'
                   + _text(x(f * top), bottom + 12, tick(f * top), MUTED, "middle"))
    last = None
    for i, ((label, domain, entry), y) in enumerate(zip(bars, ys)):
        base = y + BAR - 2
        if label != last:
            short = label if len(label) <= 21 else label[:20] + "…"
            out.append(f"<g><title>{esc(label)}</title>{_text(0, base, esc(short), bold=True)}</g>")
            last = label
        if tagged:
            out.append(_text(PLOT_X - 6, base, domain, MUTED, "end"))
        out.append(draw(i, entry, domain, y, x))
    h = bottom + 16
    return (f'<div class="chart"><h3>{esc(title)}</h3><p>{note}</p>'
            f'<svg width="{WIDTH}" height="{h}" viewBox="0 0 {WIDTH} {h}" role="img" '
            f'aria-label="{esc(title)}">{"".join(out)}</svg></div>')


def _rect(x0: float, x1: float, y: float, color: str) -> str:
    return f'<rect x="{x0:.1f}" y="{y}" width="{max(0.0, x1 - x0):.1f}" height="{BAR}" fill="{color}"/>'


def _best(bars: list[Bar], values: list, pick) -> set[int]:
    """Indices of the best bar(s) of each domain that has two or more to compare."""
    out = set()
    for domain in {d for _, d, _ in bars}:
        idx = [i for i, b in enumerate(bars) if b[1] == domain and values[i] is not None]
        if len(idx) > 1:
            best = pick(values[i] for i in idx)
            if any(values[i] != best for i in idx):
                out |= {i for i in idx if values[i] == best}
    return out


def _value_label(y: float, text: str, bold: bool, extra: str = "") -> str:
    extra = f'<tspan fill="{MUTED}" font-weight="400"> {extra}</tspan>' if extra else ""
    return _text(PLOT_X + PLOT_W + 12, y + BAR - 2, esc(text) + extra, bold=bold)


def _missing(y: float) -> str:
    return _text(PLOT_X + 6, y + BAR - 2, "n/a", MUTED)


def success_chart(bars: list[Bar]) -> str:
    values = [e.rate for _, _, e in bars]
    best = _best(bars, values, max)

    def draw(i, e, domain, y, x):
        if e.rate is None:
            return _missing(y)
        lo, hi = wilson(e.successes, e.episodes)
        mid = y + BAR / 2
        tip = (f"{bars[i][0]}, {domain}: {e.successes} of {e.episodes} episodes; "
               f"95% interval {100 * lo:.0f}% to {100 * hi:.0f}%")
        return (f"<g><title>{esc(tip)}</title>{_rect(x(0), x(e.rate), y, DOMAIN[domain])}"
                f'<path d="M{x(lo):.1f} {mid}H{x(hi):.1f}M{x(lo):.1f} {mid - 3}v6M{x(hi):.1f} {mid - 3}v6" '
                f'stroke="{INK}" fill="none"/></g>'
                + _value_label(y, S._pct(e.rate), i in best, f"{e.successes}/{e.episodes}"))

    return _panel("Success rate", "Higher is better. The thin line is the 95% interval: where lines "
                  "overlap a lot, more episodes are needed to call a winner.",
                  bars, 1.0, lambda v: f"{100 * v:.0f}%", draw)


def _dotted_chart(title, note, bars, values, dots, unit, extra, what) -> str:
    """Bars for one number per entry, with a dot per episode over them."""
    top = nice_max(max([v for v in values if v is not None] + [d for ds in dots for d in ds]))
    best = _best(bars, values, min)

    def draw(i, e, domain, y, x):
        if values[i] is None:
            return _missing(y)
        ds = dots[i]
        tip = f"{bars[i][0]}, {domain}: {values[i]:.1f} {unit}"
        if ds:
            tip += f"; {len(ds)} {what}, {min(ds):.1f} to {max(ds):.1f} {unit}, mean {sum(ds) / len(ds):.1f}"
        marks = "".join(f'<circle cx="{x(d):.1f}" cy="{y + BAR / 2}" r="2.2" fill="{INK}" '
                        f'fill-opacity="0.55" stroke="{SURFACE}" stroke-width="0.6"/>' for d in ds)
        return (f"<g><title>{esc(tip)}</title>{_rect(x(0), x(values[i]), y, DOMAIN[domain])}{marks}</g>"
                + _value_label(y, f"{values[i]:.1f} {unit}", i in best, extra(e)))

    return _panel(title, note, bars, top, lambda v: f"{v:g} {unit}", draw)


def time_chart(bars: list[Bar]) -> str:
    return _dotted_chart(
        "Completion time", "Lower is better. Mean over successful episodes (their number is n); "
        "each dot is one successful episode.",
        bars, [e.mean_s for _, _, e in bars], [e.success_times for _, _, e in bars], "s",
        lambda e: f"n={e.successes}", "successful episodes")


def force_chart(bars: list[Bar]) -> str:
    return _dotted_chart(
        "Peak contact force", "Lower is gentler. The largest end-effector force in any episode; "
        "each dot is one episode's own peak.",
        bars, [e.peak_force_n for _, _, e in bars], [e.episode_peaks for _, _, e in bars], "N",
        lambda e: "", "episodes")


def throughput_chart(bars: list[Bar]) -> str:
    values = [e.successes_per_min for _, _, e in bars]
    best = _best(bars, values, max)

    def draw(i, e, domain, y, x):
        if values[i] is None:
            return _missing(y)
        tip = (f"{bars[i][0]}, {domain}: {values[i]:.2f} successes per minute "
               f"over {e.total_s / 60:.1f} min of episodes")
        return (f"<g><title>{esc(tip)}</title>{_rect(x(0), x(values[i]), y, DOMAIN[domain])}</g>"
                + _value_label(y, f"{values[i]:.2f} /min", i in best))

    return _panel("Successes per minute", "Higher is better. Speed and reliability in one number: successes "
                  "divided by the time of all episodes, failed ones included. Resets are not counted.",
                  bars, nice_max(max(v for v in values if v is not None)), lambda v: f"{v:g}", draw)


def outcome_chart(bars: list[Bar]) -> str:
    counts = [e.outcomes for _, _, e in bars]
    kinds = [k for k in OUTCOME if any(c.get(k) for c in counts)]

    def draw(i, e, domain, y, x):
        n, c = e.episodes, counts[i]
        if not n:
            return _missing(y)
        out, start = [], 0
        for k in kinds:
            if not c.get(k):
                continue
            x0, x1 = x(start / n), x((start + c[k]) / n)
            start += c[k]
            tip = f"{bars[i][0]}, {domain}: {c[k]} of {n} {k}"
            text = (_text((x0 + x1) / 2, y + BAR - 2, c[k], text_on(OUTCOME[k]), "middle")
                    if x1 - x0 >= 16 else "")
            out.append(f"<g><title>{esc(tip)}</title>{_rect(x0, x1 - (1.5 if start < n else 0), y, OUTCOME[k])}{text}</g>")
        return "".join(out) + _value_label(y, f"{n} eps", False)

    key = "".join(f'<span class="key" style="background:{OUTCOME[k]}"></span>{k}' for k in kinds)
    return _panel("How episodes ended", f"Number of episodes by outcome.<br>{key}",
                  bars, 1.0, lambda v: f"{100 * v:.0f}%", draw)


def bars_of(rows, domains: list[str]) -> list[Bar]:
    """One bar per method and domain, from `summary.rows_of` order; the newest entry of
    each, which is the one the table shows."""
    return [(label, d, doms[d][0]) for label, doms in rows for d in domains
            if doms.get(d) and doms[d][0].summarisable]


def section(bars: list[Bar]) -> str:
    """The row of charts, or nothing when there is no bar to draw."""
    if not bars:
        return ""
    entries = [e for _, _, e in bars]
    parts = [success_chart(bars)]
    if any(e.mean_s is not None for e in entries):
        parts.append(time_chart(bars))
    if any(e.successes_per_min is not None for e in entries):
        parts.append(throughput_chart(bars))
    if any(e.peak_force_n is not None for e in entries):
        parts.append(force_chart(bars))
    if any(e.outcomes.get(k) for e in entries for k in ("failure", "timeout", "aborted")):
        parts.append(outcome_chart(bars))
    return f'<div class="charts">{"".join(parts)}</div>'
