"""The summary sheet page: plain HTML and inline CSS, no script, no plotting library.

Laid out as `docs/plans/standard-viz/artifacts/mockup-summary-sheet.html`: a header, the
bar charts of `viz.summary_charts`, one table with a row per configuration and SIM / REAL side by side (each with success rate
and counts, duration, peak force, episode links, then a provenance line), sweep sections
when the runs share a sweep id, and a note listing runs that could not be summarised.
"""

from __future__ import annotations

import html
import os
from datetime import datetime
from pathlib import Path

from viz import summary as S
from viz import summary_charts, theme

CSS = theme.ROOT_CSS + """
*{box-sizing:border-box}body{margin:0;font:12px/1.35 var(--font);color:var(--ink);background:var(--surface)}
.mono{font-family:var(--mono);font-size:11px}
.muted{color:var(--muted)}a{color:var(--link);text-decoration:none}
table{border-collapse:collapse;margin:0 16px 14px;min-width:1100px}
th{font-weight:600;text-align:left;padding:4px 8px;background:var(--panel);border-bottom:1px solid var(--axis)}
td{padding:4px 8px;vertical-align:top}
tr.top td{border-top:1px solid var(--line)}tr.pv td{padding-bottom:7px}
.num{text-align:right;font-variant-numeric:tabular-nums}th.num{text-align:right}
.dom{border-left:2px solid var(--line)}
h2{font-size:14px;margin:14px 16px 6px}
.note{margin:10px 16px;padding:8px 10px;border:1px dashed var(--axis);font-size:11px}
.bar{display:flex;align-items:center;gap:6px}.bar b{width:36px}
.track{display:inline-block;width:70px;height:8px;background:var(--grid)}.track span{display:block;height:8px}
.pv .mono{color:var(--muted)}
""" + summary_charts.CSS


def esc(x) -> str:
    return html.escape(str(x))


def _fmt(value, spec: str, unit: str = "") -> str:
    return '<span class="muted">n/a</span>' if value is None else f"{format(value, spec)}{unit}"


def _color(rate: float) -> str:
    return theme.GOOD if rate >= 0.75 else theme.WARN if rate >= 0.5 else theme.BAD


def success_cell(rate, ok, n) -> str:
    if rate is None:
        return '<span class="muted">n/a</span>'
    pct = round(100 * rate)
    return (f'<div class="bar"><b>{pct}%</b><span class="track"><span style="width:{pct}%;'
            f'background:{_color(rate)}"></span></span></div><span class="muted">{ok} / {n} eps</span>')


def episode_links(run: S.RunInfo, out: Path) -> str:
    names = run.episode_names
    if not names:
        return '<span class="muted">no episode pages</span>'

    def link(name: str, text: str) -> str:
        rel = os.path.relpath(run.path / f"episode_{name}.html", out)
        return f'<a href="{esc(Path(rel).as_posix())}">{esc(text)}</a>'

    links = [link(n, f"ep {i + 1:02d}" if i == 0 else f"{i + 1:02d}") for i, n in enumerate(names)]
    if len(links) <= 8:
        return " ".join(links)
    rest = " ".join(links[3:-1])
    return f'{" ".join(links[:3])} <details style="display:inline"><summary style="display:inline;cursor:pointer">...</summary>{rest}</details> {links[-1]}'


def _cells(e: S.Entry | None, out: Path) -> str:
    if e is None:
        return '<td colspan="4" class="muted dom" style="text-align:center">no run for this task</td>'
    if not e.summarisable:
        return (f'<td colspan="4" class="muted dom">cannot be summarised: '
                f'{esc(e.newest.note)}</td>')
    if e.pooled:
        links = (f'<span class="muted">{len(e.runs)} tasks, see the per-task table</span>')
    else:
        links = f'<span class="mono">{episode_links(e.newest, out)}</span>'
    return (f'<td class="dom">{success_cell(e.rate, e.successes, e.episodes)}</td>'
            f'<td class="num">{_fmt(e.mean_s, ".1f", " s")}</td>'
            f'<td class="num">{_fmt(e.peak_force_n, ".1f", " N")}</td><td>{links}</td>')


def _pv_cell(e: S.Entry | None, domains_label: str, span: int = 4) -> str:
    if e is None:
        return f'<td colspan="{span}" class="dom"></td>'
    p = S.provenance(e.newest)
    bits = [f'<b style="color:var(--ink)">{domains_label}</b> {esc(p["run"])}']
    if e.pooled:
        bits.append(f'sweep {esc(e.sweep)}, {len(e.runs)} runs')
    for key, text in (("commit", "commit"), ("ckpt", "ckpt")):
        if p[key]:
            bits.append(f"{text} {esc(p[key])}")
    line = " &middot; ".join(bits)
    if p["command"]:
        line += f'<br><span class="muted">$</span> {esc(p["command"])}'
    return f'<td colspan="{span}" class="dom"><div class="mono">{line}</div></td>'


def _earlier(entries: list[S.Entry]) -> str:
    """Older runs of the same configuration and domain, listed under the newest."""
    rows = []
    for e in entries[1:]:
        text = (f"{S._pct(e.rate)} ({e.successes}/{e.episodes})" if e.summarisable else "cannot be summarised")
        rows.append(f"{esc(e.newest.name)} {text}")
    return "; ".join(rows)


def main_table(rows, domains: list[str], out: Path) -> str:
    head1 = "".join(f'<th colspan="4" class="dom">{d.upper()}</th>' for d in domains)
    head2 = "".join('<th class="dom" style="width:150px">Success</th><th class="num">Duration</th>'
                    '<th class="num">Peak force</th><th>Episodes</th>' for _ in domains)
    body = []
    for label, doms in rows:
        sample = next(lst[0] for lst in doms.values())
        sub = S.row_subtitle(sample.newest.manifest)
        first = [doms.get(d, [None])[0] for d in domains]
        body.append(f'<tr class="top"><td rowspan="3" style="width:170px"><b>{esc(label)}</b>'
                    f'<br><span class="muted">{esc(sub)}</span></td>'
                    + "".join(_cells(e, out) for e in first) + "</tr>")
        body.append('<tr class="pv">' + "".join(_pv_cell(e, d.upper()) for e, d in zip(first, domains)) + "</tr>")
        earlier = ['<td colspan="4" class="dom muted" style="font-size:11px">'
                   + (f'earlier: {_earlier(doms[d])}' if len(doms.get(d, ())) > 1 else "") + "</td>"
                   for d in domains]
        body.append('<tr>' + "".join(earlier) + "</tr>")
    return (f'<table><thead><tr><th rowspan="2" style="width:170px">Method</th>{head1}</tr>'
            f'<tr>{head2}</tr></thead><tbody>{"".join(body)}</tbody></table>')


def sweep_section(sweep: str, entries: list[S.Entry], out: Path, charts: str = "") -> str:
    """The sweep's charts, a pooled table with the OSC columns, then the per-task outcome grid."""
    rows = ['<tr><th>Configuration</th><th>Suite</th><th class="num">Tasks</th>'
            '<th class="num">Episodes</th><th>Success</th><th class="num">Duration</th>'
            '<th class="num">Peak force</th><th class="num">OSC kp</th>'
            '<th class="num">OSC damping</th><th class="num">OSC step limit</th></tr>']
    for e in sorted(entries, key=lambda e: S._row_key(e.label)):
        osc = S.osc_columns(e)
        cm = osc["step_limit_cm"]
        step = "not recorded" if cm is None else (f"{cm:g} cm" if isinstance(cm, float) else cm)
        suite = (e.newest.manifest.get("environment") or {}).get("suite") or "-"
        rows.append(
            f'<tr class="top"><td><b>{esc(e.label)}</b> <span class="muted">{e.domain}</span></td>'
            f'<td>{esc(suite)}</td><td class="num">{len(e.runs)}</td>'
            f'<td class="num">{_fmt(e.episodes, "d")}</td><td>{success_cell(e.rate, e.successes, e.episodes)}</td>'
            f'<td class="num">{_fmt(e.mean_s, ".1f", " s")}</td><td class="num">{_fmt(e.peak_force_n, ".1f", " N")}</td>'
            f'<td class="num">{esc(osc["kp"] or "not recorded")}</td>'
            f'<td class="num">{esc(osc["damping_ratio"] or "not recorded")}</td>'
            f'<td class="num">{esc(step)}</td></tr>')
    labels, tasks = S.task_table(entries)
    grid = ['<tr><th>Task</th>' + "".join(f"<th>{esc(l)}</th>" for l in labels) + "</tr>"]
    for task, cells in tasks:
        tds = []
        for l in labels:
            r = cells.get(l)
            if r is None:
                tds.append('<td class="muted">no run</td>')
            elif not r.summarisable:
                tds.append(f'<td class="muted">{esc(r.note)}</td>')
            else:
                tds.append(f"<td>{success_cell(r.rate, r.successes, r.episodes)}</td>")
        grid.append(f"<tr class=\"top\"><td>{esc(S.short_task(task))}</td>{''.join(tds)}</tr>")
    return (f'<h2>Sweep {esc(sweep)}: pooled over tasks</h2>{charts}<table>{"".join(rows)}</table>'
            f'<h2>Sweep {esc(sweep)}: outcome per task</h2><table>{"".join(grid)}</table>')


def _shown(rows) -> list:
    """`S.rows_of` without the entries that cannot be summarised."""
    shown = [(label, {d: [e for e in lst if e.summarisable] for d, lst in doms.items()}) for label, doms in rows]
    shown = [(l, {d: lst for d, lst in doms.items() if lst}) for l, doms in shown]
    return [(l, doms) for l, doms in shown if doms]


def chart_groups(infos: list[S.RunInfo], hide_methods: bool = False) -> list[tuple[str | None, list]]:
    """[(None, bars of the methods table)], then (sweep id, its bars) for each sweep whose
    bars are not all among those: what the sheet and the PNGs both draw."""
    entries = [e for e in S.group(infos) if e.summarisable]
    top = [] if hide_methods else summary_charts.bars_of(S.rows_of(entries), S.DOMAINS)
    out = [(None, top)] if top else []
    for sweep in dict.fromkeys(e.sweep for e in entries if e.sweep):
        es = [e for e in entries if e.sweep == sweep]
        if not all(any(e.runs == t.runs for _, _, t in top) for e in es):
            out.append((sweep, summary_charts.bars_of(S.rows_of(es), S.DOMAINS)))
    return out


def write(title: str, infos: list[S.RunInfo], out: Path, source: str, hide_methods: bool = False) -> list[Path]:
    """`summary.html` and its PNGs in `out`; returns the paths, the page first. Without
    matplotlib the page is written alone, and that is printed."""
    images = []
    try:
        from viz import summary_png
        images = summary_png.write(out, title, chart_groups(infos, hide_methods))
    except ImportError as exc:
        print(f"no PNGs: {exc}")
    page = out / "summary.html"
    page.write_text(render(title, infos, out, source, hide_methods=hide_methods, images=images))
    return [page, *images]


def render(title: str, infos: list[S.RunInfo], out: Path, source: str, built: datetime | None = None,
           hide_methods: bool = False, images=()) -> str:
    entries = S.group(infos)
    rows = S.rows_of(entries)
    present = {e.domain for e in entries}
    domains = [d for d in S.DOMAINS if d in present and (d != "unknown" or "unknown" in present)]
    # An unknown-domain run is shown as such, in its own column, never merged into sim or real.
    n_eps = sum(r.episodes or 0 for r in infos if r.summarisable)
    built = built or datetime.now()
    sweeps: dict[str, list[S.Entry]] = {}
    for e in entries:
        if e.sweep:
            sweeps.setdefault(e.sweep, []).append(e)
    skipped = [r for r in infos if not r.summarisable]
    shown = _shown(rows)
    parts = [
        f"<!doctype html><html><head><meta charset=\"utf-8\"><title>Summary sheet</title><style>{CSS}</style></head><body>",
        '<div style="padding:10px 16px 8px;border-bottom:1px solid var(--line);margin-bottom:10px">',
        f'<div style="display:flex;align-items:baseline;gap:14px"><div style="font-size:18px;font-weight:700">{esc(title)}</div>'
        f'<span class="muted">{len(rows)} methods &middot; {len(infos)} runs &middot; {n_eps} episodes &middot; '
        f'built {built:%Y-%m-%d %H:%M} from {esc(source)}</span></div>',
        '<div class="muted" style="margin-top:4px">One bar and one table row per method; the best value of a chart is in bold, and hovering a bar shows '
        'the numbers behind it. Sim and real are side by side. Success rate and episode '
        'count come from <span class="mono">summary</span> in each manifest (or the episode files when it has none); duration is '
        'the mean over successful episodes, in simulated seconds for sim and wall-clock seconds for real; peak force is the '
        'largest EE force in any episode. Each run\'s provenance line is read from its manifest. Episode links open the '
        'standard episode page.</div>'
        + ('<div style="margin-top:4px">Images for slides and Slack: ' + " ".join(
            f'<a href="{esc(Path(p).name)}">{esc(Path(p).name)}</a>' for p in images) + "</div>" if images else "")
        + "</div>",
    ]
    charts = {name: summary_charts.section(bars) for name, bars in chart_groups(infos, hide_methods)}
    if shown and not hide_methods:
        parts.append(charts[None])
        parts.append(main_table(shown, [d for d in domains if any(d in doms for _, doms in shown)], out))
    for sweep, es in sweeps.items():
        es = [e for e in es if e.summarisable]
        if es:
            parts.append(sweep_section(sweep, es, out, charts.get(sweep, "")))
    if skipped:
        lines = "".join(f'<span class="mono">{esc(r.path)} &mdash; cannot be summarised: {esc(r.note)}</span><br>'
                        for r in skipped)
        parts.append('<div class="note"><b>Left out of the table, and said so:</b> '
                     '<span class="muted">a run with no per-episode record is listed here with the reason '
                     'instead of a row of dashes.</span><br>' + lines + "</div>")
    parts.append("</body></html>")
    return "".join(parts)
