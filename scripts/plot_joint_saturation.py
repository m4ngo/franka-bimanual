#!/usr/bin/env python
"""Joint saturation profile for one rollout run: per-episode animated pages + a run summary.

Reads <run_dir>/joint_saturation.npz (written by run_residual.py from the NUC's
saturation profile, pylibfranka_control._profile_law_tick) and writes
<run_dir>/saturation/{index.html, episode_NNN.html, summary.json}.

Utilisation u_j = |tau_j + g_j| / torque.limits.joint_torque_nm[j], peak over each
policy step. u > 1 is a clamp trip on that joint. A wrench-cap tick is attributed to
the joint the uncapped law would have loaded hardest against its clamp.

    python scripts/plot_joint_saturation.py ~/franka_data/outputs/<ds>/<run>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lerobot_robot_bimanual_franka"))
from lerobot_robot_bimanual_franka.franka_jacobian import fk_chain  # noqa: E402

J = 7
NAMES = [f"J{j + 1}" for j in range(J)]


def _episodes(d) -> list[str]:
    return sorted({m.group(1) for k in d.files if (m := re.fullmatch(r"peak_(\d{3})", k))})


def episode_stats(d, k: str, near: float) -> dict:
    peak = d[f"peak_{k}"].astype(np.float64)
    u, wf, wm = peak[:, :J], peak[:, J], peak[:, J + 1]
    ticks = int(d[f"law_ticks_{k}"].sum())
    over, nearc, capj = (d[f"{n}_{k}"].sum(axis=0) for n in ("over", "near", "cap_joint"))
    t = d[f"time_{k}"]

    def first(th):
        out = {}
        for j in range(J):
            hit = np.flatnonzero(u[:, j] >= th)
            if len(hit):
                out[NAMES[j]] = round(float(t[hit[0]]), 3)
        return dict(sorted(out.items(), key=lambda kv: kv[1]))

    cap_ticks = int(capj.sum())
    return {
        "episode": int(k), "steps": int(len(t)), "law_ticks": ticks,
        "per_joint": {NAMES[j]: {
            "peak_u": round(float(u[:, j].max()), 4),
            "p95_u": round(float(np.quantile(u[:, j], 0.95)), 4),
            "near_tick_pct": round(100 * float(nearc[j]) / max(ticks, 1), 3),
            "over_tick_pct": round(100 * float(over[j]) / max(ticks, 1), 3),
            "steps_near": int((u[:, j] > near).sum()),
            "steps_over": int((u[:, j] > 1.0).sum()),
            "cap_attributed_ticks": int(capj[j]),
        } for j in range(J)},
        "wrench": {
            "cap_ticks": cap_ticks,
            "cap_tick_pct": round(100 * cap_ticks / max(ticks, 1), 3),
            "force_cap_ticks": int(d[f"cap_force_{k}"].sum()),
            "moment_cap_ticks": int(d[f"cap_moment_{k}"].sum()),
            "steps_capped": int((d[f"cap_joint_{k}"].sum(axis=1) > 0).sum()),
            "peak_force_ratio": round(float(wf.max()), 4),
            "peak_moment_ratio": round(float(wm.max()), 4),
        },
        "first_near_s": first(near),
        "first_over_s": first(1.0),
        "first_cap_s": (round(float(t[np.flatnonzero(d[f"cap_joint_{k}"].sum(axis=1))[0]]), 3)
                        if cap_ticks else None),
    }


def _firsts(times: dict) -> list[str]:
    """Every joint tied for the earliest crossing; a step is 50 ms, so ties are real."""
    if not times:
        return []
    t0 = min(times.values())
    return [n for n, t in times.items() if t == t0]


def run_summary(eps: list[dict]) -> dict:
    ticks = sum(e["law_ticks"] for e in eps)
    per = {}
    for n in NAMES:
        rows = [e["per_joint"][n] for e in eps]
        per[n] = {
            "peak_u_max": max(r["peak_u"] for r in rows),
            "peak_u_median": round(float(np.median([r["peak_u"] for r in rows])), 4),
            "near_tick_pct": round(100 * sum(r["near_tick_pct"] * e["law_ticks"] / 100
                                             for r, e in zip(rows, eps)) / max(ticks, 1), 3),
            "over_tick_pct": round(100 * sum(r["over_tick_pct"] * e["law_ticks"] / 100
                                             for r, e in zip(rows, eps)) / max(ticks, 1), 3),
            "episodes_near": sum(r["steps_near"] > 0 for r in rows),
            "episodes_over": sum(r["steps_over"] > 0 for r in rows),
            "cap_attributed_ticks": sum(r["cap_attributed_ticks"] for r in rows),
            "first_near_count": sum(n in _firsts(e["first_near_s"]) for e in eps),
            "first_over_count": sum(n in _firsts(e["first_over_s"]) for e in eps),
        }
    cap = sum(e["wrench"]["cap_ticks"] for e in eps)
    return {
        "episodes": len(eps), "law_ticks": ticks,
        "wrench": {
            "cap_ticks": cap, "cap_tick_pct": round(100 * cap / max(ticks, 1), 3),
            "force_cap_ticks": sum(e["wrench"]["force_cap_ticks"] for e in eps),
            "moment_cap_ticks": sum(e["wrench"]["moment_cap_ticks"] for e in eps),
            "episodes_capped": sum(e["wrench"]["cap_ticks"] > 0 for e in eps),
        },
        "per_joint": per,
    }


# ---------------------------------------------------------------- HTML

_CSS = """
:root{--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
--grid:#e4e3df;--clamp:#d03b3b;--cap:#eb6834;--ramp0:#cde2fb;--ramp1:#0d366b}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--page:#0d0d0d;--surface:#1a1a19;
--ink:#f0efec;--ink2:#c3c2b7;--grid:#383835;--clamp:#e66767;--cap:#d95926;--ramp0:#184f95;--ramp1:#cde2fb}}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
main{max-width:1240px;margin:0 auto;padding:20px 16px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:24px 0 8px}
p.sub{color:var(--ink2);margin:0 0 16px}
.card{background:var(--surface);border:1px solid var(--grid);border-radius:8px;padding:12px}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px}
@media (max-width:900px){.grid{grid-template-columns:minmax(0,1fr)}}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:4px 8px;text-align:right;border-bottom:1px solid var(--grid);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--ink2);font-weight:600}
.scroll{overflow-x:auto}
.legend{display:flex;flex-wrap:wrap;gap:16px;color:var(--ink2);font-size:13px;align-items:center}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-2px;margin-right:4px}
.ramp{width:90px;background:linear-gradient(90deg,var(--ramp0),var(--ramp1))}
.controls{display:flex;gap:10px;align-items:center;margin:8px 0}
.controls input[type=range]{flex:1}
button{font:inherit;padding:4px 12px;border-radius:6px;border:1px solid var(--grid);background:var(--surface);color:var(--ink);cursor:pointer}
#readout{font-variant-numeric:tabular-nums;color:var(--ink2);min-width:140px}
a{color:inherit}
"""

# Written once beside the pages from the installed plotly package, so they open offline.
_PLOTLY = '<script src="plotly.min.js"></script>'

_EP_JS = r"""
const D = DATA, NJ = 7, NEAR = D.near;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const RAMP = ['#cde2fb','#9ec5f4','#6da7ec','#3987e5','#256abf','#184f95','#0d366b'];
function lerp(a,b,t){const p=x=>[1,3,5].map(i=>parseInt(x.slice(i,i+2),16));const A=p(a),B=p(b);
  return '#'+A.map((v,i)=>Math.round(v+(B[i]-v)*t).toString(16).padStart(2,'0')).join('');}
function ramp(u){const x=Math.max(0,Math.min(1,u))*(RAMP.length-1),i=Math.min(Math.floor(x),RAMP.length-2);
  return lerp(RAMP[i],RAMP[i+1],x-i);}
function jointColor(t,j){ if(D.cap[t][j]>0) return css('--cap'); if(D.u[t][j]>1) return css('--clamp'); return ramp(D.u[t][j]); }
function jointTag(t,j){ return D.cap[t][j]>0?'CAP':(D.u[t][j]>1?'CLAMP':''); }
const font={color:css('--ink2'),family:'system-ui,sans-serif',size:12};
const base={paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font,margin:{l:48,r:12,t:8,b:36}};
const cfg={displayModeBar:false,responsive:true};

// 3D arm: one trace per link (colour per joint) + joint markers + EE path.
function armTraces(t){
  const P=D.pts[t], tr=[];
  tr.push({type:'scatter3d',mode:'lines',x:[0,P[0][0]],y:[0,P[0][1]],z:[0,P[0][2]],
    line:{color:css('--muted'),width:10},hoverinfo:'skip',showlegend:false});
  for(let j=0;j<NJ;j++){ const a=P[j],b=P[j+1];
    tr.push({type:'scatter3d',mode:'lines',x:[a[0],b[0]],y:[a[1],b[1]],z:[a[2],b[2]],
      line:{color:jointColor(t,j),width:12},hoverinfo:'skip',showlegend:false}); }
  const Q=D.jpts[t];
  tr.push({type:'scatter3d',mode:'markers+text',x:Q.map(p=>p[0]),y:Q.map(p=>p[1]),z:Q.map(p=>p[2]),text:[...Array(NJ).keys()].map(j=>`J${j+1} ${jointTag(t,j)}`),
    textposition:'middle right',textfont:{color:css('--ink'),size:11},
    marker:{size:[...Array(NJ).keys()].map(j=>D.cap[t][j]>0?14:10),
      symbol:[...Array(NJ).keys()].map(j=>D.cap[t][j]>0?'diamond':'circle'),
      color:[...Array(NJ).keys()].map(j=>jointColor(t,j)),line:{color:css('--surface'),width:2}},
    hovertext:[...Array(NJ).keys()].map(j=>`J${j+1}: u ${D.u[t][j].toFixed(3)}${jointTag(t,j)?' ('+jointTag(t,j)+')':''}`),
    hoverinfo:'text',showlegend:false});
  tr.push({type:'scatter3d',mode:'lines',x:D.pts.map(p=>p[NJ][0]),y:D.pts.map(p=>p[NJ][1]),z:D.pts.map(p=>p[NJ][2]),
    line:{color:css('--grid'),width:3},hoverinfo:'skip',showlegend:false});
  return tr;
}
const lim=D.bounds, ax=(r,n)=>({range:r,title:{text:n},gridcolor:css('--grid'),color:css('--ink2'),backgroundcolor:'rgba(0,0,0,0)'});
Plotly.newPlot('arm',armTraces(0),{...base,margin:{l:0,r:0,t:0,b:0},
  scene:{xaxis:ax(lim[0],'x (m)'),yaxis:ax(lim[1],'y (m)'),zaxis:ax(lim[2],'z (m)'),aspectmode:'cube',
    camera:{eye:{x:1.4,y:-1.4,z:0.8}}},uirevision:'keep'},cfg);

// Heatmap: u per joint over time; >1 shown in the clamp colour. Cap ticks as diamonds.
const zmax=1.25, cs=[]; RAMP.forEach((c,i)=>cs.push([i/(RAMP.length-1)/zmax,c]));
cs.push([1/zmax+1e-6,css('--clamp')]); cs.push([1,css('--clamp')]);
const capX=[],capY=[],capN=[];
D.cap.forEach((row,t)=>row.forEach((n,j)=>{if(n>0){capX.push(D.t[t]);capY.push(NJ-1-j);capN.push(n);}}));
const yl=[...Array(NJ).keys()].map(j=>`J${NJ-j}`);
Plotly.newPlot('heat',[
  {type:'heatmap',x:D.t,y:yl,z:[...Array(NJ).keys()].map(r=>D.u.map(row=>row[NJ-1-r])),zmin:0,zmax,colorscale:cs,
   colorbar:{title:{text:'u'},thickness:10,tickvals:[0,0.5,NEAR,1],ticktext:['0','0.5',NEAR.toFixed(2),'1 clamp']},
   hovertemplate:'%{y} t %{x:.2f}s<br>u %{z:.3f}<extra></extra>'},
  {type:'scatter',mode:'markers',x:capX,y:capY.map(i=>yl[i]),marker:{symbol:'diamond',size:9,color:css('--cap'),
   line:{color:css('--surface'),width:2}},name:'wrench cap attributed',customdata:capN,
   hovertemplate:'%{y} t %{x:.2f}s<br>%{customdata} capped law ticks<extra>wrench cap</extra>'}],
  {...base,height:260,xaxis:{title:{text:'time (s)'},gridcolor:css('--grid')},yaxis:{gridcolor:css('--grid')},
   showlegend:false,shapes:[cursor(0)]},cfg);

Plotly.newPlot('wrench',[
  {type:'scatter',mode:'lines',x:D.t,y:D.wf,name:'|F| / force cap',line:{color:'#2a78d6',width:2},
   hovertemplate:'|F|/cap %{y:.3f}<extra></extra>'},
  {type:'scatter',mode:'lines',x:D.t,y:D.wm,name:'|M| / moment cap',line:{color:'#1baf7a',width:2},
   hovertemplate:'|M|/cap %{y:.3f}<extra></extra>'}],
  {...base,height:200,hovermode:'x unified',xaxis:{title:{text:'time (s)'},gridcolor:css('--grid')},
   yaxis:{title:{text:'asked / cap'},gridcolor:css('--grid'),rangemode:'tozero'},
   legend:{orientation:'h',y:1.15,x:0},
   shapes:[cursor(0),{type:'line',xref:'paper',x0:0,x1:1,y0:1,y1:1,line:{color:css('--cap'),width:1,dash:'dash'}}]},cfg);

function cursor(t){return {type:'line',x0:D.t[t],x1:D.t[t],yref:'paper',y0:0,y1:1,line:{color:css('--ink'),width:1}};}
const slider=document.getElementById('slider'), readout=document.getElementById('readout');
slider.max=D.t.length-1;
function show(t){
  t=+t; Plotly.react('arm',armTraces(t),document.getElementById('arm').layout);
  Plotly.relayout('heat',{'shapes[0]':cursor(t)}); Plotly.relayout('wrench',{'shapes[0]':cursor(t)});
  const worst=D.u[t].indexOf(Math.max(...D.u[t]));
  readout.textContent=`t ${D.t[t].toFixed(2)} s · step ${t} · max u J${worst+1} ${D.u[t][worst].toFixed(2)}`;
}
slider.oninput=e=>show(e.target.value);
let timer=null; const play=document.getElementById('play');
play.onclick=()=>{ if(timer){clearInterval(timer);timer=null;play.textContent='Play';return;}
  play.textContent='Pause'; timer=setInterval(()=>{let t=(+slider.value+1)%D.t.length;slider.value=t;show(t);},1000/D.fps);};
['heat','wrench'].forEach(id=>document.getElementById(id).on('plotly_click',ev=>{
  const x=ev.points[0].x; let t=D.t.findIndex(v=>v>=x); if(t<0)t=D.t.length-1; slider.value=t; show(t);}));
show(0);
"""


def _legend(near: float) -> str:
    return (f'<div class="legend"><span><span class="sw ramp"></span>joint utilisation u = |&tau;+g| / clamp, 0 &rarr; 1</span>'
            f'<span><span class="sw" style="background:var(--clamp)"></span>CLAMP: u &gt; 1, joint clamp tripped</span>'
            f'<span><span class="sw" style="background:var(--cap)"></span>CAP: joint the wrench cap is attributed to</span>'
            f'<span>"near" = u &gt; {near:g}</span></div>')


def _joint_table(per: dict, cols: list[tuple[str, str, str]]) -> str:
    head = "".join(f"<th>{h}</th>" for _, h, _ in cols)
    rows = "".join(
        "<tr><td>" + n + "</td>" + "".join(f"<td>{format(per[n][k], f)}</td>" for k, _, f in cols) + "</tr>"
        for n in NAMES)
    return f'<div class="scroll"><table><tr><th>joint</th>{head}</tr>{rows}</table></div>'


def episode_html(d, k: str, st: dict, verdict: str, run_name: str) -> str:
    q = d[f"q_{k}"].astype(np.float64)
    chain = np.stack([fk_chain(qi) for qi in q])                   # (T, 8, 4, 4)
    pts = chain[:, :, :3, 3]                                         # (T, 8, 3)
    # Joint markers: a joint whose origin coincides with the previous one (J1/J2,
    # J5/J6 in the FR3's DH frames) is drawn 5 cm out along its own rotation axis.
    jpts = pts[:, :J].copy()
    for j in range(1, J):
        close = np.linalg.norm(pts[:, j] - pts[:, j - 1], axis=1) < 0.01
        jpts[close, j] += 0.05 * chain[close, j, :3, 2]
    lo, hi = pts.reshape(-1, 3).min(0), pts.reshape(-1, 3).max(0)
    lo, hi = np.minimum(lo, 0.0), np.maximum(hi, 0.0)
    c, half = (lo + hi) / 2, float((hi - lo).max()) / 2 + 0.05
    peak = d[f"peak_{k}"].astype(np.float64)
    data = {
        "t": np.round(d[f"time_{k}"], 3).tolist(),
        "pts": np.round(pts, 4).tolist(), "jpts": np.round(jpts, 4).tolist(),
        "u": np.round(peak[:, :J], 4).tolist(),
        "wf": np.round(peak[:, J], 4).tolist(), "wm": np.round(peak[:, J + 1], 4).tolist(),
        "cap": d[f"cap_joint_{k}"].astype(int).tolist(),
        "near": float(d["near_fraction"]), "fps": float(d["control_fps"]),
        "bounds": [[float(c[i] - half), float(c[i] + half)] for i in range(3)],
    }
    w = st["wrench"]
    order = ", ".join(f"{n} {s:.2f}s" for n, s in st["first_near_s"].items()) or "none"
    order_over = ", ".join(f"{n} {s:.2f}s" for n, s in st["first_over_s"].items()) or "none"
    cols = [("peak_u", "peak u", ".3f"), ("p95_u", "p95 u", ".3f"),
            ("near_tick_pct", "% ticks near", ".2f"), ("over_tick_pct", "% ticks over", ".2f"),
            ("cap_attributed_ticks", "cap ticks attributed", "d")]
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Saturation episode {int(k)}</title><style>{_CSS}</style>{_PLOTLY}</head><body><main>
<p class="sub"><a href="index.html">&larr; run summary</a> · {run_name}</p>
<h1>Episode {int(k)} · {verdict}</h1>
<p class="sub">{st['steps']} policy steps, {st['law_ticks']} law ticks (500 Hz). Wrench capped on {w['cap_ticks']} ticks
({w['cap_tick_pct']:.2f}%: force {w['force_cap_ticks']}, moment {w['moment_cap_ticks']}).
First near the clamp: {order}. First over: {order_over}.</p>
{_legend(data['near'])}
<div class="controls"><button id="play">Play</button><input id="slider" type="range" min="0" value="0"><span id="readout"></span></div>
<div class="grid"><div class="card"><div id="arm" style="height:460px"></div></div>
<div class="card"><div id="heat"></div><div id="wrench"></div></div></div>
<h2>Per joint</h2><div class="card">{_joint_table(st['per_joint'], cols)}</div>
<p class="sub">Colours are each policy step's PEAK over its 25 law ticks. Click either time chart to jump there.</p>
<script>const DATA={json.dumps(data, separators=(',', ':'))};{_EP_JS}</script></main></body></html>"""


def index_html(run: dict, eps: list[dict], verdicts: dict, run_name: str, near: float) -> str:
    per = run["per_joint"]
    cols = [("peak_u_max", "max peak u", ".3f"), ("peak_u_median", "median ep. peak u", ".3f"),
            ("near_tick_pct", "% ticks near", ".3f"), ("over_tick_pct", "% ticks over", ".3f"),
            ("episodes_near", "episodes near", "d"), ("episodes_over", "episodes over", "d"),
            ("first_near_count", "first near (eps)", "d"), ("first_over_count", "first over (eps)", "d"),
            ("cap_attributed_ticks", "cap ticks attributed", "d")]
    ep_rows = "".join(
        f"<tr><td><a href=\"episode_{e['episode']:03d}.html\">{e['episode']}</a></td>"
        f"<td>{verdicts.get(e['episode'], '')}</td>"
        f"<td>{max(e['per_joint'].items(), key=lambda kv: kv[1]['peak_u'])[0]} "
        f"{max(v['peak_u'] for v in e['per_joint'].values()):.2f}</td>"
        f"<td>{' '.join(_firsts(e['first_near_s'])) or '-'}</td>"
        f"<td>{' '.join(_firsts(e['first_over_s'])) or '-'}</td>"
        f"<td>{e['wrench']['cap_ticks']}</td><td>{e['wrench']['peak_force_ratio']:.2f}</td>"
        f"<td>{e['wrench']['peak_moment_ratio']:.2f}</td></tr>" for e in eps)
    w = run["wrench"]
    bars = {"near": [per[n]["near_tick_pct"] for n in NAMES], "over": [per[n]["over_tick_pct"] for n in NAMES],
            "first": [per[n]["first_near_count"] for n in NAMES], "cap": [per[n]["cap_attributed_ticks"] for n in NAMES]}
    js = r"""
const B=BARS, css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const font={color:css('--ink2'),family:'system-ui,sans-serif',size:12};
const L=(y)=>({paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font,height:240,margin:{l:48,r:8,t:8,b:30},
  yaxis:{title:{text:y},gridcolor:css('--grid'),rangemode:'tozero'},bargap:0.35,barcornerradius:4});
const N=['J1','J2','J3','J4','J5','J6','J7'], cfg={displayModeBar:false,responsive:true};
Plotly.newPlot('b1',[{type:'bar',x:N,y:B.near,marker:{color:'#2a78d6'},hovertemplate:'%{x}: %{y:.3f}% of law ticks<extra></extra>'}],L('% law ticks near clamp'),cfg);
Plotly.newPlot('b2',[{type:'bar',x:N,y:B.over,marker:{color:css('--clamp')},hovertemplate:'%{x}: %{y:.3f}% of law ticks<extra></extra>'}],L('% law ticks over clamp'),cfg);
Plotly.newPlot('b3',[{type:'bar',x:N,y:B.first,marker:{color:'#2a78d6'},hovertemplate:'%{x}: first in %{y} episodes<extra></extra>'}],L('episodes where joint is first near'),cfg);
Plotly.newPlot('b4',[{type:'bar',x:N,y:B.cap,marker:{color:css('--cap')},hovertemplate:'%{x}: %{y} capped ticks<extra></extra>'}],L('wrench-cap ticks attributed'),cfg);
"""
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Joint saturation profile</title><style>{_CSS}</style>{_PLOTLY}</head><body><main>
<h1>Joint saturation profile</h1>
<p class="sub">{run_name} · {run['episodes']} episodes · {run['law_ticks']} law ticks.
Wrench capped on {w['cap_ticks']} ticks ({w['cap_tick_pct']:.3f}%; force {w['force_cap_ticks']}, moment {w['moment_cap_ticks']}),
in {w['episodes_capped']} of {run['episodes']} episodes.</p>
{_legend(near)}
<h2>Which joints run closest to their clamp</h2>
<div class="grid"><div class="card"><div id="b1"></div></div><div class="card"><div id="b2"></div></div>
<div class="card"><div id="b3"></div></div><div class="card"><div id="b4"></div></div></div>
<h2>Per joint, whole run</h2><div class="card">{_joint_table(per, cols)}</div>
<h2>Episodes</h2><div class="card scroll"><table><tr><th>episode</th><th>verdict</th><th>highest peak u</th>
<th>first near</th><th>first over</th><th>cap ticks</th><th>peak |F|/cap</th><th>peak |M|/cap</th></tr>{ep_rows}</table></div>
<script>const BARS={json.dumps(bars)};{js}</script></main></body></html>"""


_AGG_JS = r"""
const D=AGG, NJ=7, NEAR=D.near;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const RAMP=['#cde2fb','#9ec5f4','#6da7ec','#3987e5','#256abf','#184f95','#0d366b'];
function lerp(a,b,t){const p=x=>[1,3,5].map(i=>parseInt(x.slice(i,i+2),16));const A=p(a),B=p(b);
  return '#'+A.map((v,i)=>Math.round(v+(B[i]-v)*t).toString(16).padStart(2,'0')).join('');}
function ramp(u){const x=Math.max(0,Math.min(1,u))*(RAMP.length-1),i=Math.min(Math.floor(x),RAMP.length-2);
  return lerp(RAMP[i],RAMP[i+1],x-i);}
const font={color:css('--ink2'),family:'system-ui,sans-serif',size:12};
const base={paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font};
const cfg={displayModeBar:false,responsive:true};
const zmax=1.25, cs=[]; RAMP.forEach((c,i)=>cs.push([i/(RAMP.length-1)/zmax,c]));
cs.push([1/zmax+1e-6,css('--clamp')]); cs.push([1,css('--clamp')]);

// 1. One strip per joint: rows = episodes, x = time.
const strips=document.getElementById('strips');
for(let j=0;j<NJ;j++){
  const div=document.createElement('div'); div.className='card'; strips.appendChild(div);
  const h=document.createElement('div'); h.className='strip-title';
  h.textContent=`J${j+1} · max ${D.stats[j].max.toFixed(2)} · over clamp on ${D.stats[j].over.toFixed(2)}% of law ticks`;
  div.appendChild(h); const p=document.createElement('div'); div.appendChild(p);
  Plotly.newPlot(p,[{type:'heatmap',x:D.time,y:D.eplabels,z:D.u[j],zmin:0,zmax,colorscale:cs,
    showscale:j===0,colorbar:{title:{text:'u'},thickness:10,len:1.0,tickvals:[0,0.5,NEAR,1],ticktext:['0','0.5',NEAR.toFixed(2),'1 clamp']},
    hovertemplate:`J${j+1} · ep %{y} · t %{x:.2f}s<br>u %{z:.3f}<extra></extra>`,hoverongaps:false}],
    {...base,height:Math.max(140,14*D.eplabels.length+50),margin:{l:44,r:12,t:4,b:30},
     xaxis:{title:{text:j===NJ-1?'time since episode start (s)':''},gridcolor:css('--grid')},
     yaxis:{title:{text:'episode'},autorange:'reversed',type:'category',gridcolor:css('--grid'),tickfont:{size:9}}},cfg);
}

// 2. Pooled distribution of per-step peak u.
Plotly.newPlot('dist',[...Array(NJ).keys()].map(j=>({type:'box',y:D.pooled[j],name:`J${j+1}`,boxpoints:'outliers',
  marker:{color:'#2a78d6',size:3},line:{color:'#2a78d6',width:1.5},fillcolor:'rgba(42,120,214,0.15)',
  hovertemplate:`J${j+1} u %{y:.3f}<extra></extra>`})),
  {...base,height:320,showlegend:false,margin:{l:48,r:12,t:8,b:30},
   yaxis:{title:{text:'per-step peak u'},gridcolor:css('--grid'),rangemode:'tozero'},
   shapes:[{type:'line',xref:'paper',x0:0,x1:1,y0:1,y1:1,line:{color:css('--clamp'),width:1.5,dash:'dash'}},
           {type:'line',xref:'paper',x0:0,x1:1,y0:NEAR,y1:NEAR,line:{color:css('--muted'),width:1,dash:'dot'}}],
   annotations:[{xref:'paper',x:1,y:1,text:'clamp',showarrow:false,xanchor:'right',yanchor:'bottom',font:{color:css('--clamp')}}]},cfg);

// 3. Workspace map: every EE position, coloured by the chosen joint's u.
const lim=D.bounds, ax=(r,n)=>({range:r,title:{text:n},gridcolor:css('--grid'),color:css('--ink2'),backgroundcolor:'rgba(0,0,0,0)'});
function mapTraces(j){
  const u=D.ee_u[j], col=u.map(v=>v>1?css('--clamp'):ramp(v));
  const order=[...u.keys()].sort((a,b)=>u[a]-u[b]);   // hottest drawn last, on top
  const w=D.worst[j];
  return [
    {type:'scatter3d',mode:'markers',x:order.map(i=>D.ee[i][0]),y:order.map(i=>D.ee[i][1]),z:order.map(i=>D.ee[i][2]),
     marker:{size:order.map(i=>u[i]>1?4:2.5),color:order.map(i=>col[i])},
     customdata:order.map(i=>[D.ee_ep[i],D.ee_t[i],u[i]]),
     hovertemplate:`ep %{customdata[0]} · t %{customdata[1]:.2f}s<br>J${j+1} u %{customdata[2]:.3f}<extra></extra>`,showlegend:false},
    {type:'scatter3d',mode:'lines+markers',x:[0,...w.pts.map(p=>p[0])],y:[0,...w.pts.map(p=>p[1])],z:[0,...w.pts.map(p=>p[2])],
     line:{color:css('--muted'),width:8},marker:{size:4,color:css('--muted')},hoverinfo:'skip',showlegend:false},
    {type:'scatter3d',mode:'markers+text',x:[w.pts[j][0]],y:[w.pts[j][1]],z:[w.pts[j][2]],
     text:[`J${j+1} worst: u ${w.u.toFixed(2)} (ep ${w.ep}, ${w.t.toFixed(1)}s)`],textposition:'top center',
     textfont:{color:css('--ink'),size:11},marker:{size:10,color:w.u>1?css('--clamp'):ramp(w.u),line:{color:css('--surface'),width:2}},
     hoverinfo:'skip',showlegend:false}];
}
const lay={...base,margin:{l:0,r:0,t:0,b:0},height:520,uirevision:'keep',
  scene:{xaxis:ax(lim[0],'x (m)'),yaxis:ax(lim[1],'y (m)'),zaxis:ax(lim[2],'z (m)'),aspectmode:'cube',camera:{eye:{x:1.4,y:-1.4,z:0.8}}}};
const btns=document.getElementById('jsel');
function pick(j){ Plotly.react('map',mapTraces(j),lay,cfg);
  [...btns.children].forEach((b,i)=>b.setAttribute('aria-pressed',i===j)); }
for(let j=0;j<NJ;j++){const b=document.createElement('button');b.textContent=`J${j+1}`;b.onclick=()=>pick(j);btns.appendChild(b);}
pick(D.default_joint);
"""


def aggregate_html(d, eps: list[dict], run: dict, verdicts: dict, run_name: str, near: float) -> str:
    """Every episode on one self-contained page (plotly inlined)."""
    from plotly.offline import get_plotlyjs
    keys = _episodes(d)
    fps = float(d["control_fps"])
    n_max = max(len(d[f"peak_{k}"]) for k in keys)
    u = np.full((J, len(keys), n_max), np.nan)
    ee, ee_u, ee_ep, ee_t = [], [], [], []
    worst = [{"u": -1.0} for _ in range(J)]
    for r, k in enumerate(keys):
        peak = d[f"peak_{k}"].astype(np.float64)[:, :J]
        u[:, r, :len(peak)] = peak.T
        chain = np.stack([fk_chain(qi) for qi in d[f"q_{k}"].astype(np.float64)])
        pts = chain[:, :, :3, 3]
        ee.append(pts[:, J]); ee_u.append(peak); ee_ep += [int(k)] * len(peak)
        ee_t.append(d[f"time_{k}"])
        for j in range(J):
            i = int(np.argmax(peak[:, j]))
            if peak[i, j] > worst[j]["u"]:
                worst[j] = {"u": float(peak[i, j]), "ep": int(k), "t": float(d[f"time_{k}"][i]),
                            "pts": np.round(pts[i], 4).tolist()}
    ee, ee_u, ee_t = np.concatenate(ee), np.concatenate(ee_u), np.concatenate(ee_t)
    allp = np.concatenate([ee, np.zeros((1, 3))])
    lo, hi = allp.min(0), allp.max(0)
    c, half = (lo + hi) / 2, float((hi - lo).max()) / 2 + 0.1
    per = run["per_joint"]
    rnd = lambda a: np.where(np.isnan(a), None, np.round(a, 3)).tolist()  # noqa: E731
    data = {
        "near": near, "time": np.round(np.arange(n_max) / fps, 3).tolist(),
        "eplabels": [str(int(k)) for k in keys],
        "u": [rnd(u[j]) for j in range(J)],
        "pooled": [np.round(ee_u[:, j], 3).tolist() for j in range(J)],
        "ee": np.round(ee, 4).tolist(), "ee_u": [np.round(ee_u[:, j], 3).tolist() for j in range(J)],
        "ee_ep": ee_ep, "ee_t": np.round(ee_t, 2).tolist(), "worst": worst,
        "stats": [{"max": per[n]["peak_u_max"], "over": per[n]["over_tick_pct"]} for n in NAMES],
        "default_joint": int(np.argmax([per[n]["over_tick_pct"] + per[n]["near_tick_pct"] for n in NAMES])),
        "bounds": [[float(c[i] - half), float(c[i] + half)] for i in range(3)],
    }
    w = run["wrench"]
    cols = [("peak_u_max", "max peak u", ".3f"), ("peak_u_median", "median ep. peak u", ".3f"),
            ("near_tick_pct", "% ticks near", ".3f"), ("over_tick_pct", "% ticks over", ".3f"),
            ("episodes_near", "episodes near", "d"), ("episodes_over", "episodes over", "d"),
            ("first_near_count", "first near (eps)", "d"), ("first_over_count", "first over (eps)", "d"),
            ("cap_attributed_ticks", "cap ticks attributed", "d")]
    ep_rows = "".join(
        f"<tr><td>{e['episode']}</td><td>{verdicts.get(e['episode'], '')}</td>"
        + "".join(f"<td>{e['per_joint'][n]['peak_u']:.2f}</td>" for n in NAMES)
        + f"<td>{' '.join(_firsts(e['first_over_s'])) or '-'}</td><td>{e['wrench']['cap_ticks']}</td></tr>"
        for e in eps)
    css = _CSS + (".strips{display:grid;gap:8px}.strip-title{font-weight:600;font-size:13px;margin:0 0 2px 4px}"
                  "#jsel{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}"
                  "#jsel button[aria-pressed=true]{background:var(--ink);color:var(--surface)}")
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Saturation, all episodes</title><style>{css}</style><script>{get_plotlyjs()}</script></head><body><main>
<h1>Joint saturation, all episodes</h1>
<p class="sub">{run_name} · {run['episodes']} episodes · {run['law_ticks']} law ticks (500 Hz).
Wrench capped on {w['cap_ticks']} ticks ({w['cap_tick_pct']:.3f}%; force {w['force_cap_ticks']}, moment {w['moment_cap_ticks']}),
in {w['episodes_capped']} of {run['episodes']} episodes. Every value is a policy step's peak over its 25 law ticks.</p>
{_legend(near)}
<h2>Utilisation over time, one row per episode</h2>
<div id="strips" class="strips"></div>
<h2>Spread of per-step peak utilisation, all steps pooled</h2>
<div class="card"><div id="dist"></div></div>
<h2>Where in the workspace each joint saturates</h2>
<p class="sub">Every end-effector position from every episode, coloured by the chosen joint's u. The grey arm is
the pose at that joint's worst step.</p>
<div class="card"><div id="jsel"></div><div id="map"></div></div>
<h2>Per joint, whole run</h2><div class="card">{_joint_table(per, cols)}</div>
<h2>Per episode, peak u</h2><div class="card scroll"><table><tr><th>episode</th><th>verdict</th>
{''.join(f'<th>{n}</th>' for n in NAMES)}<th>first over</th><th>cap ticks</th></tr>{ep_rows}</table></div>
<script>const AGG={json.dumps(data, separators=(',', ':'))};{_AGG_JS}</script></main></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default <run_dir>/saturation")
    a = ap.parse_args()
    src = a.run_dir / "joint_saturation.npz"
    if not src.exists():
        sys.exit(f"{src} not found: this run predates the saturation profile, or its NUC was not redeployed")
    d = np.load(src)
    near = float(d["near_fraction"])
    out = a.out or a.run_dir / "saturation"
    out.mkdir(parents=True, exist_ok=True)
    from plotly.offline import get_plotlyjs
    (out / "plotly.min.js").write_text(get_plotlyjs())
    verdicts = {}
    if (a.run_dir / "episodes.jsonl").exists():
        for line in (a.run_dir / "episodes.jsonl").read_text().splitlines():
            r = json.loads(line)
            verdicts[int(r["episode"])] = r.get("verdict", "")
    eps = []
    for k in _episodes(d):
        st = episode_stats(d, k, near)
        eps.append(st)
        (out / f"episode_{k}.html").write_text(
            episode_html(d, k, st, verdicts.get(int(k), ""), a.run_dir.name))
    run = run_summary(eps)
    limits = {n: d[n].tolist() for n in ("joint_torque_nm", "ee_force_max_n", "ee_moment_max_nm",
                                          "near_fraction", "window_law_ticks", "control_fps")}
    (out / "summary.json").write_text(json.dumps({"limits": limits, "run": run, "episodes": eps}, indent=1))
    (out / "index.html").write_text(index_html(run, eps, verdicts, a.run_dir.name, near))
    (out / "all_episodes.html").write_text(aggregate_html(d, eps, run, verdicts, a.run_dir.name, near))
    print(f"{len(eps)} episodes -> {out}/index.html")
    print(f"all episodes on one page (self-contained) -> {out}/all_episodes.html")
    for n in NAMES:
        p = run["per_joint"][n]
        print(f"  {n}: max peak u {p['peak_u_max']:.3f}  near {p['near_tick_pct']:.3f}%  "
              f"over {p['over_tick_pct']:.3f}%  first-near in {p['first_near_count']} eps  "
              f"cap ticks {p['cap_attributed_ticks']}")
    w = run["wrench"]
    print(f"  wrench cap: {w['cap_ticks']} ticks ({w['cap_tick_pct']:.3f}%), "
          f"force {w['force_cap_ticks']}, moment {w['moment_cap_ticks']}")


if __name__ == "__main__":
    main()
