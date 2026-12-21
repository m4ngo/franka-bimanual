"""The stdout table of `python -m viz summary`, as the old summary script printed it.

Success rate and time-to-success lead. Time is over SUCCESSES only: a failure's
duration is the timeout and says nothing about how fast a method is. Sim runs also
show the wrist force as eval_fast.py reports it: each episode's mean, p95 and max |F|,
averaged over episodes, in newtons.
"""

from __future__ import annotations

import json
from pathlib import Path

from viz.summary import read_jsonl

FORCE_HEAD = "|F| N avg/p95/max"

Item = tuple[Path, dict]          # (run folder, manifest)


def _fmt(value, spec="", dash="-"):
    return dash if value is None else format(value, spec)


def _force(f: dict | None) -> str:
    return "-" if not f else f"{f['mean']:.1f}/{f['p95']:.0f}/{f['max']:.0f}"


def comparison_env(doc: dict) -> str | None:
    """The run's multi-fast comparison_env stamp as one comparable string; None for a
    run from before the stamp (or from the arm)."""
    env = (doc.get("environment") or {}).get("comparison_env")
    return None if env is None else json.dumps(env, sort_keys=True)


def render_sweep(sweep: str, items: list[Item]) -> None:
    """One row per backend and suite: the sweep pooled, which is the comparison.
    A backend that ran several suites also gets a row pooling all of them."""
    from rollouts.baselines.run_record import force_summary, osc_text

    groups: dict[tuple[str, str], list[Item]] = {}
    for path, doc in items:
        key = (doc.get("run", {}).get("method", "?"), (doc.get("environment") or {}).get("suite") or "-")
        groups.setdefault(key, []).append((path, doc))
    rows = []
    for method in sorted({m for m, _ in groups}):
        suites = sorted(u for m, u in groups if m == method)
        rows += [(method, u, groups[(method, u)]) for u in suites]
        if len(suites) > 1:
            rows.append((method, "all", [i for u in suites for i in groups[(method, u)]]))
    print(f"\n{sweep} -- pooled over tasks")
    head = (f"  {'method':<10} {'suite':<10} {'tasks':>5} {'eps':>5} {'ok':>5} {'rate':>6} "
            f"{'mean median s':>14} {FORCE_HEAD:>17}  notes")
    print(head)
    print("  " + "-" * (len(head) - 2))
    for method, suite, group in rows:
        docs = [d for _, d in group]
        eps = sum(d["summary"].get("episodes") or 0 for d in docs)
        ok = sum(d["summary"].get("successes") or 0 for d in docs)
        meds = [d["summary"]["median_time_to_success_s"] for d in docs
                if d["summary"].get("median_time_to_success_s") is not None]
        speeds = {d.get("parameters", {}).get("speed_up_times") for d in docs}
        speeds.discard(None)
        notes = f"{speeds.pop()}x" if len(speeds) == 1 else ""
        oscs = {osc_text(d.get("environment")) for d in docs}
        if len(oscs) == 1 and (osc := oscs.pop()):
            notes = ", ".join(n for n in (notes, osc) if n)
        force = force_summary([e for p, _ in group for e in read_jsonl(p / "episodes.jsonl")])
        print(f"  {method:<10} {suite:<10} {len(docs):>5} {eps:>5} {ok:>5} "
              f"{_fmt(ok / eps if eps else None, '.1%'):>6} "
              f"{_fmt(sum(meds) / len(meds) if meds else None, '.2f'):>14} "
              f"{_force(force):>17}  {notes}")


def render_task(task: str, items: list[Item]) -> None:
    from rollouts.baselines.run_record import osc_text
    from rollouts.libero_sim.sim_env import tag_index

    # A LIBERO task is filed by index (libero_10/task_2), which names nothing.
    language = ((items[0][1] or {}).get("environment") or {}).get("language")
    tagged = tag_index(task.rsplit("__", 1)[-1]) is not None
    print(f"\n{task}" + (f"  {language}" if tagged and language else ""))
    head = (f"  {'run':<26} {'method':<10} {'eps':>4} {'ok':>4} {'rate':>6} "
            f"{'median s':>9} {'mean s':>8} {FORCE_HEAD:>17}  {'status':<12} notes")
    print(head)
    print("  " + "-" * (len(head) - 2))
    envs: dict[str, str] = {}
    for run, doc in items:
        s, r = doc.get("summary") or {}, doc.get("run") or {}
        params = doc.get("parameters") or {}
        notes = []
        if params.get("exec_fps"):
            notes.append(f"{params['exec_fps']:.0f}Hz")
        if params.get("speed_up_times", 1.0) not in (None, 1.0):
            notes.append(f"{params['speed_up_times']}x")
        if params.get("precision_modulation"):
            notes.append("precision")
        if params.get("eag"):
            notes.append("eag")
        if osc := osc_text(doc.get("environment")):
            notes.append(f"[{osc}]")
        if (doc.get("policy") or {}).get("residual_enabled") is False:
            notes.append("base-only")
        if s.get("aborted_episodes"):
            notes.append(f"{s['aborted_episodes']} aborted")
        if (doc.get("git") or {}).get("dirty"):
            notes.append("dirty-tree")
        if (env := comparison_env(doc)) is not None:
            notes.append(f"env {envs.setdefault(env, chr(ord('A') + len(envs)))}")
        print(f"  {doc.get('run_id') or run.name:<26} {r.get('method', '?'):<10} "
              f"{_fmt(s.get('episodes')):>4} {_fmt(s.get('successes')):>4} "
              f"{_fmt(s.get('success_rate'), '.0%'):>6} "
              f"{_fmt(s.get('median_time_to_success_s'), '.2f'):>9} "
              f"{_fmt(s.get('mean_time_to_success_s'), '.2f'):>8} "
              f"{_force(s.get('ee_force_n')):>17}  "
              f"{doc.get('status') or '?':<12} {' '.join(notes)}")
    if len(envs) > 1:
        print("  NOT COMPARABLE: these runs ran in different environments:")
        for env, tag in envs.items():
            print(f"    env {tag}: {env}")
