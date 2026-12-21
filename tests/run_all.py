#!/usr/bin/env python3
"""Run every offline check under tests/*_tests/, each as its own process.

  python tests/run_all.py                  # everything
  python tests/run_all.py --layer config   # one layer (repeatable)
  python tests/run_all.py --list           # the registry and which needs are met
  python tests/run_all.py -v               # print every check's output when it finishes
  python tests/run_all.py --jobs 1         # one check at a time (default: min(CPUs, 4))
  python tests/run_all.py --strict         # a SKIP also makes the exit code 1

A check whose needs are missing is SKIPped with the reason, never passed. A check
that exits 77 is a SKIP too; its `SKIP: ` lines are the reason. A test_*.py /
check_*.py file under tests/*_tests/ that is not in REGISTRY below FAILs, so a new
check cannot be left out. Exit code 1 if anything failed (with --strict, or skipped).

Standard library only, Python 3.10+.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
MULTIFAST_MARKER = ROOT / "sysid" / "multi-fast" / "robosuite" / "robosuite" / "__init__.py"
LAYER_ORDER = ("repo", "config", "control", "calibration", "policy", "rollouts", "sysid", "viz", "runs")
DEFAULT_TIMEOUT = 600
TAIL_LINES = 40
SKIP_EXIT = 77  # a check that skips itself exits with this and prints `SKIP: <reason>` lines
SKIP_LINES = 3
DEFAULT_JOBS = min(os.cpu_count() or 1, 4)
BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
# LIBERO's config.yaml keys the sim check reads (utils/envs/libero.py and LIBERO itself).
LIBERO_KEYS = ("benchmark_root", "bddl_files", "init_states", "assets")

# A need is a tuple: ("module", name), ("submodule",), ("interpreter", path),
# ("path", "~/..." or repo-relative[, reason]) or ("libero_config",).


def mod(*names: str) -> list[tuple]:
    return [("module", n) for n in names]


SUBMODULE = [("submodule",)]
# Everything `import lerobot_robot_bimanual_franka` pulls in at module top: its
# __init__ imports lerobot and rpyc, the config loader needs yaml.
ROBOT_PKG = mod("numpy", "scipy", "yaml", "lerobot", "rpyc")
LIBERO_PY = "sysid/multi-fast/.venv/bin/python"
# reach_residual.py puts this submodule folder on sys.path; the pip package lacks FAST.
SB3 = ("path", "sysid/multi-fast/stable-baselines3/stable_baselines3/__init__.py",
       "needs the sysid/multi-fast/stable-baselines3 submodule checked out")


@dataclass
class Entry:
    layer: str
    file: str  # relative to tests/<layer>_tests/
    needs: list = field(default_factory=list)
    args: list = field(default_factory=list)  # "{tmp}" is the shared temp dir
    timeout: int = DEFAULT_TIMEOUT
    interpreter: str | None = None  # path relative to the repo; None = sys.executable
    after: str | None = None  # "layer/file" without .py that must pass first
    serial: bool = False  # fixed ports or wall-clock timing: runs alone, after every other check

    @property
    def key(self) -> str:
        return f"{self.layer}/{self.file}"

    @property
    def path(self) -> Path:
        return TESTS / f"{self.layer}_tests" / self.file


REGISTRY = [
    Entry("repo", "check_layout.py"),
    Entry("repo", "check_doc_refs.py"),
    Entry("repo", "check_setup_workstation.py"),
    Entry("config", "test_config.py", mod("yaml", "numpy", "scipy")),
    Entry("control", "test_osc_stack.py", SUBMODULE + ROBOT_PKG, timeout=1200),
    Entry("control", "test_spacemouse_action.py", SUBMODULE + ROBOT_PKG + mod("pyspacemouse"), timeout=1200),
    Entry("control", "test_grippers.py", ROBOT_PKG),
    Entry("control", "check_osc_parity.py", SUBMODULE + ROBOT_PKG),
    Entry("control", "check_osc_e2e.py", SUBMODULE + ROBOT_PKG),
    Entry("calibration", "test_camera_calibration_math.py", mod("cv2", "numpy", "scipy", "yaml")),
    Entry("policy", "test_policy_helpers.py"),
    Entry("policy", "test_policy_common.py", SUBMODULE + ROBOT_PKG + mod("h5py")),
    Entry("rollouts", "test_force_log.py", mod("numpy")),
    Entry("rollouts", "test_sail_schedule.py", mod("numpy", "scipy")),
    Entry("rollouts", "check_reach_workspace.py", ROBOT_PKG, args=["--arm", "right", "-n", "20000"]),
    Entry("rollouts", "check_real_reach_offline.py", SUBMODULE + ROBOT_PKG + mod("h5py"),
          args=["-n", "20", "--out", "{tmp}"]),
    Entry("rollouts", "check_baseline_rollout_offline.py",
          ROBOT_PKG + mod("zmq", "cv2", "pandas", "pyspacemouse"), timeout=1200, serial=True),
    Entry("rollouts", "check_residual_executor_offline.py",
          SUBMODULE + ROBOT_PKG + [SB3]
          + mod("torch", "zmq", "cv2", "pandas", "plotly", "omegaconf", "h5py", "pyspacemouse"),
          serial=True),
    Entry("rollouts", "check_libero_sim_rollout.py",
          [("interpreter", LIBERO_PY), ("path", "~/libero_data")]
          + SUBMODULE + mod("h5py", "numpy", "cv2", "scipy", "zmq", "yaml") + [("libero_config",)],
          args=["--task", "9"], timeout=1800, interpreter=LIBERO_PY),
    Entry("sysid", "test_identify_bias.py", ROBOT_PKG),
    Entry("sysid", "test_identify_payload.py", ROBOT_PKG),
    Entry("sysid", "test_excite_panda.py",
          SUBMODULE + mod("numpy", "yaml", "cv2", "h5py", "tqdm", "plotly", "scipy")),
    Entry("sysid", "test_panda_traj.py", mod("numpy")),
    Entry("sysid", "test_leading_trim.py", SUBMODULE + ROBOT_PKG + mod("h5py")),
    Entry("sysid", "test_sysid_pages.py", SUBMODULE + mod("numpy", "scipy", "plotly", "h5py")),
    Entry("viz", "check_reach_compare_offline.py",
          SUBMODULE + ROBOT_PKG + mod("plotly", "h5py"), args=["{tmp}"],
          after="rollouts/check_real_reach_offline"),
    Entry("viz", "test_episode_page.py", SUBMODULE + mod("numpy", "scipy", "plotly", "h5py")),
    Entry("viz", "test_summary_sheet.py", mod("numpy")),
    Entry("viz", "test_theme.py"),
    Entry("viz", "test_convert.py", SUBMODULE + mod("numpy", "scipy", "pandas", "h5py")),
    Entry("viz", "test_package.py", SUBMODULE + mod("numpy", "scipy", "h5py", "plotly")),
    Entry("viz", "test_viz_cli.py", mod("numpy")),
    Entry("viz", "test_episode_files.py", SUBMODULE + mod("numpy", "h5py")),
    Entry("viz", "test_viz_geometry.py", mod("numpy", "scipy", "yaml")),
    Entry("viz", "test_sysid_errors.py", mod("numpy", "scipy", "plotly", "yaml")),
    Entry("runs", "check_runs_offline.py"),
]


def child_env(jobs: int = 1) -> dict:
    parts = [str(ROOT), str(ROOT / "config" / "franka_config")]
    parts += [str(p) for p in sorted((ROOT / "robot").glob("*")) if p.is_dir()]
    if os.environ.get("PYTHONPATH"):
        parts.append(os.environ["PYTHONPATH"])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if jobs > 1:  # parallel numpy checks must not each spawn a thread per core
        for v in BLAS_VARS:
            env.setdefault(v, "1")
    return env


def interpreter_of(e: Entry) -> str:
    return str(ROOT / e.interpreter) if e.interpreter else sys.executable


def expand(p: str) -> Path:
    return Path(os.path.expanduser(p)) if p.startswith("~") else ROOT / p


PROBE = (
    "import importlib.util, json, sys\n"
    "names = json.loads(sys.argv[1])\n"
    "out = {}\n"
    "for n in names:\n"
    "    try:\n"
    "        out[n] = importlib.util.find_spec(n) is not None\n"
    "    except Exception:\n"
    "        out[n] = False\n"
    "print(json.dumps(out))\n"
)


def probe_modules(entries: list[Entry], env: dict) -> dict:
    """{interpreter: {module: found}}, one child per interpreter.

    A probe that cannot run is stored as {"__error__": reason}."""
    wanted: dict[str, set] = {}
    for e in entries:
        for n in e.needs:
            if n[0] == "module":
                wanted.setdefault(interpreter_of(e), set()).add(n[1])
    found: dict[str, dict] = {}
    for py, names in wanted.items():
        if not Path(py).exists():
            found[py] = {}  # the interpreter need reports it
            continue
        try:
            r = subprocess.run([py, "-c", PROBE, json.dumps(sorted(names))], env=env,
                               capture_output=True, text=True, timeout=120, cwd=ROOT)
            if r.returncode != 0:
                tail = (r.stderr.strip().splitlines() or ["no output"])[-1]
                found[py] = {"__error__": f"exit {r.returncode}: {tail}"}
            else:
                found[py] = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception as exc:  # noqa: BLE001
            found[py] = {"__error__": f"{type(exc).__name__}: {exc}"}
    return found


def libero_config_problem() -> str | None:
    """Why LIBERO's config would fail the sim check, or None when it is fine.

    Same lookup as sysid/multi-fast/LIBERO/libero/libero/__init__.py: the file is
    $LIBERO_CONFIG_PATH/config.yaml, else ~/.libero/config.yaml. Read by hand (the
    runner is stdlib only); only the keys in LIBERO_KEYS are checked."""
    cfg_dir = os.environ.get("LIBERO_CONFIG_PATH") or os.path.expanduser("~/.libero")
    cfg = Path(cfg_dir) / "config.yaml"
    here = ROOT / "sysid" / "multi-fast" / "LIBERO"
    if not cfg.is_file():
        return f"LIBERO has no config at {cfg}; run LIBERO once in sysid/multi-fast/.venv to create it"
    values: dict[str, str] = {}
    try:
        for raw in cfg.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, sep, val = line.partition(":")
            if not sep or not key.strip() or key != key.lstrip():
                return f"LIBERO's config {cfg} could not be read as 'key: value' lines (at: {line[:60]})"
            values[key.strip()] = val.strip().strip("'\"")
    except (OSError, UnicodeDecodeError) as exc:
        return f"LIBERO's config {cfg} could not be read ({type(exc).__name__}: {exc})"
    for key in LIBERO_KEYS:
        if key not in values:
            return f"LIBERO's config {cfg} has no {key} entry; point it under {here}/"
        if not Path(os.path.expanduser(values[key])).exists():
            return (f"LIBERO's config {cfg} has {key}: {values[key]}, which does not exist; "
                    f"point it under {here}/")
    return None


def missing_need(e: Entry, found: dict) -> str | None:
    """The first unmet need in plain words, or None."""
    for n in e.needs:
        kind = n[0]
        if kind == "module":
            probe = found.get(interpreter_of(e), {})
            if "__error__" in probe:
                return f"the module probe failed ({probe['__error__']}), so '{n[1]}' could not be checked"
            if not probe.get(n[1], False):
                return f"needs the Python module '{n[1]}' (not installed)"
        elif kind == "submodule":
            if not MULTIFAST_MARKER.is_file():
                return "needs the sysid/multi-fast submodule checked out"
        elif kind == "interpreter":
            if not os.access(expand(n[1]), os.X_OK):
                return f"needs the interpreter {n[1]} (not found)"
        elif kind == "path":
            if not expand(n[1]).exists():
                return n[2] if len(n) > 2 else f"needs {n[1]} (not found)"
        elif kind == "libero_config":
            problem = libero_config_problem()
            if problem:
                return problem
    return None


def describe_needs(e: Entry) -> str:
    out = []
    for n in e.needs:
        out.append({"module": lambda: n[1], "submodule": lambda: "sysid/multi-fast",
                    "interpreter": lambda: f"python:{n[1]}", "path": lambda: n[1],
                    "libero_config": lambda: "LIBERO config"}[n[0]]())
    return ", ".join(out) or "nothing"


def unregistered(layers: list[str] | None) -> list[str]:
    """Unregistered test_*/check_* files; layers=None scans every tests/*_tests folder."""
    known = {e.path.resolve() for e in REGISTRY}
    out = []
    for d in sorted(TESTS.glob("*_tests")):
        if layers is not None and d.name[: -len("_tests")] not in layers:
            continue
        for f in sorted(d.glob("*.py")):
            if (f.name.startswith("test_") or f.name.startswith("check_")) and f.resolve() not in known:
                out.append(f"{d.name[:-len('_tests')]}/{f.name}")
    return out




LIVE: set = set()  # running check processes, so Ctrl-C can kill every group
LIVE_LOCK = threading.Lock()


def kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        proc.kill()


def skip_reason(lines: list[str]) -> str:
    reasons = [ln.strip()[len("SKIP:"):].strip() for ln in lines if ln.strip().startswith("SKIP:")]
    return "; ".join(r for r in reasons[:SKIP_LINES] if r) or "the check reported a skip"


def run_entry(e: Entry, env: dict, tmp: str) -> tuple[str, float, list[str], str]:
    """Run one check; (PASS|FAIL|SKIP, seconds, output lines, reason). Prints nothing."""
    cmd = [interpreter_of(e), str(e.path)] + [a.replace("{tmp}", tmp) for a in e.args]
    lines: list[str] = []
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace",
                            start_new_session=True)
    with LIVE_LOCK:
        LIVE.add(proc)
    timed_out = []

    def kill():
        timed_out.append(True)
        kill_group(proc)

    timer = threading.Timer(e.timeout, kill)
    timer.start()
    try:
        for line in proc.stdout:
            lines.append(line.rstrip("\n"))
        proc.wait()
    finally:
        timer.cancel()
        with LIVE_LOCK:
            LIVE.discard(proc)
    secs = time.time() - t0
    if timed_out:
        return "FAIL", secs, lines, f"timed out after {e.timeout} s"
    if proc.returncode == 0:
        return "PASS", secs, lines, ""
    if proc.returncode == SKIP_EXIT:
        return "SKIP", secs, lines, skip_reason(lines)
    return "FAIL", secs, lines, f"exit code {proc.returncode}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", action="append", default=[], metavar="NAME",
                    help="run only this layer (repeatable): " + ", ".join(LAYER_ORDER))
    ap.add_argument("--list", action="store_true", help="print the registry and each need's state; run nothing")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every check's output when it finishes")
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS, metavar="N",
                    help=f"checks to run at once (default {DEFAULT_JOBS}; 1 runs them one at a time)")
    ap.add_argument("--strict", action="store_true", help="exit 1 when any check is skipped, not only on a failure")
    a = ap.parse_args()
    a.jobs = max(1, a.jobs)

    for l in a.layer:
        if l not in LAYER_ORDER:
            ap.error(f"unknown layer {l!r}; choose from {', '.join(LAYER_ORDER)}")
    layers = a.layer or list(LAYER_ORDER)
    order = {l: i for i, l in enumerate(LAYER_ORDER)}
    ordered = sorted(REGISTRY, key=lambda e: order[e.layer])  # stable: registry order inside a layer
    selected = [e for e in ordered if e.layer in layers]

    byfile = {e.key: e for e in REGISTRY}
    # Everything to run: the selection plus any prerequisite outside it (run, not reported).
    to_run: list[Entry] = []
    for e in selected:
        pre = byfile.get(e.after + ".py") if e.after else None
        for x in (pre, e):
            if x is not None and x not in to_run:
                to_run.append(x)

    env = child_env(a.jobs)
    found = probe_modules(to_run, env)
    bad = unregistered(a.layer or None)

    if a.list:
        for e in selected:
            why = missing_need(e, found)
            state = "met" if why is None else f"NOT MET: {why}"
            print(f"{e.key}  needs: {describe_needs(e)}  [{state}]")
        for u in bad:
            print(f"{u}  NOT REGISTERED in run_all.py")
        return 0

    tmp = tempfile.mkdtemp(prefix="run_all_")
    results: dict[str, str] = {}  # key -> PASS / FAIL / SKIP; written by this thread only
    reasons: dict[str, str] = {}
    shown = {e.key for e in selected}

    def finish(e: Entry, outcome: str, secs: float, lines: list[str], reason: str) -> None:
        results[e.key] = outcome
        reasons[e.key] = reason
        if e.key not in shown:
            if outcome != "PASS":
                print(f"      (prerequisite {e.key}: {outcome}, {reason})", flush=True)
            return
        if outcome == "SKIP":
            out = f"SKIP  {e.key}  ({reason})"
        else:
            out = f"{outcome:4}  {e.key}  {secs:.1f}s" + (f"  ({reason})" if reason else "")
        shown_lines = lines if a.verbose else (lines[-TAIL_LINES:] if outcome == "FAIL" else [])
        # one print per check, so output from two checks never interleaves
        print("\n".join([out] + ["    " + ln for ln in shown_lines]), flush=True)

    def blocked_by(e: Entry) -> str | None:
        why = missing_need(e, found)
        if why is None and e.after:
            pre = byfile[e.after + ".py"]
            if results[pre.key] != "PASS":
                why = f"needs {pre.file.removesuffix('.py')} to pass first"
        return why

    remaining = list(to_run)
    running: dict = {}  # future -> Entry
    pool = cf.ThreadPoolExecutor(max_workers=a.jobs)
    try:
        while remaining or running:
            for e in list(remaining):
                if e.after and byfile[e.after + ".py"].key not in results:
                    continue  # its prerequisite has not finished
                why = blocked_by(e)
                if why is not None:
                    remaining.remove(e)
                    finish(e, "SKIP", 0.0, [], why)
                    continue
                others = [x for x in remaining if x is not e and not x.serial]
                if e.serial and (running or others):
                    continue  # runs alone, after every non-serial check
                if len(running) < a.jobs and not any(x.serial for x in running.values()):
                    remaining.remove(e)
                    running[pool.submit(run_entry, e, env, tmp)] = e
            if not running:
                for e in remaining:  # nothing can start: a prerequisite never ran
                    results[e.key] = "SKIP"
                    reasons[e.key] = f"needs {e.after} to pass first"
                    if e.key in shown:
                        print(f"SKIP  {e.key}  ({reasons[e.key]})", flush=True)
                remaining.clear()
                break
            done, _ = cf.wait(running, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                finish(running.pop(fut), *fut.result())
    except KeyboardInterrupt:
        with LIVE_LOCK:
            for proc in list(LIVE):
                kill_group(proc)
        pool.shutdown(wait=False, cancel_futures=True)
        print("\ninterrupted; running checks killed", flush=True)
        return 130
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(tmp, ignore_errors=True)

    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    skips: dict[str, list[str]] = {}
    for e in selected:  # registry / layer order, whatever order the checks finished in
        counts[results[e.key]] += 1
        if results[e.key] == "SKIP":
            skips.setdefault(reasons[e.key], []).append(e.key)
    for u in bad:
        counts["FAIL"] += 1
        print(f"FAIL  {u}  (not registered in run_all.py)")

    print()
    summary = f"{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped"
    if a.strict and counts["SKIP"]:
        summary += " (strict: skips count as failures)"
    print(summary)
    if skips:
        print("Skipped, by reason:")
        for why, keys in sorted(skips.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            print(f"  {why} ({len(keys)}):")
            for k in keys:
                print(f"    {k}")
    return 1 if counts["FAIL"] or (a.strict and counts["SKIP"]) else 0


if __name__ == "__main__":
    sys.exit(main())
