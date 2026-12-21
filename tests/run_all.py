#!/usr/bin/env python3
"""Run every offline check under tests/*_tests/, each as its own process.

  python tests/run_all.py                  # everything
  python tests/run_all.py --layer config   # one layer (repeatable)
  python tests/run_all.py --list           # the registry and which needs are met
  python tests/run_all.py -v               # stream every check's output

A check whose needs are missing is SKIPped with the reason, never passed. A
test_*.py / check_*.py file under tests/*_tests/ that is not in REGISTRY below
FAILs, so a new check cannot be left out. Exit code 1 if anything failed.

Standard library only, Python 3.10+.
"""

from __future__ import annotations

import argparse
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

# A need is a tuple: ("module", name), ("submodule",), ("interpreter", path) or ("path", "~/...").


def mod(*names: str) -> list[tuple]:
    return [("module", n) for n in names]


SUBMODULE = [("submodule",)]
# Everything `import lerobot_robot_bimanual_franka` pulls in at module top: its
# __init__ imports lerobot and rpyc, the config loader needs yaml.
ROBOT_PKG = mod("numpy", "scipy", "yaml", "lerobot", "rpyc")
LIBERO_PY = "sysid/multi-fast/.venv/bin/python"


@dataclass
class Entry:
    layer: str
    file: str  # relative to tests/<layer>_tests/
    needs: list = field(default_factory=list)
    args: list = field(default_factory=list)  # "{tmp}" is the shared temp dir
    timeout: int = DEFAULT_TIMEOUT
    interpreter: str | None = None  # path relative to the repo; None = sys.executable
    after: str | None = None  # "layer/file" without .py that must pass first

    @property
    def key(self) -> str:
        return f"{self.layer}/{self.file}"

    @property
    def path(self) -> Path:
        return TESTS / f"{self.layer}_tests" / self.file


REGISTRY = [
    Entry("repo", "check_layout.py"),
    Entry("repo", "check_doc_refs.py", SUBMODULE),
    Entry("config", "test_config.py", mod("yaml", "numpy", "scipy")),
    Entry("control", "test_osc_stack.py", SUBMODULE + ROBOT_PKG, timeout=1200),
    Entry("control", "test_spacemouse_action.py", SUBMODULE + ROBOT_PKG + mod("pyspacemouse"), timeout=1200),
    Entry("control", "test_grippers.py", ROBOT_PKG),
    Entry("control", "check_osc_parity.py", SUBMODULE + ROBOT_PKG),
    Entry("control", "check_osc_e2e.py", SUBMODULE + ROBOT_PKG),
    Entry("calibration", "test_camera_calibration_math.py", mod("cv2", "numpy", "scipy", "yaml")),
    Entry("policy", "test_policy_helpers.py"),
    Entry("rollouts", "check_reach_workspace.py", ROBOT_PKG, args=["--arm", "right", "-n", "20000"]),
    Entry("rollouts", "check_real_reach_offline.py", SUBMODULE + ROBOT_PKG + mod("h5py"),
          args=["-n", "20", "--out", "{tmp}"]),
    Entry("rollouts", "check_baseline_rollout_offline.py",
          ROBOT_PKG + mod("zmq", "cv2", "pandas", "pyspacemouse"), timeout=1200),
    Entry("rollouts", "check_residual_executor_offline.py",
          SUBMODULE + ROBOT_PKG + mod("torch", "zmq", "cv2", "pandas", "plotly", "omegaconf",
                                      "stable_baselines3", "h5py", "pyspacemouse")),
    Entry("rollouts", "check_libero_sim_rollout.py",
          [("interpreter", LIBERO_PY), ("path", "~/libero_data")]
          + SUBMODULE + mod("h5py", "numpy", "cv2", "scipy", "zmq", "yaml"),
          args=["--task", "9"], timeout=1800, interpreter=LIBERO_PY),
    Entry("sysid", "test_identify_bias.py", ROBOT_PKG),
    Entry("sysid", "test_identify_payload.py", ROBOT_PKG),
    Entry("sysid", "test_excite_panda.py",
          SUBMODULE + mod("numpy", "yaml", "cv2", "h5py", "tqdm", "plotly", "scipy")),
    Entry("sysid", "test_panda_traj.py", mod("numpy")),
    Entry("sysid", "test_sysid_pages.py", SUBMODULE + mod("numpy", "scipy", "plotly", "h5py")),
    Entry("viz", "check_reach_compare_offline.py",
          SUBMODULE + ROBOT_PKG + mod("plotly", "h5py"), args=["{tmp}"],
          after="rollouts/check_real_reach_offline"),
    Entry("viz", "test_episode_page.py", SUBMODULE + mod("numpy", "scipy", "plotly", "h5py")),
    Entry("viz", "test_summary_sheet.py", mod("numpy")),
    Entry("viz", "test_convert.py", SUBMODULE + mod("numpy", "scipy", "pandas", "h5py")),
    Entry("viz", "test_package.py", SUBMODULE + mod("numpy", "scipy", "h5py", "plotly")),
    Entry("viz", "test_viz_cli.py", mod("numpy")),
    Entry("viz", "test_episode_files.py", SUBMODULE + mod("numpy", "h5py")),
    Entry("viz", "test_viz_geometry.py", mod("numpy", "scipy", "yaml")),
    Entry("runs", "check_runs_offline.py"),
]


def child_env() -> dict:
    parts = [str(ROOT), str(ROOT / "config" / "franka_config")]
    parts += [str(p) for p in sorted((ROOT / "robot").glob("*")) if p.is_dir()]
    if os.environ.get("PYTHONPATH"):
        parts.append(os.environ["PYTHONPATH"])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(parts)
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
                return f"needs {n[1]} (not found)"
    return None


def describe_needs(e: Entry) -> str:
    out = []
    for n in e.needs:
        out.append({"module": lambda: n[1], "submodule": lambda: "sysid/multi-fast",
                    "interpreter": lambda: f"python:{n[1]}", "path": lambda: n[1]}[n[0]]())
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


def run_entry(e: Entry, env: dict, tmp: str, verbose: bool) -> tuple[bool, float, list[str], str]:
    cmd = [interpreter_of(e), str(e.path)] + [a.replace("{tmp}", tmp) for a in e.args]
    lines: list[str] = []
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace",
                            start_new_session=True)
    timed_out = []

    def kill():
        timed_out.append(True)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()

    timer = threading.Timer(e.timeout, kill)
    timer.start()
    try:
        for line in proc.stdout:
            lines.append(line.rstrip("\n"))
            if verbose:
                print("    " + lines[-1], flush=True)
        proc.wait()
    finally:
        timer.cancel()
    secs = time.time() - t0
    if timed_out:
        return False, secs, lines, f"timed out after {e.timeout} s"
    return proc.returncode == 0, secs, lines, ("" if proc.returncode == 0 else f"exit code {proc.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", action="append", default=[], metavar="NAME",
                    help="run only this layer (repeatable): " + ", ".join(LAYER_ORDER))
    ap.add_argument("--list", action="store_true", help="print the registry and each need's state; run nothing")
    ap.add_argument("-v", "--verbose", action="store_true", help="stream every check's output")
    a = ap.parse_args()

    for l in a.layer:
        if l not in LAYER_ORDER:
            ap.error(f"unknown layer {l!r}; choose from {', '.join(LAYER_ORDER)}")
    layers = a.layer or list(LAYER_ORDER)
    order = {l: i for i, l in enumerate(LAYER_ORDER)}
    ordered = sorted(REGISTRY, key=lambda e: order[e.layer])  # stable: registry order inside a layer
    selected = [e for e in ordered if e.layer in layers]

    env = child_env()
    found = probe_modules(selected, env)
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
    results: dict[str, str] = {}
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    skips: dict[str, list[str]] = {}
    byfile = {e.key: e for e in REGISTRY}

    def execute(e: Entry, report: bool = True) -> None:
        why = missing_need(e, found) if e.key not in results else None
        if why is None and e.after:
            pre = byfile[e.after + ".py"]
            if pre.key not in results:
                execute(pre, report=False)
            if results[pre.key] != "PASS":
                why = f"needs {pre.file.removesuffix('.py')} to pass first"
        if why is not None:
            results[e.key] = "SKIP"
            if report:
                counts["SKIP"] += 1
                skips.setdefault(why, []).append(e.key)
                print(f"SKIP  {e.key}  ({why})", flush=True)
            return
        if a.verbose:
            print(f"RUN   {e.key}", flush=True)
        ok, secs, lines, reason = run_entry(e, env, tmp, a.verbose)
        results[e.key] = "PASS" if ok else "FAIL"
        if not report:
            if not ok:
                print(f"      (prerequisite {e.key} failed: {reason})", flush=True)
            return
        counts[results[e.key]] += 1
        print(f"{results[e.key]:4}  {e.key}  {secs:.1f}s" + ("" if ok else f"  ({reason})"), flush=True)
        if not ok and not a.verbose:
            for line in lines[-TAIL_LINES:]:
                print("    " + line)

    try:
        for e in selected:
            if e.key in results:
                # already run as a prerequisite; report its stored result
                counts[results[e.key]] += 1
                print(f"{results[e.key]:4}  {e.key}  (ran as a prerequisite)", flush=True)
                continue
            execute(e)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for u in bad:
        counts["FAIL"] += 1
        print(f"FAIL  {u}  (not registered in run_all.py)")

    print()
    print(f"{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped")
    if skips:
        print("Skipped, by reason:")
        for why, keys in sorted(skips.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            print(f"  {why} ({len(keys)}):")
            for k in keys:
                print(f"    {k}")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
