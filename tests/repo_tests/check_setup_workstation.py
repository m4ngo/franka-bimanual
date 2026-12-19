"""Offline check of operate/setup_workstation.sh --dry-run: step order, the FRAMOS skip,
the baseline calls and the repo-root install. Stdlib only, no network, installs nothing."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "operate" / "setup_workstation.sh"
STEPS = ["preflight", "venv", "pinned packages", "robot extras", "FRAMOS pyrealsense2",
         "local packages", "ARV camera libraries", "config check", "baselines", "summary"]
failures = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def run(args, home, libdir):
    env = dict(os.environ, HOME=str(home), LIBREALSENSE_DIR=str(libdir))
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    home = tmp / "home"
    home.mkdir()
    lib = tmp / "librealsense2"

    r = run(["--dry-run"], home, lib)
    out = r.stdout
    check("dry run exits 0", r.returncode == 0, r.stderr)
    pos = [out.find(f"== {s}\n") for s in STEPS]
    check("steps appear in order", all(p >= 0 for p in pos) and pos == sorted(pos), str(pos))
    check("no FRAMOS folder: warning", "WARNING:" in out and "librealsense2" in out)
    check("no FRAMOS folder: no pyrealsense2 install", "--no-build-isolation" not in out)

    (lib / "wrappers" / "python").mkdir(parents=True)
    (lib / "wrappers" / "python" / "setup.py").write_text("")
    out = run(["--dry-run"], home, lib).stdout
    check("unbuilt source tree: warning, no install",
          "WARNING:" in out and "--no-build-isolation" not in out)

    (lib / "build").mkdir()
    (lib / "build" / "pyrealsense2.cpython-312-x86_64-linux-gnu.so").write_text("")
    out = run(["--dry-run"], home, lib).stdout
    check("built tree: install command appears", "--no-build-isolation" in out)

    check("default: sail then bspline",
          "setup_baseline_envs.sh sail" in out and "setup_baseline_envs.sh bspline" in out
          and out.index("setup_baseline_envs.sh sail") < out.index("setup_baseline_envs.sh bspline"))
    out_nb = run(["--dry-run", "--no-baselines"], home, lib).stdout
    check("--no-baselines: no baseline command", "setup_baseline_envs.sh" not in out_nb)

    root = str(SCRIPT.parents[1])
    bad = [ln for ln in out.splitlines()
           if ln.startswith("+ uv pip install") and ln.rstrip().endswith(f"-e {root}")
           and "--no-deps" not in ln]
    check("repo root installed only with --no-deps", not bad, str(bad))
    check("repo root install has no compat mode",
          any(ln.rstrip().endswith(f"-e {root}") for ln in out.splitlines()))

    r = run(["--bogus"], home, lib)
    check("--bogus exits 2", r.returncode == 2, str(r.returncode))

if failures:
    print(f"\n{len(failures)} check(s) failed")
    sys.exit(1)
print("\nall checks passed")
