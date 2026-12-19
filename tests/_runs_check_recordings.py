"""Recording checks for `runs`: resolve_root, the homed recorders' run creation,
replay/filter/strip dataset runs, and the record wrappers against a stub lerobot-record."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import runs

REPO = Path(__file__).resolve().parents[1]
SOURCE = (REPO / "robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/lerobot_source.py")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        return e
    raise AssertionError(f"{fn} did not raise {exc}")


def _dataset(path: Path, episodes: int = 1) -> Path:
    (path / "meta").mkdir(parents=True)
    (path / "meta" / "info.json").write_text(json.dumps({"total_episodes": episodes}))
    return path


def _apply_resume_off(tokens: list[str], resume_args: list[dict]) -> list[str]:
    """What rerun does with `command.resume_args` (S7): replace the token, or drop it."""
    out = list(tokens)
    for item in sorted(resume_args, key=lambda i: -i["index"]):
        if item["off"] is None:
            del out[item["index"]]
        else:
            out[item["index"]] = item["off"]
    return out


def _check_resolve_root(tmp: Path) -> None:
    src = _load("lerobot_source_under_test", SOURCE)
    root = runs.data_root()
    seg = runs.dataset_segment("org/name")
    old = _dataset(root / "recordings" / seg / "20260101_000000-record" / "dataset")
    new = _dataset(root / "recordings" / seg / "20260102_000000-record" / "dataset")
    newest_unfinished = root / "recordings" / seg / "20260103_000000-record" / "dataset"
    newest_unfinished.mkdir(parents=True)          # no meta/info.json: skipped
    assert src.resolve_root("org/name") == new.resolve(), src.resolve_root("org/name")
    # any label counts for lookup by name (a filter output is a dataset too)
    filt = _dataset(root / "recordings" / seg / "20260104_000000-filter" / "dataset")
    assert src.resolve_root("org/name") == filt.resolve()
    # an explicit path wins
    explicit = _dataset(tmp / "explicit_ds")
    assert src.resolve_root(str(explicit)) == explicit.resolve()
    assert old.is_dir()
    _raises(FileNotFoundError, src.resolve_root, "org/missing")
    # no data root at all: the lookup is skipped, not an error of its own
    saved = os.environ.pop("FRANKA_DATA_ROOT")
    try:
        assert src._data_root() is None or src._data_root() != root
    finally:
        os.environ["FRANKA_DATA_ROOT"] = saved


def _check_recorder_run(tmp: Path) -> None:
    helper = _load("lerobot_record_homed_run_under_test", REPO / "operate/lerobot_record_homed_run.py")
    saved_argv = sys.argv
    for var in ("FRANKA_RUN_ENTRY", "FRANKA_RUN_ENTRY_PID", "FRANKA_RUN_RESUME_ARG"):
        os.environ.pop(var, None)
    try:
        # a direct invocation: resume_args come from the recorder's own flag
        sys.argv = ["lerobot_record_homed.py", "--repo-id", "org/rec", "--resume", "false"]
        run = helper.open_recording_run("org/rec", False)
        with run:
            _dataset(run.path / "dataset", episodes=3)
        m = json.loads((run.path / "manifest.json").read_text())
        assert run.path.parent == runs.data_root() / "recordings" / "org__rec", run.path
        assert run.path.name.endswith("-record") and not (run.path / "dataset" / "x").exists()
        assert m["status"] == "done" and m["moves_arm"] is True and m["kind"] == "recordings"
        assert len(m["sessions"]) == 1 and m["sessions"][0]["episodes_after"] == 3
        assert m["command"]["resume_args"] == [{"index": 4, "off": "false"}], m["command"]

        # resume: the same folder, a second session that knows the earlier episodes
        sys.argv = ["lerobot_record_homed.py", "--repo-id", "org/rec", "--resume", "true"]
        again = helper.open_recording_run("org/rec", True)
        assert again.path == run.path
        with again:
            pass
        m = json.loads((run.path / "manifest.json").read_text())
        assert len(m["sessions"]) == 2 and m["sessions"][1]["episodes_before"] == 3, m["sessions"]
        ra = m["sessions"][1]["command"]["resume_args"]
        assert _apply_resume_off(sys.argv, ra) == ["lerobot_record_homed.py", "--repo-id",
                                                    "org/rec", "--resume", "false"], ra

        # resume with nothing recorded fails clearly, and makes no folder
        _raises(FileNotFoundError, helper.open_recording_run, "org/none", True)
        assert not (runs.data_root() / "recordings" / "org__none").exists()

        # started by a wrapper: entry and FRANKA_RUN_RESUME_ARG, resume off in the entry
        entry = "operate/record_data_homed.sh org/w 2 'a task' true pose"
        os.environ.update(FRANKA_RUN_ENTRY=entry, FRANKA_RUN_ENTRY_PID=str(os.getppid()),
                          FRANKA_RUN_RESUME_ARG="4=false")
        sys.argv = ["lerobot_record_homed.py", "--repo-id", "org/w", "--resume", "true"]
        wrapped = helper.open_recording_run("org/w", False)
        with wrapped:
            pass
        c = json.loads((wrapped.path / "manifest.json").read_text())["command"]
        assert c["entry"] == entry and c["resume_args"] == [{"index": 4, "off": "false"}]
        assert _apply_resume_off(shlex.split(c["entry"]), c["resume_args"])[4] == "false"
    finally:
        sys.argv = saved_argv
        for var in ("FRANKA_RUN_ENTRY", "FRANKA_RUN_ENTRY_PID", "FRANKA_RUN_RESUME_ARG"):
            os.environ.pop(var, None)


def _check_dataset_runs(tmp: Path) -> None:
    src = _load("lerobot_source_runs_under_test", SOURCE)
    source_ds = _dataset(tmp / "source_ds")
    # replay: moves the arm; the dataset folder does not exist yet (LeRobot makes it)
    with src.DatasetRun("replay", "org/target", None, moves_arm=True,
                        inputs=[("source", source_ds, "dataset")]) as dr:
        assert dr.root == dr.run.path / "dataset" and not dr.root.exists()
        assert dr.run.path.parent == runs.data_root() / "recordings" / "org__target"
        assert dr.run.path.name.endswith("-replay")
        dr.attach()                                  # no-op without an explicit target
        _dataset(dr.root, episodes=2)
    m = json.loads((dr.run.path / "manifest.json").read_text())
    assert m["status"] == "done" and m["moves_arm"] is True
    assert m["inputs"][0]["role"] == "source" and m["inputs"][0]["kind"] == "dataset"
    # filter: no arm (a later second, so the folder names order)
    time.sleep(1.1)
    with src.DatasetRun("filter", "org/target", None, moves_arm=False) as dr2:
        pass
    assert json.loads((dr2.run.path / "manifest.json").read_text())["moves_arm"] is False
    # lookup by name now finds the newest of them
    _dataset(dr2.root)
    assert src.resolve_root("org/target") == dr2.root.resolve()
    # a failure ends the run failed
    boom = _raises(ValueError, _fail, src)
    # an explicit target wins, gets a manifest only after the dataset exists
    explicit = tmp / "explicit_target"
    with src.DatasetRun("strip", "org/target", explicit, moves_arm=False,
                        output_args=["--new-root", str(explicit.parent)]) as dr3:
        assert dr3.root == explicit and not explicit.exists() and dr3.run is None
        _dataset(explicit)
        dr3.attach()
    m3 = json.loads((explicit / "manifest.json").read_text())
    assert m3["status"] == "done" and m3["command"]["output_args"] == ["--new-root", str(explicit.parent)]
    # a failure before the dataset exists writes no manifest and no folder
    ghost = tmp / "ghost_target"
    _raises(RuntimeError, _fail_explicit, src, ghost)
    assert not ghost.exists()
    assert boom is not None


def _fail(src):
    with src.DatasetRun("filter", "org/failing", None, moves_arm=False) as dr:
        raise ValueError("boom")


def _fail_explicit(src, ghost):
    with src.DatasetRun("filter", "org/ghost", ghost, moves_arm=False):
        raise RuntimeError("early")


STUB = """#!/usr/bin/env bash
# Stand-in for lerobot-record: makes --dataset.root, records its arguments.
for a in "$@"; do
  case "$a" in
    --dataset.root=*) root="${a#--dataset.root=}" ;;
  esac
done
printf '%s\\n' "$@" > "$STUB_LOG"
mkdir -p "$root/meta"
echo '{"total_episodes": 2}' > "$root/meta/info.json"
exit "${STUB_EXIT:-0}"
"""


def _run_wrapper(script: str, args: list[str], env_extra: dict, stub_dir: Path):
    env = {**os.environ, **env_extra}
    env["PATH"] = f"{stub_dir}{os.pathsep}{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(["bash", str(REPO / "operate" / script), *args], env=env,
                          capture_output=True, text=True, cwd=REPO)


def _check_wrappers(tmp: Path) -> None:
    for name in ("record_data", "ee_record_data", "rollout_policy", "record_data_homed",
                 "single_arm_record_data_homed", "rollout_policy_homed",
                 "single_arm_rollout_policy_homed"):
        r = subprocess.run(["bash", "-n", str(REPO / "operate" / f"{name}.sh")], capture_output=True, text=True)
        assert r.returncode == 0, (name, r.stderr)
    # the homed wrappers only export the entry; no `runs begin` of their own
    for name in ("record_data_homed", "single_arm_record_data_homed",
                 "rollout_policy_homed", "single_arm_rollout_policy_homed"):
        text = (REPO / "operate" / f"{name}.sh").read_text()
        assert "runs begin" not in text and "--output-dir" not in text, name
        assert "FRANKA_RUN_ENTRY_PID=$$" in text, name
        assert ("FRANKA_RUN_RESUME_ARG=4=false" in text) == ("resume" in name or name.endswith("record_data_homed")), name
    if importlib.util.find_spec("runs.cmd_begin") is None:
        print("  skip record wrappers against a stub lerobot-record: runs.cmd_begin is not merged yet")
        return
    stub_dir = tmp / "stub"
    stub_dir.mkdir()
    stub = stub_dir / "lerobot-record"
    stub.write_text(STUB)
    stub.chmod(0o755)
    log = tmp / "stub.log"
    root = runs.data_root()
    env = {"FRANKA_DATA_ROOT": str(root), "STUB_LOG": str(log)}

    r = _run_wrapper("record_data.sh", ["org/wrap", "2", "a task", "false"], env, stub_dir)
    assert r.returncode == 0, (r.stdout, r.stderr)
    folders = sorted((root / "recordings" / "org__wrap").iterdir())
    assert len(folders) == 1 and folders[0].name.endswith("-record"), folders
    m = json.loads((folders[0] / "manifest.json").read_text())
    assert m["status"] == "done" and m["moves_arm"] is True
    assert (folders[0] / "dataset" / "meta" / "info.json").is_file()
    s = m["sessions"][0]
    assert s["episodes_after"] == 2 and s["status"] == "done"
    toks = shlex.split(s["command"]["entry"])
    assert toks[0].endswith("record_data.sh") and toks[1:] == ["org/wrap", "2", "a task", "false"], toks
    assert s["command"]["resume_args"] == [{"index": 4, "off": "false"}]
    logged = log.read_text().split()
    assert f"--dataset.root={folders[0]}/dataset" in log.read_text().splitlines()
    assert "--resume=false" in logged

    # resume continues the same folder with a second session
    r = _run_wrapper("record_data.sh", ["org/wrap", "2", "a task", "true"], env, stub_dir)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert len(list((root / "recordings" / "org__wrap").iterdir())) == 1
    m = json.loads((folders[0] / "manifest.json").read_text())
    assert len(m["sessions"]) == 2 and m["sessions"][1]["episodes_before"] == 2

    # a failing recorder ends the run failed and the wrapper exits non-zero
    r = _run_wrapper("ee_record_data.sh", ["org/bad", "2", "t", "false"], {**env, "STUB_EXIT": "3"}, stub_dir)
    assert r.returncode == 3, (r.returncode, r.stderr)
    bad = next((root / "recordings" / "org__bad").iterdir())
    assert json.loads((bad / "manifest.json").read_text())["status"] == "failed"

    # --resume with no earlier recording aborts before the recorder starts
    log.unlink()
    r = _run_wrapper("record_data.sh", ["org/never", "2", "t", "true"], env, stub_dir)
    assert r.returncode != 0 and not log.exists(), (r.returncode, r.stdout, r.stderr)

    # rollout_policy.sh: no resume argument, no resume_args
    r = _run_wrapper("rollout_policy.sh", ["eval_org/pol", "1", "org/policy"], env, stub_dir)
    assert r.returncode == 0, (r.stdout, r.stderr)
    pol = next((root / "recordings" / "eval_org__pol").iterdir())
    assert "resume_args" not in json.loads((pol / "manifest.json").read_text())["sessions"][0]["command"]


def run(tmp_root: Path) -> None:
    _check_resolve_root(tmp_root)
    _check_recorder_run(tmp_root)
    _check_dataset_runs(tmp_root)
    _check_wrappers(tmp_root)
