#!/usr/bin/env python3
"""Roll pi0.5 out on one LIBERO task and keep the successes as demos: the
evaluation and the dp's training set in one pass.

    multi-fast/.venv/bin/python -m baselines.libero_bridge.collect_pi05 \\
        --suite libero_10 --task 0 --out-dir ~/libero_data_pi05/default_uncouple_false/libero_10

The first `--eval-episodes` rollouts go once through the suite's init states;
their success rate is pi0.5's score on this plant and is the gate: below
`--min-eval-rate` the task is reported broken and nothing is written. After
that it keeps rolling out, cycling the init states (pi0.5 samples fresh noise
every call, so a repeat is a new attempt), until `--successes` demos are kept or
`--max-episodes` is reached.

Each kept demo is written by regenerate_libero_dataset.DemoRecorder, so the file
reads like a LIBERO demo file to dataset.py: the pi0.5 action stepped, the OSC
goal it produced (goal_pos / goal_ori), the state before each step. pi0.5 runs at
its own render resolution (pi05.render_resolution); the stored frames are the
same instant rendered at the 256 the dp trains and rolls out at (StoredFrames).
The file is stamped with the plant's comparison_env identity, so dataset.py names
it <suite>_<plant>/task_<i> and rollout.py evaluates the dp on that plant.

Writes <TASK>_demo.hdf5 and <TASK>_demo.collect.json (every episode's outcome)
into --out-dir.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import sys
import time
from pathlib import Path

import h5py
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from baselines.libero_bridge import pi05 as pi05_mod  # noqa: E402
from baselines.libero_bridge import sim_env  # noqa: E402

logger = logging.getLogger("baselines.libero.collect_pi05")

PLANT = "default_uncouple_false"
# ActionChunkWrapper's osc_output_max / osc_rot_output_max defaults (no LIBERO
# config overrides them), which it hands chunk_rel_to_world.
OSC_OUTPUT_MAX = 0.05
OSC_ROT_OUTPUT_MAX = 0.5


def robot_state(obs) -> np.ndarray:
    return np.concatenate([obs["robot0_gripper_qpos"], obs["robot0_eef_pos"],
                           obs["robot0_eef_quat"]])


@functools.cache
def _regenerate():
    """multi-fast's regenerate_libero_dataset, by path: both repos have a `scripts/`."""
    import importlib.util
    path = _REPO_ROOT / "multi-fast" / "scripts" / "libero" / "regenerate_libero_dataset.py"
    spec = importlib.util.spec_from_file_location("regenerate_libero_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CAMERAS = (("agentview", "agentview_image"), ("robot0_eye_in_hand", "robot0_eye_in_hand_image"))


class StoredFrames:
    """Renders each camera at `stored` px whenever the env renders it at `policy`
    px, at that same instant.

    Not a render after the step: robosuite takes its camera observations partway
    through a step's physics substeps, so a later render differs from what the
    policy saw (by tens of grey levels on the wrist camera). Wraps MjSim.render
    for this process; the env rebuilds its sim on every reset, the class stays.
    """

    def __init__(self, policy: int, stored: int) -> None:
        from robosuite import macros
        from robosuite.utils.binding_utils import MjSim
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

        self.convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        self.last: dict = {}
        cams = {cam for cam, _ in CAMERAS}
        orig = MjSim.render
        tap = self

        def render(sim, *args, **kw):
            img = orig(sim, *args, **kw)
            cam = kw.get("camera_name")
            if (cam in cams and not args and kw.get("width") == policy
                    and kw.get("height") == policy and not kw.get("depth")
                    and not kw.get("segmentation")):
                big = orig(sim, width=stored, height=stored, camera_name=cam)
                tap.last[cam] = (np.array(img[::tap.convention]), np.array(big[::tap.convention]))
            return img

        MjSim.render = render

    def take(self, obs) -> dict:
        """The stored-size frames of the observation `obs`; refuses a stale or
        mismatched one."""
        out = {}
        for cam, key in CAMERAS:
            if cam not in self.last:
                raise RuntimeError(f"no {cam} render since the last observation")
            small, big = self.last.pop(cam)
            if not np.array_equal(small, obs[key]):
                raise RuntimeError(f"the {cam} render is not this observation's")
            out[key] = big
        return out


def rollout(task: sim_env.SimTask, policy, tap: StoredFrames, init: int,
            chunk_size: int, budget: int, chunk_relative: bool):
    """One pi0.5 episode, recorded -> (recorder, success). pi0.5 sees the env's
    own render; the recorder keeps `tap`'s, the same instant at the size the dp
    trains and rolls out at.

    A chunk-relative checkpoint's rows are poses relative to the chunk's start,
    in OSC units; each becomes LIBERO's delta through multi-fast's own two stages,
    as ActionChunkWrapper.step runs them: one anchor latched per chunk,
    chunk_rel_to_world, then target_slot_to_delta against the pose at that step.
    """
    from utils.base_policy_utils import chunk_rel_to_world, latch_anchor, target_slot_to_delta

    regen = _regenerate()
    tap.last.clear()
    obs = task.start(init)
    stored = {k: [] for _, k in CAMERAS}
    ctrl = task.controller
    rec = regen.DemoRecorder(regen.tool_transform(ctrl, obs["robot0_eef_quat"]))
    done = False
    while not done and len(rec) < budget:
        chunk = np.asarray(policy(pi05_mod.observation(obs), return_numpy=True))
        rows = chunk[0] if chunk.ndim == 3 else chunk
        anchor = latch_anchor(ctrl) if chunk_relative else None
        for row in rows[:chunk_size]:
            action = np.asarray(row, dtype=np.float64)
            if chunk_relative:
                world = chunk_rel_to_world(action, *anchor, 0, OSC_OUTPUT_MAX,
                                           OSC_ROT_OUTPUT_MAX, True)
                action = np.asarray(target_slot_to_delta(world, ctrl, 0, site_to_body=np.eye(3)),
                                    dtype=np.float64)
            rec.before(obs, task.env.sim.get_state().flatten(), robot_state(obs), action)
            for key, img in tap.take(obs).items():
                stored[key].append(img)
            obs, _, done, _ = task.step(action)
            rec.after(ctrl)
            if done or len(rec) >= budget:
                break
    rec.agentview_images = stored["agentview_image"]
    rec.eye_in_hand_images = stored["robot0_eye_in_hand_image"]
    return rec, bool(done)


def check_stored_size(suite: str, index: int, plant: str, seed: int, task,
                      tap: StoredFrames) -> None:
    """Once: `tap`'s stored frame equals a 256 env's own image of one scene.
    Both are put on the same state rather than settled separately (a settle is
    reproducible only to ~1e-15, even within one env), and the reference takes
    the policy env's fixture placement: LIBERO places jointless fixtures (cabinet,
    stove) at random on every reset, outside the state, which is also why the
    stored frames cannot come from a replay in a second env."""
    ref = sim_env.SimTask(suite, index, seed=seed, plant=plant,
                          resolution=sim_env.RENDER_RESOLUTION)
    try:
        ref.start(0)
        task.start(0)
        ref.env.sim.model.body_pos[:] = task.env.sim.model.body_pos
        ref.env.sim.model.body_quat[:] = task.env.sim.model.body_quat
        state = task.env.sim.get_state().flatten()
        want = ref.env.set_init_state(state)
        tap.last.clear()
        got = tap.take(task.env.set_init_state(state))
        if not all(np.array_equal(got[k], want[k]) for _, k in CAMERAS):
            raise RuntimeError("the stored-size render differs from a 256 env's own images")
    finally:
        ref.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True)
    p.add_argument("--task", required=True, help="index or name")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--plant", default=PLANT)
    p.add_argument("--successes", type=int, default=50,
                   help="demos to keep; 0 evaluates only and writes no demo file")
    p.add_argument("--checkpoint", default=pi05_mod.CHECKPOINT)
    p.add_argument("--config-name", default=pi05_mod.CONFIG_NAME)
    p.add_argument("--chunk-relative", action="store_true",
                   help="the checkpoint emits chunk-start-relative poses (pi05_*_chunkrel)")
    p.add_argument("--eval-episodes", type=int, default=50,
                   help="the first rollouts, scored as pi0.5's success rate on this plant")
    p.add_argument("--min-eval-rate", type=float, default=0.3,
                   help="below this the task is broken: nothing is written")
    p.add_argument("--max-episodes", type=int, default=200)
    p.add_argument("--chunk-size", type=int, default=pi05_mod.CHUNK_SIZE)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)

    index = sim_env.resolve_task(args.suite, args.task)
    name = sim_env.task_names(args.suite)[index]
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}_demo.hdf5"
    report_path = out_dir / f"{name}_demo.collect.json"
    partial = out.with_suffix(".hdf5.partial")
    if out.exists():
        p.error(f"{out} exists; delete it to collect again")

    if ("chunkrel" in args.config_name) != args.chunk_relative:
        p.error(f"--config-name {args.config_name} and --chunk-relative disagree")
    policy = pi05_mod.load(args.suite, index, chunk_size=args.chunk_size,
                           checkpoint=args.checkpoint, config_name=args.config_name)
    task = sim_env.SimTask(args.suite, index, seed=args.seed, plant=args.plant,
                           resolution=pi05_mod.render_resolution())
    tap = StoredFrames(pi05_mod.render_resolution(), sim_env.RENDER_RESOLUTION)
    check_stored_size(args.suite, index, args.plant, args.seed, task, tap)
    budget = int(task.max_steps)
    live = bool(task.controller.uncoupling)
    if live != bool(task._cc["uncouple_pos_ori"]):
        raise RuntimeError(f"plant {args.plant} asks uncouple_pos_ori "
                           f"{task._cc['uncouple_pos_ori']}, the live controller runs {live}")

    report = {"suite": args.suite, "task_index": index, "task": name,
              "language": task.language, "comparison_env": task.identity,
              "uncouple_pos_ori": live,
              "policy": {**pi05_mod.meta(policy, args.chunk_size), "checkpoint": args.checkpoint,
                         "config_name": args.config_name, "chunk_relative": args.chunk_relative},
              "render_resolution": {"policy": pi05_mod.render_resolution(),
                                    "stored": sim_env.RENDER_RESOLUTION},
              "budget_steps": budget, "args": {k: str(v) for k, v in vars(args).items()},
              "episodes": []}
    logger.info("pi0.5 on %s task %d (%s), plant %s, uncouple_pos_ori %s, budget %d steps",
                args.suite, index, name, args.plant, live, budget)

    kept = 0
    status = "completed"
    with h5py.File(partial, "w") as f:
        grp = f.create_group("data")
        grp.attrs["comparison_env"] = json.dumps(task.identity)
        grp.attrs["source"] = "pi05 rollouts (baselines/libero_bridge/collect_pi05.py)"
        grp.attrs["policy_checkpoint"] = args.checkpoint
        grp.attrs["policy_config_name"] = args.config_name
        for k in range(args.max_episodes):
            if k >= args.eval_episodes and kept >= args.successes:
                break
            init = k % task.n_init_states
            t0 = time.perf_counter()
            rec, success = rollout(task, policy, tap, init, args.chunk_size, budget, args.chunk_relative)
            keep = success and kept < args.successes
            if keep:
                rec.write(grp, f"demo_{kept}")
                kept += 1
            report["episodes"].append({"episode": k, "init_state": init, "success": success,
                                       "steps": len(rec), "kept": keep,
                                       "clock_s": round(time.perf_counter() - t0, 1)})
            n_eval = min(k + 1, args.eval_episodes)
            eval_ok = sum(e["success"] for e in report["episodes"][:n_eval])
            logger.info("ep %3d (init %2d): %-7s %3d steps  kept %d/%d  eval %d/%d",
                        k, init, "success" if success else "timeout", len(rec),
                        kept, args.successes, eval_ok, n_eval)
            if k + 1 == args.eval_episodes and eval_ok / n_eval < args.min_eval_rate:
                status = "broken"
                break
        grp.attrs["num_demos"] = kept

    n_eval = min(len(report["episodes"]), args.eval_episodes)
    eval_ok = sum(e["success"] for e in report["episodes"][:n_eval])
    report.update(status=status, kept=kept, attempted=len(report["episodes"]),
                  eval={"episodes": n_eval, "successes": eval_ok,
                        "success_rate": eval_ok / max(1, n_eval)})
    if status == "completed" and kept < args.successes:
        report["status"] = status = "short"
    report_path.write_text(json.dumps(report, indent=1))
    if status == "broken" or args.successes == 0:
        partial.unlink()
    else:
        partial.rename(out)
    logger.info("%s task %d: %s, eval %d/%d = %.0f%%, kept %d of %d attempts -> %s",
                args.suite, index, status, eval_ok, n_eval, 100 * eval_ok / max(1, n_eval),
                kept, len(report["episodes"]),
                report_path if status == "broken" or args.successes == 0 else out)
    task.close()
    return 3 if status == "broken" else 0


if __name__ == "__main__":
    raise SystemExit(main())
