#!/usr/bin/env python3
"""ChunkPolicy.sample's real-time-chunking guidance on a real diffusion checkpoint, off the arm.

    python scripts/check_rtc_sampler.py --ckpt <pretrained_model> --dataset <run>/dataset

Plans chunks from one recorded episode the way run_residual.py --rtc does: one from
step o, then one from step o + 5 guided by it (rtc_guide, 2 frozen rows). Reports
  - parity: unguided sample() rows 1-10 are predict_action_chunk's for the same noise
    (fp32, eager), so --rtc's first chunk is the policy's own;
  - adherence: how far the second chunk's positions sit from the first's, in mm, over
    the frozen and overlap rows, guided against unguided, and whether guidance earns
    --rtc-beta (it should at least halve the frozen rows' gap);
  - timing: infer_frames, unguided and guided sample() at --amp / --compile, how often
    a call overruns one control period, and the --rtc-delay its median fits.
Exits PASS/FAIL on parity and on every path running.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import franka_config as fc  # noqa: E402
from baselines.lerobot_inference import ChunkPolicy, rtc_guide  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

_SHIFT, _FROZEN = 5, 2  # --rtc-delay 1: a chunk every 5 steps, the past row plus one in flight


def window(ds: LeRobotDataset, end: int, n_obs: int) -> list[dict]:
    """The n_obs frames ending at dataset index `end`, as the arm delivers them (HWC uint8)."""
    out = []
    for i in range(end - n_obs + 1, end + 1):
        item = ds[i]
        f = {"observation.state": item["observation.state"].numpy().astype(np.float32)}
        for k, v in item.items():
            if k.startswith("observation.images."):
                f[k] = (v.permute(1, 2, 0).clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        out.append(f)
    return out


def fresh(frames: list[dict]) -> list[dict]:
    """prepare_observation_for_inference rewrites a frame's entries in place."""
    return [dict(f) for f in frames]


def timed(fn, n: int) -> np.ndarray:
    ms = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t0) * 1e3)
    return np.array(ms)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="a diffusion pretrained_model directory")
    p.add_argument("--dataset", required=True, help="a LeRobotDataset root with the policy's inputs")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--amp", default="fp16", choices=("fp16", "bf16", "none"), help="as --base-amp")
    p.add_argument("--compile", default="default", choices=("default", "max-autotune", "none"),
                   help="as --base-compile")
    p.add_argument("--beta", type=float, default=5.0, help="as --rtc-beta")
    p.add_argument("--trials", type=int, default=8, help="chunk pairs for adherence")
    p.add_argument("--calls", type=int, default=30, help="calls per timing")
    args = p.parse_args()
    failures: list[str] = []

    ds = LeRobotDataset("local/check_rtc", root=args.dataset, episodes=[args.episode])
    print(f"{args.dataset}: episode {args.episode}, {len(ds)} frames")

    pol = ChunkPolicy(args.ckpt, amp="none", compile_mode=None)
    n_obs, diff = pol.n_obs_steps, pol.policy.diffusion
    shape = (1, diff.config.horizon, diff.config.action_feature.shape[0])

    print("parity (fp32, eager)")
    win = window(ds, n_obs + 10, n_obs)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(pol.device)
    _, norm = pol.sample(fresh(win), noise=noise.clone())
    with torch.inference_mode():
        fr = [pol._preprocess(f) for f in fresh(win)]
        pol._replay(fr)
        stock = pol.policy.predict_action_chunk(fr[-1], noise=noise.clone()).float().squeeze(0).cpu().numpy()
    start = n_obs - 1
    err = float(np.abs(norm[start:start + len(stock)] - stock).max())
    ok = err < 1e-4
    print(f"  {'ok  ' if ok else 'FAIL'} unguided sample() rows {start}-{start + len(stock) - 1} "
          f"are predict_action_chunk's: max |diff| {err:.2e}")
    if not ok:
        failures.append("parity")

    print(f"adherence ({args.trials} chunk pairs, beta {args.beta})")
    ends = np.linspace(n_obs, len(ds) - _SHIFT - 1, args.trials).astype(int)
    stats = {"unguided": [], "guided": []}
    for end in ends:
        rows_a, norm_a = pol.sample(fresh(window(ds, end, n_obs)))
        y, w = rtc_guide(norm_a, _SHIFT, _FROZEN)
        frozen, overlap = w == 1, (w > 0) & (w < 1)
        win_b = window(ds, end + _SHIFT, n_obs)
        for label, guide in (("unguided", {}), ("guided", dict(prefix=y, weights=w, beta=args.beta))):
            rows_b, _ = pol.sample(fresh(win_b), **guide)
            mm = np.linalg.norm(rows_b[: len(rows_a) - _SHIFT, :3] - rows_a[_SHIFT:, :3], axis=1) * 1e3
            stats[label].append((mm[frozen[: len(mm)]].mean(), mm[overlap[: len(mm)]].mean()))
    for label, v in stats.items():
        v = np.array(v)
        print(f"  {label:9s} position gap to the previous chunk: frozen rows {v[:, 0].mean():6.2f} mm, "
              f"overlap rows {v[:, 1].mean():6.2f} mm")
    guide = np.mean([s[0] for s in stats["guided"]]) < 0.5 * np.mean([s[0] for s in stats["unguided"]])
    beta = f"{args.beta:g}" if guide else "0"
    print(f"  guidance {'halves' if guide else 'does not halve'} the frozen rows' gap: --rtc-beta {beta}")

    print(f"timing (amp {args.amp}, compile {args.compile})")
    fast = ChunkPolicy(args.ckpt, amp=args.amp, compile_mode=args.compile)
    _, norm_a = fast.sample(fresh(win))
    y, w = rtc_guide(norm_a, _SHIFT, _FROZEN)
    calls = {
        "infer_frames (today)": lambda: fast.infer_frames(fresh(win)),
        "sample, unguided": lambda: fast.sample(fresh(win)),
        "sample, guided": lambda: fast.sample(fresh(win), prefix=y, weights=w, beta=args.beta),
    }
    period_ms = 1e3 / fc.control_fps()
    median = {}
    for label, fn in calls.items():
        try:
            timed(fn, 10)  # compile and cuDNN selection
            ms = timed(fn, args.calls)
        except Exception as exc:  # noqa: BLE001 -- report and keep timing the rest
            print(f"  FAIL {label}: {type(exc).__name__}: {exc}")
            failures.append(f"timing {label}")
            continue
        median[label] = float(np.median(ms))
        print(f"  {label:22s} median {median[label]:6.1f} ms, p90 {np.percentile(ms, 90):6.1f} ms, "
              f"{np.mean(ms > period_ms) * 100:3.0f}% over {period_ms:.0f} ms")
    mode = "sample, guided" if guide else "sample, unguided"
    if mode in median:
        delay = max(1, math.ceil(median[mode] / period_ms))
        print(f"  inference starts once a step's goal is out and must finish before the next "
              f"step's goal, {period_ms:.0f} ms later (plus the residual's few ms); "
              f"{mode.split(', ')[1]}: --rtc-delay {delay}. A call over that holds its "
              f"chunk's first goal for the overrun")

    print("PASS" if not failures else f"FAIL: {', '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
