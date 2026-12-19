# Remediation 1

Gaps from verification attempt 1 (verbatim):

1. S5/S6/S7 (a failed run must not stay `running`): `sail_rollout.py` and `bspline_rollout.py` call `rc.open_run` and then run `rc.build_robot`, `controller.connect()` and `record.set(...)` outside any `try`. The `try/finally` with `record.finish` only starts after those calls. A failed arm or camera connect, a bad checkpoint or a `sail_parameters` error leaves `manifest.json` saying `status: running`. - `rollouts/baselines/sail_rollout.py:289-309`; `rollouts/baselines/bspline_rollout.py:258-278`. (Same pattern, simulator only: `rollouts/libero_sim/rollout.py` try at ~658 after ~60 lines of setup.)
2. S5 ("an explicit output-path flag still wins; the folder it names gets a manifest too"): an explicit `--out-dir` on `viz/rollout_report.py`, `viz/compare_residual_rollouts.py` and `viz/compare_real_libero_demos.py` gets no manifest. `out_folder` only calls `mkdir` and yields the folder when `explicit` is set. - `viz/_eval_out.py:27-31`.

Tasks: R1 (gap 1, rollouts/baselines/sail_rollout.py, bspline_rollout.py, rollouts/libero_sim/rollout.py); R2 (gap 2, viz/_eval_out.py and the three callers if needed).
