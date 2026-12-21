---
slug: docs-rewrite
date: 2026-12-20
implemented-by: "standard (claude-sonnet-5-5) x4 workers; sub-lead claude-sonnet-5-5"
verified-by: []
---

# Completion Report: Rewrite CLAUDE.md and the docs

Written for a hostile reader. Base commit `af31875`. Nothing was run on the rig. No password value
is written in this file.

## Spec coverage

| Spec item | Origin | Where | Validated by |
|-----------|--------|-------|--------------|
| 1. CLAUDE.md at most 330 lines, sections in order | this run (T3) | `CLAUDE.md` (286 lines): Writing style :3, What this is :9, Machines :17, Folders :30, Hard rules :60, Commands, Tests, When something breaks | V1 below |
| 1. The 37 rules, corrections, reasoning moved | this run (T3) | `docs/plans/docs-rewrite/coverage.md` (37 rule rows, one row per old heading); destinations `robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md`, `robot/README.md`, `config/README.md`, `docs/ENTRYPOINTS.md`, `tests/README.md`, `runs/README.md`, `docs/TROUBLESHOOTING.md` | read by sub-lead; verifier to check rows |
| 2. Nine notes moved or deleted | this run (T2, T3) | `docs/ENTRYPOINTS.md`, `docs/EPISODE_HDF5.md`, `docs/TRAIN_AND_EVAL.md`, `docs/TRAIN_AND_EVAL_SIM.md`, `robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md`, `rollouts/residual/STUDENT_INPUT_PARITY.md`, `policy/cluster/README.md`, `rollouts/REACH.md` (119 lines); `REACH_PORT.md`, `RIGHT_ARM_RIG_HANDOFF.md`, `docker_instruct.md` removed | V2, V7, V8 |
| 2. References and relative links fixed | this run (T2) | ~14 code files (comments, docstrings, help and error strings only), `ROLLOUT.md:573`, `LIBERO_SIM.md:21,640`, `SAIL.md:310` | V5, V8, V11 |
| 3. README at most 170 lines, no passwords, correct steps | this run (T4) | `README.md` (168 lines); training detail merged into `policy/README.md` | V1, V9, scout review of commands against scripts |
| 4. Link check covers every tracked doc, exit 1/77/0 | this run (T1) | `tests/repo_tests/check_doc_refs.py`; `tests/run_all.py:88` (no SUBMODULE need) | V5, V6, scratch tests in `reports/T1.md` |
| 4. `check_layout.py` re-keyed | this run (sub-lead) | `tests/repo_tests/check_layout.py` (README and CLAUDE.md tree exceptions dropped, `docs/TRAIN_AND_EVAL_SIM.md` key) | V4 |
| 4. Broken links fixed | this run (T2) | `policy/SAIL.md:310`, five links in `rollouts/baselines/ROLLOUT.md` | V5 |
| 5. `panda_control` removed | this run (T1) | gitlink removed | V3 |

## Deviations from plan

- `tests/README.md` carries no change for the check itself: it never described it. T3 edited it for the tests detail.
- `check_doc_refs.py` prints `SKIP:` lines only when there is no problem (exit 1 wins), as Spec 4 says "else 77".
- Not verifiable here: links into undownloaded submodules, statements about `multi-fast` (marked "as of 2026-09" in `rollouts/REACH.md`).

## Routers

`CLAUDE.md` rewritten as the router; `README.md` index lists every document. No other router named a file this change moved, apart from the references fixed above.

## Validation evidence

- V1: `wc -l`: CLAUDE.md 286, README.md 168, rollouts/REACH.md 119 (all within limits).
- V2: `git ls-files | grep -E '^[^/]+\.md$'` prints `CLAUDE.md`, `README.md`.
- V3: `git submodule status` exit 0 (three `-` lines); `git ls-files -s panda_control` empty.
- V4: `check_layout: ok (361 tracked files)`.
- V5: `check_doc_refs.py`: `81 line-numbered reference(s) checked, 0 problem(s)`, three `SKIP:` lines (policy/bspline_policy, policy/sail, sysid/multi-fast), exit 77. The "downloaded" run (exit 0) is for the verifier.
- V6: scratch-copy tests in `reports/T1.md` (bad link exit 1; folder link ok; typo into undownloaded submodule SKIP; `#L5` on a folder fails).
- V7: `git grep` for the four deleted names outside `docs/plans`, `docs/maps`: no output.
- V9: no `password:` lines in README.md or docs; script search for the three old values over all tracked files: 3 values, 0 hits.
- V10: `run_all.py --layer repo --layer config`: 3 passed, 0 failed, 1 skipped (check_doc_refs, exit 77). Full run: 11 passed, 1 failed, 23 skipped; the failure is `runs/check_runs_offline.py`, which fails the same way at `af31875` (missing `python`, `h5py`, `pandas` here).
- V11: `ast.dump` with docstrings removed differs only for `check_doc_refs.py`, `check_layout.py`, `run_all.py` and three files whose help or error strings changed (`rollouts/baselines/rollout_common.py`, `viz/cmd_coverage.py`, `viz/recorder.py`). No `.sh`, `.yaml` or `.json` change.

## Known gaps / residual risks

- NUC and arm steps are checked against scripts and config, not on the rig (Accepted Risks).
- `operate/bringup.sh` still launches `start_control.sh`; the README warns about it. `rollouts` docstring in `framos.py` still mentions a KD-tree (code text, out of scope).
- `check_doc_refs.py` treats any `#L...` fragment as a line link (a heading anchor starting with `L` would be misread). No current doc does this.
- Config issues left alone (for the done card): right arm base equals the left in `config/world.yaml` and its comments are stale; `control.yaml` friction note says "0.5, MEASURED" above `friction_kc: 0.05`. Passwords remain in git history.

## Remediation rounds

None yet.

### Remediation 1 (after verification attempt 1, FAIL)
See `REMEDIATION-1.md`. Fixed: `policy/README.md:159` link text (check_layout now ok), `lambda_rcond` figures in `OSC_TORQUE_STACK.md` now follow `config/control.yaml`, `sysid/SYSID.md` named in the CLAUDE.md folder tree. Left: some rules longer than three lines (minor).

### Remediation 2 (after verification attempt 2, FAIL)
See `REMEDIATION-2.md`. Dropped the stale sim-side line numbers in `rollouts/residual/STUDENT_INPUT_PARITY.md`; corrected the argument sentence in `policy/cluster/README.md`.
