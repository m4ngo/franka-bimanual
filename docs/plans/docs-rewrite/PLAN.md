---
slug: docs-rewrite
status: done
created: 2026-12-20
---

# Rewrite CLAUDE.md and the docs

**Idea:** `IDEA.md`. Read it first. `MAP.md` holds the evidence this Spec cites: the 37 rules
of the old CLAUDE.md (section 2), every reference to the nine notes (3), the handoff
findings (5), README against config (6). `docs/maps/documentation.md` has the per-file detail.

## Open Questions

None.

## Watch List

Empty.

## Decision Log

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Thorough mode | Last part of the restructure; extras are small | user |
| 2 | IDEA.md confirmed: CLAUDE.md about 300 lines, both handoff notes deleted after saving findings | Card answer | user |
| 3 | Note destinations as in Spec 2 | Each sits with what it describes; guides that span folders go in `docs/` | defaulted |
| 4 | `docker_instruct.md` becomes a trimmed `policy/cluster/README.md` | The ACT cluster job it describes is still in the repo | defaulted |
| 5 | The documented NUC start is `operate/deploy_nuc_server.sh`, not `start_control.sh` | `start_control.sh` runs franky, which has no torque interface; the stack needs the torque server. `operate/bringup.sh` still starts the old one: scripts are out of scope, so the README warns about it and the done card lists it | defaulted |
| 6 | Where docs and `config/` disagree, docs follow config, and name the key instead of copying a value that gets tuned | Config is the single source | defaulted |
| 7 | Suspect config values (right arm base equal to the left, stale `world.yaml` comments) are not changed; the done card lists them | Not doing: config changes | defaulted |
| 8 | The link check exits 77 (skipped, with reason) if some links point into submodules that are not downloaded and nothing else is wrong; it always fails on a real problem | Matches the suite's rule that an unmet need is never "passed" | defaulted |

## Spec

Text and comments only, apart from the two repo checks, `tests/run_all.py`'s one registry
line and the `panda_control` entry. Style for all docs: sparse, direct, plain English, no
emojis, no invented facts. State only what the code or config supports.

### 1. CLAUDE.md

Rewrite to at most 330 lines, wrapped at about 100 columns, keeping these sections in order:

1. Writing style (keep the existing paragraph's meaning) and what the repo is.
2. Machines and hardware (three machines, arms, NUCs; addresses live in `config/`; seven
   cameras are configured, `cam_1` to `cam_7`; `config/rig.yaml`'s profile picks which are used).
3. Folder walk-through: the tree, with `runs/` and `docs/` added, one line per folder, and a
   "read this for more" document per folder.
4. Hard rules, grouped: config; frames and quaternions; tuning versus control law; NUC
   real-time placement and deployment; goal/torque split and the three limit layers;
   action modes, leaders and seeding; cameras and rig profiles; data and run folders;
   baselines' interpreters.
5. Commands: activate the venv, setup, run the tests, link to `docs/ENTRYPOINTS.md`.
6. Tests: what to run after touching what, and the "do not fix this" rules
   (structural tau test, knob pinning, sin-based `orientation_error`).
7. Where to look when something breaks (link to `docs/TROUBLESHOOTING.md`).

Every one of the 37 items in MAP.md section 2 is still stated in CLAUDE.md as a rule in one
to three lines, with a link to its reasoning where that moved. An item that is purely
descriptive (not an instruction or constraint) may live only in the linked document.
Corrections: use key names for `world.worktable.surface_m` / `height_m` and say the brake
plane is set above the real table on purpose; say `cross_coupling_compensation` is off in
config today, what turning it on does, and that it is off for evaluating sim-trained
policies; the default single-arm profile is `single_arm_right`, and `single_arm_franka`
is the left arm under the `r_` prefix; the packaged root also includes `runs`; the test
layer list includes `runs_tests`.

Reasoning removed from CLAUDE.md is not lost. It moves as follows, merged into existing text
rather than repeated. Measured numbers that justify a rule move with it unchanged, in
particular the flange-walk and retained-authority figures for `cross_coupling_compensation`
and the torque and speed figures for `lambda_rcond` and `uncouple_pos_ori: false`:

| Old CLAUDE.md part | Destination |
|---|---|
| Robot stack, action schema, limit-layer and `lambda_rcond` reasoning | `robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md` |
| Teleop stack, camera stack | new `robot/README.md` |
| Config detail, getting config onto the NUC | `config/README.md` |
| Scripts table | `docs/ENTRYPOINTS.md` |
| Tests detail | `tests/README.md` |
| Run and rollout filing detail | `runs/README.md` |
| When something breaks | new `docs/TROUBLESHOOTING.md` |

Write `docs/plans/docs-rewrite/coverage.md`: one row per MAP.md section 2 item giving the new
CLAUDE.md line, or the document and line for a descriptive item; and one row per old CLAUDE.md
heading saying where its reasoning went or why it was dropped (duplicate, or false with
evidence).

### 2. The nine notes

Use `git mv` for the moves.

| Note | Result |
|---|---|
| `ENTRYPOINTS.md` | `docs/ENTRYPOINTS.md`, plus script-table rows from CLAUDE.md it lacks |
| `EPISODE_HDF5.md` | `docs/EPISODE_HDF5.md` |
| `TRAIN_AND_EVAL.md` | `docs/TRAIN_AND_EVAL.md` |
| `NEW_DIFFUSION_POLICY_ARCH.md` | `docs/TRAIN_AND_EVAL_SIM.md` |
| `OSC_TORQUE_STACK.md` | `robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md`; correct the wrench section (old `:250-262`) to the `uncouple_pos_ori` flag and `cross_coupling_compensation` |
| `STUDENT_INPUT_PARITY.md` | `rollouts/residual/STUDENT_INPUT_PARITY.md`; keep F1-F8 and Tier names; fix or remove stale line cites and the two files that do not exist |
| `docker_instruct.md` | `policy/cluster/README.md`, only what is still true: scope, build and push, pull on Tillicum, placeholders in `policy/cluster/train_act_4gpu.slurm`, batch size across GPUs. Drop resolved TODOs 1 and 2 |
| `REACH_PORT.md` | Deleted. New `rollouts/REACH.md`, at most 120 lines: what the reach task is and its files; design choices (its section 4, with `n_segments` corrected to config); the traps still true; how the real and sim sides pair and why; the clearance warning (no arm-repel). Name config keys, not the old numbers. Mark statements about the multi-fast submodule as of 2026-09 unless checked in it |
| `RIGHT_ARM_RIG_HANDOFF.md` | Deleted. Into `docs/TROUBLESHOOTING.md`: robot-mode meanings, unlocking versus FCI, FCI is single-client, the mario `libfranka.so.0.18` fix (dated 2026-09-05), preflight command, unmodelled payload and the left-arm reflex reading (dated). The class-naming rule goes to `robot/README.md` |

Fix every relative link in moved notes, and every reference to a note in docs, comments,
docstrings, help strings and error messages, to its new path from the repo root (or a
relative path inside a markdown link). `ROLLOUT.md:573`'s preflight reference points at
`docs/TROUBLESHOOTING.md`. `docs/plans/` and `docs/maps/` keep the old names: they are records.

### 3. README.md

At most 170 lines. In order: what this is; document index (every tracked document outside
`docs/plans` and `docs/maps`, one line each); machines; setup before running; quick start;
single-arm; common errors (short, linking to `docs/TROUBLESHOOTING.md`); after updating deepblue.

- No passwords. Say "ask the lab for the login".
- NUC start: on the workstation, `operate/deploy_nuc_server.sh mario` and `... luigi`; log at
  `~/pylibfranka_server.log` on the NUC; `operate/kill_nuc_server.sh` stops it. Warn that
  `operate/bringup.sh` still launches the older `start_control.sh`, which this stack cannot use.
- Desk: `operate/open_fci.sh`, or the arm's address from the workstation's Chrome.
- Grippers, cameras, USB devices: match `config/`; link to it rather than list what
  `python -m franka_config` prints. Fix `./~/franka_ws/...` paths.
- Single-arm: right arm by default, `--rig`, the profile's cameras and devices from
  `config/`; check the homed rollout script's real rig and arguments before describing it.
- Training: a short quick start linking to `docs/TRAIN_AND_EVAL.md`; the `train_pipeline.py`
  detail moves to `policy/README.md`, merged with what is there.
- Keep the GELLO calibration steps and image, and the submodule/update steps that still apply.

### 4. Repo checks

`tests/repo_tests/check_doc_refs.py`:
- With no arguments, check every tracked `.md` outside `docs/plans/`, `docs/maps/` and the
  submodules (found with `git ls-files`; if git is unavailable, exit 1 with the reason).
  Arguments still select specific files.
- A link to an existing folder is fine; `#L<n>` on a folder is a problem.
- A link into a submodule that is not downloaded is counted as "not checked", per submodule,
  not as a problem. Submodules are the paths in `.gitmodules`, followed recursively into a
  downloaded submodule's own `.gitmodules`; "not downloaded" means the folder is missing or empty. Any link whose resolved path is
  inside such a folder is "not checked", even if mistyped: it cannot be told apart until downloaded.
- Exit 1 on any problem; else 77 with one `SKIP: ` line per undownloaded submodule linked to;
  else 0. Print repo-relative paths. Keep the existing line and symbol checks.
  77 is `run_all.py`'s existing `SKIP_EXIT`; it needs no special case there.

`tests/run_all.py`: the `check_doc_refs.py` entry drops its `SUBMODULE` need. Update
`tests/README.md` where it describes this. `check_layout.py`: re-key the filename exceptions
to the new paths and drop those no longer needed; add no broad new exception. The ones affected
are the two CLAUDE.md tree lines (matched on exact text, trailing spaces included), the README
"remove the old empty" line and `NEW_DIFFUSION_POLICY_ARCH.md`'s `scripts/cluster/`.

Fix the real broken links: `policy/SAIL.md`'s `ROLLOUT.md`, and the five drifted ones in
`rollouts/baselines/ROLLOUT.md` (`_unpack`, `last_ee_wrench`, `Dispatcher.send`, `install`,
`request`), plus any the wider check newly finds.

### 5. `panda_control`

Remove the gitlink with `git rm`, and `rmdir` the empty folder if it is left behind. `git submodule status` then exits 0.

### Non-goals

No change to script behavior, config values, or anything inside a submodule. No rewrite of
LIBERO_SIM, ROLLOUT, SYSID, SAIL or BSPLINE_POLICY beyond links. Nothing claimed as tested on
the rig.

### Flow

```mermaid
flowchart LR
    OLD["CLAUDE.md, 800 lines"] -->|rules| NEW["CLAUDE.md, at most 330"]
    OLD -->|reasoning| HOMES["docs/, robot/, config/, tests/, runs/"]
    NOTES["seven live notes"] -->|move| HOMES2["docs/, robot/, rollouts/, policy/"]
    HAND["two handoff notes"] -->|findings, then delete| KEEP["docs/TROUBLESHOOTING.md, rollouts/REACH.md, robot/README.md"]
    README["README.md"] -->|index| HOMES & HOMES2 & KEEP
    CHECK["check_doc_refs.py"] -->|every current doc| README & NEW & HOMES & HOMES2 & KEEP
```

### Validation

Run from the repo root. Submodules are empty in this worktree: for the "downloaded" run use a
throwaway copy and, inside it, `git submodule update --init sysid/multi-fast policy/sail
policy/bspline_policy` then `git -C sysid/multi-fast submodule update --init stable-baselines3`
(public repos; `--filter=blob:none` clones are fine).

1. `test $(wc -l < CLAUDE.md) -le 330 && test $(wc -l < README.md) -le 170 && test $(wc -l < rollouts/REACH.md) -le 120`
2. `git ls-files | grep -E '^[^/]+\.md$'` prints only `CLAUDE.md` and `README.md`.
3. `git submodule status` exits 0, and `git ls-files -s panda_control` prints nothing.
4. `python3 tests/repo_tests/check_layout.py` exits 0.
5. `python3 tests/repo_tests/check_doc_refs.py` exits 77 here, with only `SKIP:` reasons, and
   exits 0 in the downloaded copy.
6. In a throwaway copy, a bad link added to `runs/README.md` makes 5 exit 1.
7. `git grep -nE '(REACH_PORT|RIGHT_ARM_RIG_HANDOFF|NEW_DIFFUSION_POLICY_ARCH|docker_instruct)' -- ':!docs/plans' ':!docs/maps'` prints nothing.
8. Every other mention of a moved note outside `docs/plans` and `docs/maps` gives its new path
   or is a working relative link (read `git grep -nE '(ENTRYPOINTS|EPISODE_HDF5|TRAIN_AND_EVAL|OSC_TORQUE_STACK|STUDENT_INPUT_PARITY)\.md'`).
9. `git grep -niE '^\s*-?\s*password\s*:' -- README.md docs ':!docs/plans'` prints nothing, and
   none of the password values in `git show af31875:README.md` appears in any tracked file.
   Do not write the values into a report.
10. `python3 tests/run_all.py --layer repo` and `--layer config` have no failure; every check
    outside `repo` that runs gives the same result as at `af31875`.
11. `git diff af31875 -- '*.py' '*.sh' '*.yaml' '*.json'` touches only comments, docstrings, help or
    message text, apart from `check_doc_refs.py`, `check_layout.py` and the `run_all.py` line.
    For Python, compare `ast.dump` of old and new with docstrings removed, then read what still differs.
12. `coverage.md` has a row for each of the 37 items and each old CLAUDE.md heading; every
    cited line says what the row claims, and no rule is weaker than in
    `git show af31875:CLAUDE.md`, corrections in Spec 1 aside.
13. Every command, path, flag and address in README.md, CLAUDE.md and `docs/TROUBLESHOOTING.md`
    matches the scripts and `config/`.

## Accepted Risks

| Risk | Why accepted | Round |
|------|--------------|-------|
| NUC and arm steps are checked against scripts, not on the rig | No robot access here; IDEA.md says so | planning |

## Check Once Built

| # | What to check | Round |
|---|---------------|-------|

## Review Rounds

### Round 1 — 2026-12-20

**Lanes:** claude (both lenses, only one family signed in); cross-family: no.

**Changed since Round N-1:** n/a (first round, whole Spec in scope)

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| both | major | Link check: how a missing file in an undownloaded submodule differs from a broken link | downgraded (minor) | Spec 4 already defined it by folder, recursively; made the typo case explicit |
| both | major | Exit 77's meaning to `run_all.py` not stated | downgraded (minor) | It is the existing `SKIP_EXIT` (`tests/run_all.py`); stated |
| both | major | `check_layout.py` exceptions not named | downgraded (minor) | Spec 4 already required re-keying and Validation 4 catches a miss; named them |
| both | major | Measured evidence behind rules could be dropped in the move | downgraded (minor) | Spec 1 already said reasoning is not lost; the figures are now named |
| both | minor | Which cameras are configured | upheld | Spec 1.2 names the keys and the profile file |
| both | minor | Say `rmdir` for the empty folder | upheld | Spec 5 |
| both | minor | Done card should say passwords stay in history | upheld | Logged below for the done card |
| both | minor | Give an automatic comment-only test | upheld | Validation 11 |
| both | minor | Downloaded copy must use the pinned commit | declined | `git submodule update --init` checks out the pinned commit |

Clean: no blocking or major finding upheld.

## Implementation Tasks

| # | Objective | Ownership boundary | Lane | Session id | Validation | Status |
|---|-----------|--------------------|------|-----------|------------|--------|
| T1 | Link check covers every doc; run_all line; remove panda_control | tests/repo_tests/check_doc_refs.py, tests/run_all.py entry, tests/README.md check lines, panda_control | standard (claude-sonnet-5-5) | wc-b6d9e33b7c76-worker | check exit codes, scratch-copy bad-link test, git submodule status | done |
| T2 | Move the notes, fix all references, write REACH.md and policy/cluster/README.md `tricky` | the nine notes, references in code/comments/docs, LIBERO_SIM/ROLLOUT/SAIL links, rollouts/REACH.md, policy/cluster/README.md | standard (claude-sonnet-5-5) | wc-b6d9e33b7c76-worker-2 | Spec validation 1-2,7-8, link script | done |
| T3 | CLAUDE.md, TROUBLESHOOTING, robot/README, destination docs, coverage.md `tricky` | CLAUDE.md, docs/TROUBLESHOOTING.md, robot/README.md, OSC_TORQUE_STACK.md, config/README.md, docs/ENTRYPOINTS.md, tests/README.md, runs/README.md, coverage.md, RIGHT_ARM_RIG_HANDOFF.md | standard (claude-sonnet-5-5) | wc-b6d9e33b7c76-worker-3 | line counts, link script, coverage spot checks | done |
| T4 | README.md rewrite; policy/README.md merge | README.md, policy/README.md | standard (claude-sonnet-5-5) | wc-b6d9e33b7c76-worker-4 | line count, password check, link script | done |

## Log

- 2026-12-20: overlap looks after creating this plan and before review: only the package coordinator is active; no overlap.
- For the done card: passwords stay in git history; `bringup.sh` starts the old controller; right arm base equals the left in `config/world.yaml` and its comments are stale.

- 2026-12-20 — T1 accepted (band: scout): scout read, matches Spec 4/5.
- 2026-12-20 — Choice: T1, check_doc_refs.py: mailto: links skipped
- 2026-12-20 — Choice: T1, check_doc_refs.py: unparsable #L fragment is a problem, not a crash
- 2026-12-20 — Choice: T1, check_doc_refs.py: SKIP lines print only when no problem
- 2026-12-20 — Choice: T1, check_doc_refs.py: tests/README.md left untouched
- 2026-12-20 — Choice: T1, worker didn't report its choices fully; I listed 5 more: .gitmodules parsed by regex; 'N references checked' line on every exit; unknown doc argument counts as a problem; git failure message to stdout; _rel returns absolute path outside repo. Scout noted `#L` prefix test would match heading anchors like #Limits (minor; lead to tighten to L\d+ if time).
- 2026-12-20 — T2 accepted (band: self, read by me; code diffs are text-only, claims spot-checked against tree).
- 2026-12-20 — Choice: T2, OSC_TORQUE_STACK.md: dropped the old 'two modifications' (DLS, dropped block) for the real flags; kept only measured figures that control.yaml or code state
- 2026-12-20 — Choice: T2, STUDENT_INPUT_PARITY.md: in-repo line cites replaced by function names
- 2026-12-20 — Choice: T2, STUDENT_INPUT_PARITY.md F9: described as config-driven, not 'fixed' (checkpoint value unchecked)
- 2026-12-20 — Choice: T2, REACH.md: dropped numbers table, first-hardware diff table and merge history; kept 0.17 m clearance marked 2026-09
- 2026-12-20 — Choice: T2, policy/cluster/README.md: <dockerhub-user> placeholder, pointer to policy/tillicum/
- 2026-12-20 — Choice: T2, ROLLOUT.md: left bspline_lead link alone (checker accepts it)
- 2026-12-20 — Choice: T2, ENTRYPOINTS.md:149 check description left for T3 (framos.py KD-tree docstring is out of scope, noted for the done card)
- 2026-12-20 — T4 accepted (band: bigger-scout): scout checked README against scripts/config; 7 fixes sent back and applied (link text, display_data note, Enter between episodes, venv order, open_fci description, one index line per doc). Upload-at-end claim kept: push_to_hub defaults True in the record script.
- 2026-12-20 — Choice: T4, README: dropped the 'remove old empty multi-fast/ baselines/ folders' step (its check_layout exception is now dead; lead re-keys)
- 2026-12-20 — Choice: T4, README: dropped ping prerequisites, single-arm hardware list, home-pose JSON note, 'gripper issues' line (config and TROUBLESHOOTING cover them)
- 2026-12-20 — Choice: T4, README: kept NUC addresses next to config links
- 2026-12-20 — Choice: T4, policy/README.md: rollout commands left in place, train_pipeline detail merged, ACT wording dropped
- 2026-12-20 — T3 accepted (band: self, tricky; I read CLAUDE.md in full, TROUBLESHOOTING in full, coverage head; figures cross-checked against control.yaml and OSC_TORQUE_STACK.md).
- 2026-12-20 — Choice: T3, figures for cross_coupling_compensation taken from control.yaml comments (301 poses, 0.88 median, 0.18 worst) and OSC_TORQUE_STACK.md; worker's own Choices are in reports/T3.md. I re-keyed check_layout.py exceptions myself (dropped README and two CLAUDE.md tree lines, NEW_DIFFUSION -> docs/TRAIN_AND_EVAL_SIM.md) and turned the policy/README.md yaml link into plain code text.
- 2026-12-20: the user chose to skip the rest of verification; remediation 2 was not re-checked.
