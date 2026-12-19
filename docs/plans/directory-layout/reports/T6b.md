# T6b report

Changed: CLAUDE.md (tree lines 149, 158, 159), NEW_DIFFUSION_POLICY_ARCH.md (lines 327, 328, 330, 434 now use ~/franka_ws/sysid/multi-fast/scripts/...), REACH_PORT.md:320, sysid/SYSID.md:207 (same form, `cd` kept so relative args behave as before), README.md:100 (policy/pipelines/example.yaml does not exist; now names libero-90-9.yaml, the only template), docker_instruct.md:69 (scripts/train_multigpu.sh -> policy/cluster/train_multigpu.sh).

Validation: `python3 tests/check_layout.py` then filtered to my files; `python3 -m py_compile sysid/tune.py sysid/panda_traj.py viz/*.py` printed `compiled`.

Remaining findings in my files, all false positives or allowed:
- `rollouts/baselines/...` flagged as baselines/ (CLAUDE.md 159/260/486/487/630, ENTRYPOINTS.md:42, README 132/135/136, TRAIN_AND_EVAL 180-201, viz/* docstrings): checker owner's known case.
- `.../` elision paths (REACH_PORT 55/56, RIGHT_ARM_RIG_HANDOFF 56-63, STUDENT_INPUT_PARITY:204): known case.
- README.md:192: the allowlisted "After updating deepblue" line.
- sysid/SYSID.md 180-182, sysid/tune.py 4-6: `sysid/data.hdf5` is a user-supplied example argument.
- sysid/panda_traj.py 3-4: scripts/ of the upstream tsrobcvai/panda_control repo.
- NEW_DIFFUSION_POLICY_ARCH.md 150, 366, 379, 400: these run on Tillicum inside /gpfs/scrubbed/$USER/multi-fast (the synced copy, folder name set by policy/tillicum/sync.sh). A path there cannot be written as sysid/multi-fast/... without being wrong; checker owner should allowlist.

## Choices
- NEW_DIFFUSION_POLICY_ARCH.md, REACH_PORT.md, SYSID.md: used `~/franka_ws/sysid/multi-fast/scripts/...` rather than dropping the `cd`, so relative args (logs/, cfg/) keep working.
- README.md:100: pointed at libero-90-9.yaml since example.yaml never existed in the new layout.
- Left the four Tillicum-side lines unchanged (see above).
