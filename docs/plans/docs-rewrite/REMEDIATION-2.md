# Remediation 2

Gaps from verification attempt 2 (commit 88e4a6e):

1. `rollouts/residual/STUDENT_INPUT_PARITY.md`: sim-side line cites into `sysid/multi-fast` (policy.py, dataset.py, robomimic.py, pointcloud.py, fast/utils.py, inference.py) did not land on the code they named. Fixed by dropping the line numbers and keeping file names; the header says so.
2. `policy/cluster/README.md:22`: said all four scripts take the same arguments; the `.slurm` takes none. Fixed.
