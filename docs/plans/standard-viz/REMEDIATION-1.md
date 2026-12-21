# Remediation 1 (verification attempt 1)

Gaps as reported by the verifier:
1. S7: `tests/viz_tests/test_episode_files.py` registered without the submodule need, but it imports `utils.sysid.episode_hdf5`; it failed instead of skipping.
2. S1: the built panel title "EE orientation error vs goal" (`viz/page_figure.py:174`) differs from the mockup's "EE orientation vs goal".
Setup note (not a gap): the verifier's worktree had an empty `sysid/multi-fast`, so the submodule tests could not run there.

Fixes (sub-lead, two one-line edits): `tests/run_all.py` entry gets `SUBMODULE`; the panel title matches the mockup.
