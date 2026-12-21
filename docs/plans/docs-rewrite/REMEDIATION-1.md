# Remediation 1

Gaps from verification attempt 1 (commit 9a7b138):

1. `check_layout.py` failed on `policy/README.md:159` (link target `pipelines/...`). Cause: the fix was in the working tree but not committed. Fixed: plain code text `policy/pipelines/libero-90-9.yaml`.
2. `OSC_TORQUE_STACK.md` gave 4974 Nm / 125 Nm / 4.7x to 1.4x for the `lambda_rcond` pose; `config/control.yaml` gives 622 Nm (rcond 0), 126 Nm (0.01), 2.3x to 1.0x. Fixed: the config figures; the 4974 Nm and 4.7x stay with `uncouple_pos_ori: false`. `coverage.md` row updated.
3. (minor) `sysid/` had no document link in the folder tree: added `sysid/SYSID.md` to its tree line. `calibration/` and `viz/` have no folder document; none exists, so none is linked.
4. (minor) Some rules run past three lines (`CLAUDE.md:142-149`, `:111-118`, `:159-165`, `:166-170`): left. The content is correct and the file is 286 lines.
