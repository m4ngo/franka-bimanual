# Remediation 1

Gap (verifier attempt 1, normal use): `policy/tillicum/sync.sh` stages `rollouts/libero_sim/sim_env.py`, which now does `from sysid.multifast import add_to_path`, but not `sysid/__init__.py` or `sysid/multifast.py`; the cluster dp policy server (`dp_server.sh`) failed with `ModuleNotFoundError: No module named 'sysid'`.

Task R1 (done by the sub-lead, two-line edit): add both files to the `code)` stage copy list at `policy/tillicum/sync.sh:48-49`. Check: `bash -n` clean; a scratch stage built with the same files imports `sysid.multifast`.
