---
slug: workstation-setup
date: 2026-12-19
implemented-by: standard (claude sonnet 5.5)
verified-by:
  - round: 1
    lane: verifier (claude sonnet 5.5)
    checks: standard (claude sonnet 5.5)
---

# Completion Report — One-command workstation setup

Written for a hostile reviewer: every claim checkable.

## Spec coverage

| Spec item | Origin | Implemented at | Validated by |
|-----------|--------|----------------|--------------|
| S1 setup script, steps 1-10, flags, failure handling, dry-run | this run | operate/setup_workstation.sh (steps at lines 97, 112, 132, 140, 148, 171, 186, 207, 219, 250) | tests/check_setup_workstation.py; `--dry-run` |
| S2 remove local_module_check.sh, update mentions | this run | deleted; CLAUDE.md:172,498; README.md; config/README.md:27 | grep in Validation |
| S3 one venv location in docs and bringup hint | this run | CLAUDE.md:20; README.md; operate/bringup.sh | grep in Validation |
| S4 .gitignore `/.venv*/` | this run | .gitignore | `git check-ignore` |
| S5 offline test | this run | tests/check_setup_workstation.py | `python3 tests/check_setup_workstation.py` (11 checks pass) |

## Deviations from plan

None known. Under `--dry-run` the summary reports printed steps as "done" (config check says "not run"). An unused `pipinstall` helper remains in the script.

## Routers

CLAUDE.md updated (setup paragraph, venv line, script table row). No other router touched.

## Validation evidence

Re-run by the sub-lead on the T1 branch: `bash -n` ok; `check_setup_workstation.py` "all checks passed"; `check_layout.py` "ok (300 tracked files)"; `git check-ignore` printed `.venv/x .venv-sail/x .venv-bspline/x`; the grep printed nothing.
`check_doc_refs.py` exits 1 with 34 problems, all links into the empty `sysid/multi-fast` submodule; the same 34 occur on the base commit, so not caused by this change.
No real install was run (multi-GB download).

## Residual risks

Real install path untested here. `grep -q` under `pipefail` in the submodule check could in theory SIGPIPE git (minor).
