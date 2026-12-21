---
slug: docs-rewrite
status: confirmed
mode: thorough
created: 2026-12-20
---

# Rewrite CLAUDE.md and the docs

## What we're building

A shorter CLAUDE.md that walks through the repo's new structure and keeps every hard rule,
and one sensible home for each of the other documents. The README becomes a correct, short
way in. The automatic link check covers all the current documents.

## Why — the problem

CLAUDE.md is 800 lines and mixes rules with long explanations, so the rules are hard to
find. Nine notes sit loose at the top level; two are old session handoffs that say to delete
them. The README gives start-up steps that have been replaced, and holds the machines' login
passwords in a public repository. The link check reads only three documents, so links in the
others break unnoticed.

## What good looks like

- CLAUDE.md is about 300 lines, and every hard rule in the old one is still stated in it.
- README.md and CLAUDE.md are the only notes at the top level. A reader can find any other
  document from an index in the README.
- The findings worth keeping from the two handoff notes are saved, and the notes are gone.
- The README's setup, NUC and single-arm steps match the code and config, and it holds no
  passwords.
- The link check covers every current document and passes with the submodules downloaded.
- The stray `panda_control` entry is gone.

## Not doing

- Changing what the robot, policies, config values or any script does.
- Rewriting the long method guides (LIBERO_SIM, ROLLOUT, SYSID, SAIL, BSPLINE_POLICY) beyond
  their links and text moved into them.
- Editing old plans in `docs/plans/`.
- Erasing the passwords from git history or changing them on the machines; that is the
  user's to do.

## Constraints

- No hard rule may be lost or weakened: frames, quaternions, limit layers, NUC placement
  and deployment, and config as the single source of values.
- Documents inside the submodules are not edited.
- Everything is checked without a robot. Rig steps that cannot be checked here are not
  claimed as tested.
