#!/usr/bin/env python3
"""Policy helpers: crop size, interpreter lookup, recipe fingerprint.

Stdlib only plus what the repo modules import at module top (none third-party).
Run: python tests/policy_tests/test_policy_helpers.py
"""

from __future__ import annotations

import os
import sys

from policy import diffusion_recipe, interpreters, train_common


def test_crop_size_is_the_fixed_fraction_of_the_frame():
    assert train_common.crop_size(84, 84) == (76, 76)
    for h, w in [(84, 84), (168, 336), (480, 640), (256, 256)]:
        ch, cw = train_common.crop_size(h, w)
        assert (ch, cw) == (round(h * train_common.CROP_FRACTION), round(w * train_common.CROP_FRACTION))
        assert 0 < ch <= h and 0 < cw <= w


def test_python_for_uses_the_backend_env_var():
    for backend, entry in interpreters.BACKENDS.items():
        var = entry[0]
        old = os.environ.get(var)
        os.environ[var] = "/some/where/python"
        try:
            assert interpreters.python_for(backend) == ["/some/where/python"], backend
        finally:
            if old is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old


def test_python_for_rejects_unknown_backend():
    try:
        interpreters.python_for("no-such-backend")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_fingerprint_is_stable_and_tracks_constants():
    first = diffusion_recipe.fingerprint()
    assert first == diffusion_recipe.fingerprint()
    assert first, "fingerprint is empty"
    old = diffusion_recipe.SEED
    try:
        diffusion_recipe.SEED = old + 1
        assert diffusion_recipe.fingerprint() != first
        assert diffusion_recipe.fingerprint()["SEED"] == old + 1
    finally:
        diffusion_recipe.SEED = old
    assert diffusion_recipe.fingerprint() == first

def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
