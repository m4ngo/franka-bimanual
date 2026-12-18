"""Where multi-fast lives, and the one place that puts it on sys.path.

multi-fast is a submodule with its own top-level packages (`utils`, `cfg`), so a
file that imports them calls add_to_path() first. This is the only module in the
repo that edits sys.path.
"""

import sys
from pathlib import Path

MULTIFAST_DIR = Path(__file__).resolve().parent / "multi-fast"


def add_to_path(*subdirs: str) -> None:
    """Put multi-fast at the front of sys.path, once.

    Each name in `subdirs` is a folder of multi-fast (e.g. "stable-baselines3");
    it is inserted once, right after multi-fast itself.
    """
    entry = str(MULTIFAST_DIR)
    if entry not in sys.path:
        sys.path.insert(0, entry)
    for name in subdirs:
        sub = str(MULTIFAST_DIR / name)
        if sub not in sys.path:
            sys.path.insert(sys.path.index(entry) + 1, sub)
