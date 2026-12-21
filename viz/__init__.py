"""Visualisation library; `python -m viz --help` lists the commands. Importing this
package needs nothing beyond the standard library."""


def render_run_pages(run_dir, out_dir=None, episode=None) -> list:
    """Write one page per episode of a run; returns the paths written.

    Imports viz.page on call, so `import viz` stays instant.
    """
    from viz.page import render_run_pages as _render

    return _render(run_dir, out_dir=out_dir, episode=episode)
