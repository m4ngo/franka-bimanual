#!/usr/bin/env python3
"""`python -m viz episode` under the file name the multi-fast sim replays call.

`sysid/multi-fast/utils/sysid/episode_hdf5.plot_with_workstation` runs
`viz/plot_episodes.py <episodes.hdf5> --sim <sim_replay.hdf5>`. Use `python -m viz episode`
everywhere else; delete this file once multi-fast calls that.
"""

import sys

from viz.cli import main

if __name__ == "__main__":
    sys.exit(main(["episode", *sys.argv[1:]]))
