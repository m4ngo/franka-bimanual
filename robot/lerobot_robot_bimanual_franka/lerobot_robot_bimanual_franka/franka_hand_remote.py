"""Code FrankaGripper and operate/check_franka_gripper.py run on the NUC.

Sent over RPyC with conn.execute, so nothing is deployed. It runs inside the arm's
gripper server (rpyc_classic); all times are the NUC's time.monotonic().

`HandProc` gives the hand its own process. pylibfranka's Gripper calls hold the GIL
for the whole motion, so one process cannot command the hand and read its width at
the same time, and the hand accepts only one connection. So the process opens the
connection and forks: the parent sends commands, the child reads the width.
"""

HAND_REMOTE = r'''
import os
import subprocess
import sys
import tempfile
import time
from collections import deque

import pylibfranka as _pf

# One hand connection for both: the fork's child reads only its UDP state socket,
# the parent only its TCP command socket.
_HAND_SRC = """
import os, signal, sys, time
import pylibfranka as pf
g = pf.Gripper(sys.argv[1])
child = os.fork()
if child == 0:
    parent = os.getppid()
    try:
        with open(sys.argv[2], "a", buffering=1) as fh:
            while os.getppid() == parent:
                s = g.read_once()
                fh.write("%.6f %.6f %.6f %d %.1f\\n" % (time.monotonic(), s.width, s.max_width, s.is_grasped, s.temperature))
    except BaseException as e:
        sys.stderr.write("sampler: %s: %s\\n" % (type(e).__name__, e))
        sys.stderr.flush()
    os._exit(0)
with open(sys.argv[3], "a", buffering=1) as out:
    for line in sys.stdin:
        name, *args = line.split()
        t0 = time.monotonic()
        try:
            ok, err = bool(getattr(g, name)(*map(float, args))), ""
        except Exception as e:
            ok, err = False, "%s: %s" % (type(e).__name__, e)
        out.write("%.6f %.6f %d %s\\n" % (t0, time.monotonic(), ok, " ".join(err.split())))
os.kill(child, signal.SIGKILL)
os._exit(0)
"""


def now():
    return time.monotonic()


def make_gripper(ip):
    return _pf.Gripper(ip)


def call(g, name, *args):
    t0 = time.monotonic()
    try:
        ok, err = bool(getattr(g, name)(*args)), ""
    except Exception as e:
        ok, err = False, "%s: %s" % (type(e).__name__, e)
    return (t0, time.monotonic(), ok, err)


def state(g):
    t0 = time.monotonic()
    s = g.read_once()
    return (t0, time.monotonic(), s.width, s.max_width, bool(s.is_grasped), float(s.temperature))


class HandProc:
    """The hand connection in its own process: commands in on stdin, results and samples out to files."""

    def __init__(self, ip):
        fd, base = tempfile.mkstemp(prefix="gripper_check_")
        os.close(fd)
        self.paths = (base, base + ".state", base + ".results", base + ".err")
        for path in self.paths[1:3]:
            open(path, "w").close()
        self.err = open(self.paths[3], "w")
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _HAND_SRC, ip, self.paths[1], self.paths[2]],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.err, text=True)
        self.fhs = {"state": open(self.paths[1]), "result": open(self.paths[2])}
        self.tails = {"state": "", "result": ""}
        self.samples = deque(maxlen=100000)
        self.last = None
        self.results = []
        self.stopped = False

    def _lines(self, key):
        self.tails[key] += self.fhs[key].read()
        *lines, self.tails[key] = self.tails[key].split("\n")
        return lines

    def _pull(self):
        for line in self._lines("state"):
            t, w, mx, grasped, temp = line.split()
            self.samples.append((float(t), float(w)))
            self.last = (float(t), float(w), float(mx), grasped == "1", float(temp))
        for line in self._lines("result"):
            t0, t1, ok, err = line.split(" ", 3)
            self.results.append((float(t0), float(t1), ok == "1", err))

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def result(self, n):
        self._pull()
        return (self.results[n] if n < len(self.results) else None, self.proc.poll() is None)

    def window(self, t0, t1):
        self._pull()
        return tuple(s for s in self.samples if t0 <= s[0] <= t1)

    def latest(self):
        self._pull()
        return self.last

    def latest_age(self):
        """(seconds since the newest sample, width in m), or None before the first one."""
        self._pull()
        return None if self.last is None else (time.monotonic() - self.last[0], self.last[1])

    def alive(self):
        return self.proc.poll() is None

    def error(self):
        self.err.flush()
        with open(self.paths[3]) as fh:
            return fh.read()[-2000:]

    def stop(self):
        if self.stopped:
            return
        self.stopped = True
        try:
            self.proc.stdin.close()
            self.proc.wait(10.0)
        except Exception:
            self.proc.kill()
        for fh in (*self.fhs.values(), self.err):
            fh.close()
        for path in self.paths:
            try:
                os.remove(path)
            except OSError:
                pass

    __del__ = stop
'''
