#!/usr/bin/env python3
"""Open and close one Franka Hand from the terminal, timing every command.

Connects only to the arm's gripper RPyC server (arms.yaml `gripper_rpyc_port`),
so the arm is never touched. Stop every robot script first. The hand allows one
connection and a new one cuts off the old; the next command on the cut-off one
kills the gripper server (SIGPIPE) until deploy_nuc_server.sh restarts it.

    python scripts/check_franka_gripper.py --arm left            # raw pylibfranka calls
    python scripts/check_franka_gripper.py --arm left --stack    # FrankaGripper.move() at control rate, as send_action calls it
    python scripts/check_franka_gripper.py --arm left --bench    # fixed timing sequence, no keys
    python scripts/check_franka_gripper.py --arm left --watch    # also report when the fingers actually moved

Times are measured from the key press. "started" is when the NUC began the
pylibfranka call; any time before that was spent waiting behind the previous
call, since calls run one at a time and hold the GIL for the whole motion.
--watch opens the connection in its own NUC process instead of the server and
forks a width sampler off it, so commands and samples share the one connection.
That is the only way to see the fingers while a call is running.
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import sys
import termios
import threading
import time
import tty
from contextlib import contextmanager

import rpyc

import franka_config as fc
from lerobot_robot_bimanual_franka.franka_gripper import FrankaGripper

RPYC_TIMEOUT_S = 30.0  # homing runs for several seconds inside one call
MOTION_THRESH_MM = 0.5
SETTLE_WAIT_S = 0.3
HELP = "keys: c close  o open  0-8 move to 0-80 mm  space toggle  s stop  h home  r read  q quit"

# Runs inside the NUC's gripper server (rpyc_classic). All times are its time.monotonic().
_REMOTE = r'''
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

_print_lock = threading.Lock()


def say(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def ms(seconds: float) -> str:
    return f"{seconds * 1e3:5.0f} ms"


def status(ok: bool, err: str) -> str:
    return "ok" if ok else (err or "returned False")


class Hand:
    """The Franka Hand behind the gripper RPyC server; times come back on the local clock.

    in_server opens the hand connection inside the server process, the path the
    robot uses. Otherwise it lives in its own NUC process with a width sampler.
    """

    def __init__(self, server_ip: str, port: int, robot_ip: str, in_server: bool = True):
        self.conn = rpyc.classic.connect(server_ip, port)
        self.conn._config["sync_request_timeout"] = RPYC_TIMEOUT_S
        self.conn.execute(_REMOTE)
        # Looked up once: a lookup is its own round trip, which lets queued calls reorder.
        ns = self.conn.namespace
        self._now, self._call, self._state = ns["now"], ns["call"], ns["state"]
        self.rtt, self.offset = self._sync_clock()
        self.g = self.proc = None
        if in_server:
            self.g = ns["make_gripper"](robot_ip)
        else:
            self.proc = ns["HandProc"](robot_ip)
            self._send, self._result = self.proc.send, self.proc.result
            self._send_lock = threading.Lock()
            self._sent = 0

    def _sync_clock(self, n: int = 20) -> tuple[float, float]:
        """(round trip, NUC minus local clock) from the fastest of n pings."""
        best = (float("inf"), 0.0)
        for _ in range(n):
            t0 = time.monotonic()
            remote = self._now()
            t1 = time.monotonic()
            if t1 - t0 < best[0]:
                best = (t1 - t0, remote - (t0 + t1) / 2)
        return best

    def local(self, t_nuc: float) -> float:
        return t_nuc - self.offset

    def nuc(self, t_local: float) -> float:
        return t_local + self.offset

    def call(self, name: str, *args) -> tuple[float, float, bool, str]:
        t0, t1, ok, err = self._call(self.g, name, *args) if self.proc is None else self._call_proc(name, *args)
        return self.local(t0), self.local(t1), ok, err

    def _call_proc(self, name: str, *args) -> tuple:
        with self._send_lock:
            n, self._sent = self._sent, self._sent + 1
            self._send(" ".join([name, *(repr(float(a)) for a in args)]))
        while True:
            row, alive = self._result(n)
            if row is not None:
                return row
            if not alive:
                raise RuntimeError(f"the hand process exited: {self.proc.error().strip()}")
            time.sleep(0.01)

    def state(self) -> dict:
        t0, t1, width, max_width, grasped, temp = self._state(self.g)
        return {"read_s": t1 - t0, "width_mm": width * 1e3, "max_mm": max_width * 1e3,
                "grasped": grasped, "temp_c": temp, "source": f"read_once {ms(t1 - t0).strip()}"}

    def close(self) -> None:
        try:
            if self.proc is not None:
                self.proc.stop()
            self.conn.close()
        except Exception:
            pass


class Watch:
    """Finger width from the hand process's sampler, on the local clock, in mm."""

    def __init__(self, hand: Hand):
        self.hand = hand
        self._window, self._latest = hand.proc.window, hand.proc.latest
        deadline = time.monotonic() + 5.0
        samples: tuple = ()
        while time.monotonic() < deadline and hand.proc.alive():
            samples = self._window(0.0, float("inf"))
            if len(samples) >= 20:
                break
            time.sleep(0.1)
        if len(samples) < 2:
            raise RuntimeError(f"the width sampler produced no data: {hand.proc.error().strip()}")
        self.period_s = statistics.median(b[0] - a[0] for a, b in zip(samples, samples[1:]))

    def samples(self, t0: float, t1: float) -> list[tuple[float, float]]:
        rows = self._window(self.hand.nuc(t0), self.hand.nuc(t1))
        return [(self.hand.local(t), w * 1e3) for t, w in rows]

    def describe(self, t_key: float, t_start: float, t_end: float) -> str:
        """When the fingers began and stopped moving around one call, from the key press."""
        time.sleep(max(0.0, t_end + SETTLE_WAIT_S - time.monotonic()))
        rows = self.samples(t_start - 0.5, t_end + SETTLE_WAIT_S)
        before = [w for t, w in rows if t <= t_start]
        after = [(t, w) for t, w in rows if t > t_start]
        if not after:
            return "fingers: no samples (sampler stopped?)"
        w0, w1 = (before[-1] if before else after[0][1]), after[-1][1]
        onset = next((t for t, w in after if abs(w - w0) > MOTION_THRESH_MM), None)
        if onset is None:
            return f"fingers: did not move ({w0:.1f} mm)"
        last_off = max(t for t, w in after if abs(w - w1) > MOTION_THRESH_MM)
        settled = next((t for t, _ in after if t > last_off), after[-1][0])
        return (f"fingers: moved at {ms(onset - t_key)}, stopped at {ms(settled - t_key)}"
                f"  ({w0:.1f} -> {w1:.1f} mm)")

    def state(self) -> dict:
        t, width, max_width, grasped, temp = self._latest()
        age = time.monotonic() - self.hand.local(t)
        return {"width_mm": width * 1e3, "max_mm": max_width * 1e3, "grasped": grasped,
                "temp_c": temp, "source": f"sampler, {ms(age).strip()} old"}


@contextmanager
def keypresses():
    """Single keys without Enter on a TTY; the first character of each line otherwise."""
    if not sys.stdin.isatty():
        yield (line[:1] or "\n" for line in sys.stdin)
        return
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        yield iter(lambda: sys.stdin.read(1), "")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def report_state(read) -> dict:
    st = read()
    say(f"width {st['width_mm']:.1f} mm of {st['max_mm']:.1f}, grasped {st['grasped']}, "
        f"{st['temp_c']:.0f} C  ({st['source']})")
    if st["max_mm"] <= 0.0:
        say("max width is 0: the hand is not homed, press h")
    return st


def run_raw(hand: Hand, watch: Watch | None, args) -> None:
    read_state = watch.state if watch else hand.state
    st = report_state(read_state)
    say(HELP)
    open_m, speed, force = args.open_mm / 1e3, args.speed, args.force
    closed = st["width_mm"] < args.open_mm / 2
    seq = itertools.count(1)
    inflight: dict[int, str] = {}
    lock = threading.Lock()
    workers: list[threading.Thread] = []

    def issue(label: str, name: str, *cargs) -> None:
        n = next(seq)
        t_key = time.monotonic()
        with lock:
            ahead = sorted(inflight)
            inflight[n] = label
        say(f"#{n} {label}" + (f"   (sent while #{', #'.join(map(str, ahead))} still running)" if ahead else ""))

        def work() -> None:
            try:
                t0, t1, ok, err = hand.call(name, *cargs)
            except Exception as e:
                say(f"#{n} {label}: RPC error {type(e).__name__}: {e}")
                return
            finally:
                with lock:
                    inflight.pop(n, None)
            say(f"#{n} {label:<16} started {ms(t0 - t_key)}   returned {ms(t1 - t_key)}   {status(ok, err)}")
            if watch:
                # Its own lookup queues behind any later command, so it prints separately.
                say(f"#{n} {watch.describe(t_key, t0, t1)}")

        th = threading.Thread(target=work, daemon=True)
        th.start()
        workers.append(th)

    def read() -> None:
        t_key = time.monotonic()
        s = read_state()
        say(f"   width {s['width_mm']:.1f} mm, grasped {s['grasped']}, {s['temp_c']:.0f} C"
            f"   ({s['source']}; answered {ms(time.monotonic() - t_key).strip()} after the key)")

    with keypresses() as keys:
        for key in keys:
            if key == "q":
                break
            if key == "c" or (key == " " and not closed):
                issue("close (grasp)", "grasp", 0.0, speed, force, 1.0, 1.0)
                closed = True
            elif key == "o" or key == " ":
                issue(f"open to {args.open_mm:.0f} mm", "move", open_m, speed)
                closed = False
            elif key in "012345678" and key:
                mm = 10.0 * int(key)
                issue(f"move to {mm:.0f} mm", "move", mm / 1e3, speed)
                closed = mm < args.open_mm / 2
            elif key == "s":
                issue("stop", "stop")
            elif key == "h":
                issue("home", "homing")
                closed = False
            elif key == "r":
                threading.Thread(target=read, daemon=True).start()
            elif key.strip():
                say(HELP)

    pending = [th for th in workers if th.is_alive()]
    if pending:
        say(f"waiting for {len(pending)} command(s) to return")
    for th in pending:
        th.join(RPYC_TIMEOUT_S)


def run_stack(server_ip: str, port: int, robot_ip: str, args) -> None:
    max_mm = FrankaGripper.GRIPPER_TRUE_MAX_MM
    fps = fc.control_fps()
    g = FrankaGripper(name=args.arm, server_ip=server_ip, robot_ip=robot_ip, port=port)
    last_key = [time.monotonic(), "start"]

    def timed(label: str, rpc):
        def wrapped(*a):
            t_key, key = last_key
            t0 = time.monotonic()
            say(f"   driver sent {label:<5} {ms(t0 - t_key)} after '{key}'")
            err = ""
            try:
                return rpc(*a)
            except Exception as e:
                err = f"   {type(e).__name__}: {e}"
                raise
            finally:
                t1 = time.monotonic()
                say(f"   {label:<5} returned {ms(t1 - t_key)} after '{key}' (call took {ms(t1 - t0).strip()}){err}")
        return wrapped

    g._rpc_grasp = timed("grasp", g._rpc_grasp)
    g._rpc_open = timed("open", g._rpc_open)
    g._rpc_home = timed("home", g._rpc_home)

    target = [max_mm]
    stop = threading.Event()

    def tick() -> None:
        while not stop.is_set():
            g.move(target[0], blocking=False)
            stop.wait(1.0 / fps)

    ticker = threading.Thread(target=tick, daemon=True)
    ticker.start()
    say(f"FrankaGripper.move() at {fps} Hz; target is a width in mm, below {max_mm / 2:.0f} closes")
    say(HELP.replace("  s stop", ""))

    def set_target(key: str, mm: float) -> None:
        last_key[:] = [time.monotonic(), key.replace(" ", "space")]
        target[0] = mm
        say(f"'{last_key[1]}': target {mm:.0f} mm")

    try:
        with keypresses() as keys:
            for key in keys:
                if key == "q":
                    break
                if key == "c":
                    set_target(key, 0.0)
                elif key == "o":
                    set_target(key, max_mm)
                elif key == " ":
                    set_target(key, max_mm if target[0] < max_mm / 2 else 0.0)
                elif key in "012345678" and key:
                    set_target(key, min(10.0 * int(key), max_mm))
                elif key == "h":
                    last_key[:] = [time.monotonic(), "h"]
                    threading.Thread(target=g.home, daemon=True).start()
                elif key == "r":
                    say(f"   driver position {g.position:.1f} mm (dead-reckoned; what the observation reports)")
                elif key == "s":
                    say("   FrankaGripper has no stop")
                elif key.strip():
                    say(HELP)
    finally:
        stop.set()
        ticker.join(1.0)
        g.close()


def run_bench(hand: Hand, watch: Watch | None, args) -> None:
    report_state(watch.state if watch else hand.state)
    open_m, speed, force = args.open_mm / 1e3, args.speed, args.force
    grasp = ("grasp", 0.0, speed, force, 1.0, 1.0)
    if watch:
        say(f"state packets             every {ms(watch.period_s).strip()} (the sampler holds the state stream)")
    else:
        reads = [hand.state()["read_s"] for _ in range(10)]
        say(f"read_once                 {ms(statistics.median(reads))}   median of 10; waits for the next state packet")

    def timed(label: str, name: str, *cargs) -> float:
        t_key = time.monotonic()
        t0, t1, ok, err = hand.call(name, *cargs)
        say(f"{label:<25} {ms(t1 - t0)}   started {ms(t0 - t_key).strip()} after sending   {status(ok, err)}")
        if watch:
            say(f"{'':<25} {watch.describe(t_key, t0, t1)}")
        return t1 - t0

    timed("open (setup)", "move", open_m, speed)
    zero = [timed(f"move to where it is {i + 1}/3", "move", open_m, speed) for i in range(3)]
    opens, closes = [], []
    for i in range(args.cycles):
        opens.append(timed(f"open  {i + 1}/{args.cycles}", "move", open_m, speed))
        closes.append(timed(f"close {i + 1}/{args.cycles}", *grasp))
    say(f"median call: zero-travel move {ms(statistics.median(zero)).strip()}, "
        f"open {ms(statistics.median(opens)).strip()}, close {ms(statistics.median(closes)).strip()}")

    timed("open (setup)", "move", open_m, speed)
    results: dict[str, tuple] = {}

    def fire(key: str, name: str, *cargs) -> None:
        t_key = time.monotonic()
        results[key] = (t_key, *hand.call(name, *cargs))

    a = threading.Thread(target=fire, args=("close", *grasp))
    b = threading.Thread(target=fire, args=("open", "move", open_m, speed))
    a.start()
    time.sleep(args.gap_s)
    b.start()
    a.join()
    b.join()
    kc, c0, c1, cok, cerr = results["close"]
    ko, o0, o1, ook, oerr = results["open"]
    say(f"back to back: close, then open {ms(ko - kc).strip()} later (times from the close)")
    say(f"  close  started {ms(c0 - kc)}   returned {ms(c1 - kc)}   {status(cok, cerr)}")
    say(f"  open   started {ms(o0 - kc)}   returned {ms(o1 - kc)}   {status(ook, oerr)}")
    say("  the open waited for the close to return" if o0 >= c1
        else "  the open started while the close was still running")
    if watch:
        time.sleep(SETTLE_WAIT_S)
        rows = watch.samples(kc, o1 + SETTLE_WAIT_S)
        if rows:
            t_min, w_min = min(rows, key=lambda r: r[1])
            say(f"  fingers got down to {w_min:.1f} mm at {ms(t_min - kc).strip()}, ended at {rows[-1][1]:.1f} mm")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", required=True, choices=("left", "right"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--stack", action="store_true",
                      help="send keys through FrankaGripper.move() at the control rate, as send_action does")
    mode.add_argument("--bench", action="store_true", help="run a fixed timing sequence instead of reading keys")
    ap.add_argument("--watch", action="store_true",
                    help="run the hand from its own NUC process with a width sampler, to time the finger motion")
    ap.add_argument("--speed", type=float, default=FrankaGripper._MOVE_SPEED_M_S, help="m/s (default: FrankaGripper's)")
    ap.add_argument("--force", type=float, default=FrankaGripper._DEFAULT_FORCE, help="grasp force in N (default: FrankaGripper's)")
    ap.add_argument("--open-mm", type=float, default=40.0, help="width 'o' opens to (FrankaGripper opens to 40)")
    ap.add_argument("--cycles", type=int, default=3, help="--bench open/close cycles")
    ap.add_argument("--gap-s", type=float, default=0.1, help="--bench delay from the close to the open sent behind it")
    ap.add_argument("--server-ip", help="override arms.yaml server_ip")
    ap.add_argument("--port", type=int, help="override arms.yaml gripper_rpyc_port")
    args = ap.parse_args()
    if args.stack and args.watch:
        ap.error("--watch cannot run with --stack: FrankaGripper needs the hand's one connection")

    spec = fc.arm(args.arm)
    if spec.gripper.kind != "franka_hand":
        sys.exit(f"the {args.arm} arm has a {spec.gripper.kind} gripper, not a Franka Hand")
    server_ip = args.server_ip or spec.server_ip
    port = args.port or spec.gripper_rpyc_port
    say(f"{args.arm} Franka Hand: gripper server {server_ip}:{port}, robot {spec.robot_ip}")

    hand = watch = None
    try:
        if args.stack:
            run_stack(server_ip, port, spec.robot_ip, args)
            return
        hand = Hand(server_ip, port, spec.robot_ip, in_server=not args.watch)
        say(f"RPC round trip {ms(hand.rtt).strip()}")
        if args.watch:
            watch = Watch(hand)
            say(f"width sampler running, one sample every {ms(watch.period_s).strip()}")
        if args.bench:
            run_bench(hand, watch, args)
        else:
            run_raw(hand, watch, args)
    except KeyboardInterrupt:
        pass
    except ConnectionRefusedError:
        sys.exit(f"nothing is listening on {server_ip}:{port}; start the {args.arm} arm's servers with "
                 f"scripts/deploy_nuc_server.sh {spec.nuc_host}")
    except RuntimeError as e:
        sys.exit(str(e))
    finally:
        if hand:
            hand.close()


if __name__ == "__main__":
    main()
