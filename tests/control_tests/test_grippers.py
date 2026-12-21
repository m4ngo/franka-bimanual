"""Gripper driver tests.

FrankaGripper is what the rig runs (the scripts pass r_gripper_ip == r_robot_ip,
so BimanualFranka._make_gripper picks it over WSG). Its commands block for the
whole motion on a single worker, so the interesting behaviour is what happens to
a command issued while the previous one is still moving.

Its measured width is covered end to end: the real driver and the real NUC-side
code against a local RPyC server and a simulated hand.

WSG still backs the bimanual scripts (gripper on 192.168.2.20/21) and is covered
against a loopback fake.

Run standalone (no pytest needed):

    python tests/control_tests/test_grippers.py
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lerobot_robot_bimanual_franka.franka_gripper import FrankaGripper
from lerobot_robot_bimanual_franka.wsg import WSG

MAX = FrankaGripper.GRIPPER_TRUE_MAX_MM


# --------------------------------------------------------------------------
# FrankaGripper -- the driver the rig actually uses
# --------------------------------------------------------------------------


class _FakeFranka:
    """FrankaGripper with the RPyC connection replaced by recorded, slow calls."""

    def __init__(self, call_duration_s=0.15):
        self.calls: list[str] = []
        self._duration = call_duration_s
        self._lock = threading.Lock()
        self.release = threading.Event()
        self.release.set()

        g = object.__new__(FrankaGripper)
        g.name = "test"
        g.do_print = False
        g.position_source = "estimated"
        g._position_mm = MAX
        g._executor = ThreadPoolExecutor(max_workers=1)
        g._controller = object()
        g._rpc_grasp = self._make("grasp")
        g._rpc_open = self._make("open")
        g._rpc_home = self._make("home")
        g._is_open = True
        g._position_ts = None
        g._last_send = 0.0
        g._lock = threading.Lock()
        g._pending = None
        g._running = False
        g._inflight = None   # only read by the pre-fix driver
        g._last_done = None
        self.g = g

    def _make(self, label):
        def rpc(*_args):
            with self._lock:
                self.calls.append(label)
            self.release.wait(timeout=5.0)
            time.sleep(self._duration)
        return rpc

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self.calls)

    def idle(self, timeout=5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.g._lock:
                if not self.g._running and self.g._pending is None:
                    return True
            time.sleep(0.005)
        return False

    def close(self):
        self.release.set()
        self.g._executor.shutdown(wait=False)


def _wait(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.005)
    return False


def test_open_issued_during_a_grasp_still_reaches_the_gripper():
    """The reported failure: after closing, the gripper refuses to open.

    grasp() blocks for the whole motion. _submit used to DROP any command
    arriving while the worker was busy -- but move() had already committed
    `_is_open = True`, so the elif that issues open() never fired again and the
    gripper stayed shut until reconnect.
    """
    f = _FakeFranka()
    try:
        f.release.clear()                      # hold the grasp mid-motion
        f.g.move(0.0)                          # close
        assert _wait(lambda: f.snapshot() == ["grasp"]), f"grasp never ran: {f.snapshot()}"

        f.g._last_send = 0.0                   # bypass the 0.5 s debounce, not under test
        f.g.move(MAX)                          # open, while the grasp is still running
        assert f.g._is_open is True, "move() did not record the open intent"

        f.release.set()
        assert _wait(lambda: "open" in f.snapshot()), (
            f"open was dropped; gripper stays shut. calls={f.snapshot()}")
        assert f.idle()
        assert f.snapshot()[-1] == "open", f"last command was not the open: {f.snapshot()}"
    finally:
        f.close()
    return f"calls={f.snapshot()}"


def test_state_never_desyncs_from_the_last_executed_command():
    """_is_open is the driver's belief about the hardware; the last command the
    hardware actually ran must agree with it, whatever the timing."""
    f = _FakeFranka(call_duration_s=0.02)
    try:
        f.release.clear()
        for i in range(8):
            f.g._last_send = 0.0
            f.g.move(0.0 if i % 2 == 0 else MAX)
        f.release.set()
        assert f.idle()
        last = f.snapshot()[-1]
        want = "open" if f.g._is_open else "grasp"
        assert last == want, f"_is_open={f.g._is_open} but last command was {last}"
    finally:
        f.close()


def test_a_close_after_homing_reaches_the_gripper():
    """Homing a closed hand opens it, so the next close is not a repeat."""
    f = _FakeFranka()
    try:
        f.g.move(0.0)
        assert f.idle()
        f.g.home()
        f.g._last_send = 0.0
        f.g.move(0.0)
        assert f.idle()
        assert f.snapshot() == ["grasp", "home", "grasp"], f"close was dropped: {f.snapshot()}"
    finally:
        f.close()


def test_commands_coalesce_instead_of_queueing():
    """Latest-wins, not replay: a burst issued during one blocking motion must
    collapse to a single follow-up, or stale commands fire seconds late."""
    f = _FakeFranka()
    try:
        f.release.clear()
        f.g.move(0.0)
        assert _wait(lambda: len(f.snapshot()) == 1)
        for i in range(10):                    # burst while the worker is busy, ending on open
            f.g._last_send = 0.0
            f.g.move(0.0 if i % 2 == 0 else MAX)
        f.release.set()
        assert f.idle()
        assert f.snapshot() == ["grasp", "open"], (
            f"expected the burst to coalesce to one: {f.snapshot()}")
    finally:
        f.close()
    return f"10 commands during one motion -> {len(f.snapshot())} calls"


def test_position_is_stamped_when_the_motion_starts():
    """Position is dead-reckoned from _position_ts, so stamping it at queue time
    reports a motion that has not begun -- a queued command can sit behind a
    blocking grasp for most of a second."""
    f = _FakeFranka()
    try:
        f.release.clear()
        f.g.move(0.0)
        assert _wait(lambda: f.snapshot() == ["grasp"])
        f.g._last_send = 0.0
        f.g.move(MAX)                          # queued behind the grasp
        queued_ts = f.g._position_ts
        time.sleep(0.15)
        f.release.set()
        assert _wait(lambda: "open" in f.snapshot())
        assert f.g._position_ts is not None and f.g._position_ts > queued_ts, (
            "position clock started before the motion did")
    finally:
        f.close()


class _FakeHand(_FakeFranka):
    """_FakeFranka whose grasp behaves like the FR3 hand on mario: a grasp issued
    while it already holds an object stalls, then raises "Command failed!"."""

    STALL_S = 0.4   # 5.3 s on the hardware

    def __init__(self):
        super().__init__(call_duration_s=0.05)
        self.holding = False
        self.failures = 0

        def grasp(*_args):
            with self._lock:
                self.calls.append("grasp")
            self.release.wait(timeout=5.0)
            if self.holding:
                time.sleep(self.STALL_S)
                self.failures += 1
                raise RuntimeError("libfranka gripper: Command failed!")
            time.sleep(self._duration)
            self.holding = True

        def open_(*_args):
            with self._lock:
                self.calls.append("open")
            time.sleep(self._duration)
            self.holding = False

        self.g._rpc_grasp = grasp
        self.g._rpc_open = open_


def test_flicker_during_a_grasp_does_not_regrasp_a_held_object():
    """Rollout 20261007_125107 ep 1: the policy's target went close, open, close
    while the first grasp was still closing. Coalescing replaced the queued open
    with a second grasp, which ran onto the held bowl, stalled 5.3 s and raised --
    and the policy's real open, queued behind it, waited out the stall."""
    f = _FakeHand()
    try:
        f.release.clear()                      # first grasp still closing
        f.g.move(0.0)
        assert _wait(lambda: f.snapshot() == ["grasp"])
        f.g._last_send = 0.0
        f.g.move(MAX)                          # flicker open: queued
        f.g._last_send = 0.0
        f.g.move(0.0)                          # back to close: replaces the open
        f.release.set()
        assert f.idle()
        assert f.snapshot() == ["grasp"], f"re-grasped a held object: {f.snapshot()}"

        t0 = time.monotonic()
        f.g._last_send = 0.0
        f.g.move(MAX)                          # the real release
        assert f.idle()
        took = time.monotonic() - t0
        assert f.snapshot() == ["grasp", "open"], f.snapshot()
        assert f.failures == 0 and took < f.STALL_S, (
            f"open waited {took:.2f}s behind a stalled grasp")
    finally:
        f.close()
    return f"release took {took * 1e3:.0f} ms"


def test_a_failed_command_is_not_skipped_on_retry():
    """Only a command that COMPLETED is skipped when repeated: after a failure the
    hand's state is unknown, so the same command must be allowed through."""
    f = _FakeHand()
    try:
        f.holding = True                       # hand already closed on something
        f.g.move(0.0)                          # this grasp stalls and fails
        assert f.idle()
        assert f.failures == 1 and f.g._last_done is None
        f.holding = False
        f.g._is_open = True                    # policy asks to close again
        f.g._last_send = 0.0
        f.g.move(0.0)
        assert f.idle()
        assert f.snapshot() == ["grasp", "grasp"], f.snapshot()
    finally:
        f.close()


# --------------------------------------------------------------------------
# FrankaGripper's measured width -- the real driver and NUC-side code
# --------------------------------------------------------------------------

# Stands in for pylibfranka on the "NUC". The width lives in a file because the hand
# process forks: the parent moves the fingers, the child reads them.
_FAKE_PYLIBFRANKA = """
import os, struct, time

DIR = os.environ["FAKE_HAND_DIR"]
SPEED = 0.1  # m/s

class State:
    max_width, is_grasped, temperature = 0.08, False, 30

class Gripper:
    def __init__(self, ip):
        self.fd = os.open(os.path.join(DIR, "width"), os.O_RDWR | os.O_CREAT)
        self._put(0.08)

    def _put(self, w):
        os.pwrite(self.fd, struct.pack("d", w), 0)

    def _get(self):
        return struct.unpack("d", os.pread(self.fd, 8, 0))[0]

    def _go(self, target):
        while abs(self._get() - target) > 1e-9:
            w = self._get()
            step = SPEED * 0.005
            self._put(max(target, w - step) if target < w else min(target, w + step))
            time.sleep(0.005)
        return True

    def read_once(self):
        while os.path.exists(os.path.join(DIR, "freeze")):
            time.sleep(0.01)
        time.sleep(0.01)
        s = State()
        s.width = self._get()
        return s

    def homing(self):
        return self._go(0.08)

    def move(self, width, speed):
        return self._go(width)

    def grasp(self, width, speed, force, eps_in, eps_out):
        path = os.path.join(DIR, "object")
        stop = float(open(path).read()) if os.path.exists(path) else 0.0
        return self._go(max(width, stop))
"""


class _LocalHand:
    """The arm's gripper server on this machine, holding a simulated hand."""

    def __init__(self, **kwargs):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "pylibfranka.py").write_text(_FAKE_PYLIBFRANKA)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        code = ("import sys; from rpyc.utils.server import ThreadedServer; "
                "from rpyc.core.service import SlaveService; "
                "ThreadedServer(SlaveService, hostname='127.0.0.1', port=int(sys.argv[1])).start()")
        self.server = subprocess.Popen(
            [sys.executable, "-c", code, str(port)], stderr=subprocess.DEVNULL,
            env={**os.environ, "FAKE_HAND_DIR": str(self.dir),
                 "PYTHONPATH": os.pathsep.join([str(self.dir), os.environ.get("PYTHONPATH", "")])})
        deadline = time.monotonic() + 15.0
        while True:
            try:
                self.g = FrankaGripper(name="test", server_ip="127.0.0.1", robot_ip="x", port=port, **kwargs)
                break
            except ConnectionRefusedError:
                assert time.monotonic() < deadline, "the local RPyC server never came up"
                time.sleep(0.1)

    def command(self, mm: float) -> None:
        self.g._last_send = 0.0
        self.g.move(mm)

    def close(self):
        (self.dir / "freeze").unlink(missing_ok=True)
        self.g.close()
        self.server.terminate()
        self.server.wait(5.0)
        self.tmp.cleanup()


def test_measured_width_follows_the_fingers():
    """The position is what the hand reads: during a motion, at the 40 mm it really opens
    to, and on the object that stopped it. The old estimate said 0 for a held object."""
    h = _LocalHand()
    try:
        assert h.g.home() and _wait(lambda: abs(h.g.position - 40.0) < 0.5), h.g.position
        assert h.g.at(MAX), "an open hand does not count as open"
        assert MAX == 40.0, "an open hand must read 1.0"

        (h.dir / "object").write_text("0.025")
        h.command(0.0)
        seen = []
        assert _wait(lambda: (seen.append(h.g.position), not h.g._running and seen[-1] < 25.5)[1])
        assert any(26.0 < w < 39.0 for w in seen), f"no width read during the motion: {seen}"
        assert abs(h.g.position - 25.0) < 0.5, f"holding a 25 mm object, reports {h.g.position}"
        assert h.g.at(0.0) and not h.g.at(MAX), "a close stopped by an object is over"
        assert h.g.position_age_s < FrankaGripper._STALE_AFTER_S

        h.command(MAX)
        assert _wait(lambda: h.g.position > 39.5), h.g.position
        t0 = time.perf_counter()
        for _ in range(1000):
            h.g.position
        per_read_us = (time.perf_counter() - t0) * 1e3
    finally:
        h.close()
    return f"held at 25 mm, {per_read_us:.1f} us per read"


def test_lost_readings_hold_the_last_width_and_warn_once():
    """Never a silent fall back to the estimate."""
    h = _LocalHand()
    seen: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda r: seen.append(r.getMessage())
    log = logging.getLogger("lerobot_robot_bimanual_franka.franka_gripper")
    log.addHandler(handler)
    try:
        h.g.home()
        assert _wait(lambda: abs(h.g.position - 40.0) < 0.5)
        (h.dir / "freeze").touch()
        assert _wait(lambda: any("no new width" in m for m in seen)), seen
        h.command(0.0)
        time.sleep(0.7)
        assert abs(h.g.position - 40.0) < 0.5, "did not hold the last measured width"
        (h.dir / "freeze").unlink()
        assert _wait(lambda: h.g.position < 1.0), "readings did not recover"
        assert _wait(lambda: any("are back" in m for m in seen)), seen
        assert sum("no new width" in m for m in seen) == 1, seen
    finally:
        log.removeHandler(handler)
        h.close()


def test_the_estimate_is_only_reported_when_asked_for():
    h = _LocalHand(position_source="estimated")
    try:
        h.g.home()
        assert h.g.position == MAX and h.g.at(MAX), "the estimate does not call an open hand open"
        assert _wait(lambda: abs(h.g._measured[0] - 40.0) < 0.5)
        (h.dir / "object").write_text("0.025")
        h.command(0.0)
        assert _wait(lambda: h.g.position == 0.0), "the old estimate ends a close at 0 mm"
        assert _wait(lambda: abs(h.g._measured[0] - 25.0) < 0.5)
    finally:
        h.close()
    try:
        FrankaGripper(position_source="guess")
    except ValueError:
        return
    raise AssertionError("accepted an unknown position source")


# --------------------------------------------------------------------------
# WSG -- still used by the bimanual scripts
# --------------------------------------------------------------------------


class FakeWSG:
    """Minimal GCL responder: records every command line it is sent."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.lines: list[str] = []
        self._lock = threading.Lock()
        self._conn: socket.socket | None = None
        self._stop = threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        self._conn, _ = self.sock.accept()
        self._conn.settimeout(0.2)
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = self._conn.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode().strip()
                if not line:
                    continue
                with self._lock:
                    self.lines.append(line)
                if line.startswith("FSACK"):
                    self.send("ACK FSACK")
                elif line.startswith("POS?"):
                    self.send("POS=42.0")

    def send(self, text: str):
        if self._conn is not None:
            try:
                self._conn.sendall((text + "\n").encode())
            except OSError:
                pass

    def commands(self, prefix: str) -> list[str]:
        with self._lock:
            return [ln for ln in self.lines if ln.startswith(prefix)]

    def clear(self):
        with self._lock:
            self.lines.clear()

    def close(self):
        self._stop.set()
        for s in (self._conn, self.sock):
            try:
                if s is not None:
                    s.close()
            except OSError:
                pass


def _connect_wsg():
    fake = FakeWSG()
    g = WSG(name="test", TCP_IP="127.0.0.1", TCP_PORT=fake.port, do_print=False)
    assert _wait(lambda: fake.commands("FSACK")), "driver never sent FSACK"
    fake.clear()
    return fake, g


def test_wsg_move_is_rate_capped():
    """The rate cap used to be unreachable: `dirty or elapsed >= cap and target
    is not None` binds `and` tighter than `or`, so a changed target bypassed the
    cap and every policy step preempted the previous motion plan."""
    fake, g = _connect_wsg()
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.5:
            g.move(20.0)
            time.sleep(0.01)
            g.move(90.0)
            time.sleep(0.01)
        time.sleep(0.15)
        moves = fake.commands("MOVE")
        ceiling = int(0.65 / WSG._MIN_MOVE_INTERVAL_S) + 2
        assert len(moves) <= ceiling, f"{len(moves)} MOVEs in 0.5 s, cap allows ~{ceiling}"
        assert len(moves) >= 2, f"rate cap starved the gripper entirely: {moves}"
    finally:
        g.close(); fake.close()
    return f"{len(moves)} MOVEs over 0.5 s at a {WSG._MIN_MOVE_INTERVAL_S}s cap"


def test_wsg_unchanged_target_is_not_resent():
    """A settled target must go quiet. Re-sending into a gripper already closed
    on a workpiece is what kept the axis faulting."""
    fake, g = _connect_wsg()
    try:
        g.move(60.0)
        assert _wait(lambda: fake.commands("MOVE"))
        time.sleep(0.05)
        fake.clear()
        time.sleep(0.5)
        assert fake.commands("MOVE") == [], f"re-sent a settled target: {fake.commands('MOVE')}"
        assert fake.commands("POS?"), "stopped polling position"
    finally:
        g.close(); fake.close()


def test_wsg_faulted_axis_is_cleared_before_the_next_move():
    """A MOVE that ends with the axis blocked -- every grasp -- leaves the WSG
    rejecting the next MOVE. move() is fire-and-forget, so the error was dropped
    and nothing cleared it."""
    fake, g = _connect_wsg()
    try:
        g.move(10.0)
        assert _wait(lambda: fake.commands("MOVE"))
        fake.send("ERR MOVE 12")
        assert _wait(lambda: g._move_error)
        fake.clear()

        g.move(100.0)
        assert _wait(lambda: fake.commands("MOVE")), "no MOVE issued after the fault"
        assert fake.commands("STOP"), "faulted axis was never cleared; gripper stays shut"
        assert fake.lines.index("STOP()") < next(
            i for i, ln in enumerate(fake.lines) if ln.startswith("MOVE")
        ), "STOP must precede the recovering MOVE"
        assert not g._move_error, "error flag not consumed"
    finally:
        g.close(); fake.close()


def test_wsg_no_stop_without_a_fault():
    """The clear is recovery, not routine traffic."""
    fake, g = _connect_wsg()
    try:
        g.move(30.0)
        assert _wait(lambda: fake.commands("MOVE"))
        time.sleep(0.15)
        g.move(80.0)
        assert _wait(lambda: len(fake.commands("MOVE")) >= 2)
        assert fake.commands("STOP") == [], "emitted STOP with no fault outstanding"
    finally:
        g.close(); fake.close()


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = []
    for t in tests:
        try:
            note = t()
            print(f"  PASS  {t.__name__}" + (f"   [{note}]" if note else ""))
        except Exception as e:  # noqa: BLE001
            failed.append(t.__name__)
            print(f"  FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed"
          + (f"  FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
