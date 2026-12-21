"""Franka Hand driver with non-blocking width commands and a measured position.

The hand runs in its own process on the NUC, reached over the arm's gripper RPyC
port and separate from the torque server (franka_hand_remote.HandProc). One half
of that process sends commands, the other keeps reading the finger width, so the
width is known while a motion runs. A reader thread here keeps the newest width
cached; `position` never waits on the network.

pylibfranka's `grasp()` and `move()` block until the motion finishes. A single
background worker waits for them off the caller thread; a command that arrives
meanwhile replaces the one queued behind it.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import time
import threading

import franka_config as fc  # type: ignore
import rpyc

from .franka_hand_remote import HAND_REMOTE

logger = logging.getLogger(__name__)

_HAND = fc.control("gripper.franka_hand")
POSITION_SOURCES = ("measured", "estimated")


class FrankaGripper:
    GRIPPER_TRUE_MAX_MM = _HAND["open_width_mm"]  # open, and what 1.0 stands for
    _MOVE_SPEED_M_S = _HAND["move_speed_m_s"]
    _DEFAULT_FORCE = _HAND["grasp_force_n"]
    _MIN_COMMAND_INTERVAL_S = _HAND["min_command_interval_s"]
    _POLL_INTERVAL_S = _HAND["poll_interval_s"]
    _STALE_AFTER_S = _HAND["stale_after_s"]
    _START_OFFSET_S = _HAND["estimate"]["start_delay_s"]
    _INTERPOLATE_SPEED = _HAND["estimate"]["speed_mm_s"]

    def __init__(self, name: str = "", server_ip: str = "", robot_ip: str = "", port: int = 0,
                 position_source: str = _HAND["position_source"], do_print: bool = False):
        if position_source not in POSITION_SOURCES:
            raise ValueError(f"gripper position source {position_source!r}: use one of {POSITION_SOURCES}")
        self.name = name
        self.position_source = position_source
        self.do_print = do_print
        self._position_mm = self.GRIPPER_TRUE_MAX_MM
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"{name}gripper")
        self._is_open = True
        self._position_ts: float | None = None
        self._last_send: float = time.time()
        # Worker handoff: at most one command in flight, at most one queued.
        self._lock = threading.Lock()
        self._pending: tuple | None = None
        self._running = False
        # The last command the hand completed without raising, so a repeat is skipped.
        self._last_done = None

        self._measured: tuple[float, float] | None = None  # (mm, local time.monotonic())
        self._warned = False
        self._stop = threading.Event()

        self._conn = rpyc.classic.connect(server_ip, port)
        self._conn._config["sync_request_timeout"] = _HAND["rpyc_timeout_s"]
        self._conn.execute(HAND_REMOTE)
        # One request at a time on the connection: the reader and the worker share it.
        self._io = threading.Lock()
        self._sent = 0
        self._controller = self._conn.namespace["HandProc"](robot_ip)
        self._rpc_home, self._rpc_grasp, self._rpc_open = self._hand_home, self._hand_grasp, self._hand_open
        try:
            self._await_first_width()
        except Exception:
            self._disconnect()
            raise
        self._reader = threading.Thread(target=self._read_loop, daemon=True, name=f"{name}gripper-width")
        self._reader.start()

    # ------------------------------------------------------------ hand process

    def _hand_call(self, hand, name: str, *args: float) -> bool:
        """One Gripper method in the hand process; returns when it does, raises what it raised."""
        with self._io:
            n, self._sent = self._sent, self._sent + 1
            hand.send(" ".join([name, *(repr(float(a)) for a in args)]))
        while True:
            with self._io:
                row, alive = hand.result(n)
                error = "" if row is not None or alive else hand.error().strip()
            if row is not None:
                ok, err = bool(row[2]), str(row[3])
                if err:
                    raise RuntimeError(err)
                return ok
            if not alive:
                raise RuntimeError(f"the hand process on the NUC exited: {error}")
            time.sleep(0.01)

    def _hand_home(self, hand) -> bool:
        self._hand_call(hand, "homing")
        return self._hand_open(hand, self._MOVE_SPEED_M_S)

    def _hand_grasp(self, hand, width_m: float, speed_m_s: float, force_n: float) -> bool:
        # Wide epsilons: we want the fingers to close and hold, not to assert that
        # an object of a known width ended up between them.
        return self._hand_call(hand, "grasp", width_m, 1.0, force_n, 1.0, 1.0)

    def _hand_open(self, hand, speed_m_s: float) -> bool:
        return self._hand_call(hand, "move", self.GRIPPER_TRUE_MAX_MM / 1e3, min(speed_m_s, self._MOVE_SPEED_M_S))

    # ---------------------------------------------------------- measured width

    def _read_width(self) -> bool:
        """Cache the newest width, stamped with when the hand was at it. False if there is none."""
        with self._io:
            t0 = time.monotonic()
            sample = self._controller.latest_age()
            t1 = time.monotonic()
        if sample is None:
            return False
        age_s, width_m = sample
        self._measured = (float(width_m) * 1e3, (t0 + t1) / 2 - float(age_s))
        return True

    def _await_first_width(self) -> None:
        deadline = time.monotonic() + _HAND["connect_timeout_s"]
        while not self._read_width():
            with self._io:
                error = None if self._controller.alive() else self._controller.error().strip()
            if error is not None or time.monotonic() > deadline:
                raise RuntimeError(f"no width from the {self.name} Franka Hand: {error or 'timed out'}")
            time.sleep(0.05)

    def _read_loop(self) -> None:
        while not self._stop.wait(self._POLL_INTERVAL_S):
            error = ""
            try:
                self._read_width()
            except Exception as e:
                error = f": {type(e).__name__}: {e}"
            self._check_fresh(error)

    def _check_fresh(self, error: str = "") -> None:
        """Warn once when readings stop, and once when they return."""
        stale = self.position_age_s > self._STALE_AFTER_S
        if stale and not self._warned:
            logger.warning("%s gripper: no new width for %.1f s, reporting the last one (%.1f mm)%s",
                           self.name, self.position_age_s, self._measured[0], error)
        elif self._warned and not stale:
            logger.warning("%s gripper: width readings are back", self.name)
        self._warned = stale

    @property
    def position_age_s(self) -> float:
        """How long ago the hand was at the measured width."""
        return time.monotonic() - self._measured[1]

    @staticmethod
    def _clamp_mm(position_mm: float) -> float:
        return float(max(0.0, min(FrankaGripper.GRIPPER_TRUE_MAX_MM, position_mm)))

    @property
    def position(self) -> float | None:
        """Finger opening in mm: the measured width, or the estimate if that was asked for."""
        if self.position_source == "measured":
            return self._clamp_mm(self._measured[0])
        return self._estimated_mm()

    def _estimated_mm(self) -> float:
        """Timed from the last command: blind to where the fingers really are."""
        if self._position_ts is None:
            return self._position_mm
        elapsed = (time.monotonic() - (self._position_ts + self._START_OFFSET_S))
        if elapsed < 0:
            return self._position_mm
        return self._clamp_mm(self._position_mm + (-1 if self._position_mm == self.GRIPPER_TRUE_MAX_MM else 1) * elapsed * self._INTERPOLATE_SPEED)

    def at(self, target_mm: float) -> bool:
        """The motion `target_mm` asks for is over. A close ends wherever an object stops it."""
        tol_mm = 0.1 * self.GRIPPER_TRUE_MAX_MM
        if self.position_source == "estimated":
            return abs(self.position - target_mm) <= tol_mm
        if target_mm > self.GRIPPER_TRUE_MAX_MM / 2:
            return self.position >= self.GRIPPER_TRUE_MAX_MM - tol_mm
        with self._lock:
            return not self._is_open and not self._running

    @property
    def gripper_state(self) -> int | None:
        return None

    def move(self, position_mm: float, speed: float = _MOVE_SPEED_M_S, blocking: bool = False) -> bool:
        if position_mm < self.GRIPPER_TRUE_MAX_MM / 2 and self._is_open and time.time() - self._last_send > self._MIN_COMMAND_INTERVAL_S:
            self._is_open = False
            self.grasp(0.0, speed, self._DEFAULT_FORCE, from_mm=self.GRIPPER_TRUE_MAX_MM)
            self._last_send = time.time()
        elif position_mm > self.GRIPPER_TRUE_MAX_MM / 2 and not self._is_open and time.time() - self._last_send > self._MIN_COMMAND_INTERVAL_S:
            self._is_open = True
            self.open(speed, from_mm=0.0)
            self._last_send = time.time()
        return True

    def home(self) -> bool:
        result = bool(self._rpc_home(self._controller))
        self._position_mm = self.GRIPPER_TRUE_MAX_MM
        self._position_ts = None
        self._last_done = self._rpc_open
        self._is_open = True  # or move() takes the next close for a repeat and drops it
        return result

    def home_async(self) -> threading.Thread:
        thread = threading.Thread(target=self.home, daemon=True)
        thread.start()
        return thread

    def grip(self, force_n: float, speed: float, blocking: bool = True):
        return self.grasp(10.0, speed, force_n)

    def grasp(self, width: float, speed: float, force_n: float, from_mm: float | None = None):
        self._submit(self._rpc_grasp, (self._controller, width, speed, force_n), from_mm)

    def open(self, speed: float, from_mm: float | None = None):
        self._submit(self._rpc_open, (self._controller, speed), from_mm)

    def _submit(self, rpc, args: tuple, from_mm: float | None = None) -> None:
        """Coalesce onto the worker, latest command wins.

        pylibfranka's grasp/move block for the whole motion, so queueing every
        command would replay stale ones seconds late. But DROPPING one desyncs
        `_is_open`, which move() has already committed: the open issued while a
        grasp was still running vanished, `_is_open` said open, and the elif
        never fired again -- the gripper stayed shut until reconnect.

        Coalescing can also leave a grasp queued behind the grasp it repeats (a
        flickering target: close, open, close inside one motion). `_drain` skips
        it: the hand stalls ~5.3 s on a grasp issued while it already holds an
        object, raises "Command failed!", and the open queued behind it waits out
        the stall.
        """
        with self._lock:
            self._pending = (rpc, args, from_mm)
            if self._running:
                return
            self._running = True
        self._executor.submit(self._drain)

    def _drain(self) -> None:
        while True:
            with self._lock:
                job, self._pending = self._pending, None
                if job is None:
                    self._running = False
                    return
            rpc, args, from_mm = job
            if rpc is self._last_done:
                continue
            if from_mm is not None:
                # Stamp when the motion starts, not when it was queued: position
                # is dead-reckoned from here and a queued command can sit behind
                # a blocking grasp for most of a second.
                self._position_mm = from_mm
                self._position_ts = time.monotonic()
            self._last_done = rpc if self._call(rpc, *args) else None

    @staticmethod
    def _call(rpc, *args) -> bool:
        try:
            rpc(*args)
            return True
        except Exception as e:
            # Not fatal; the hand's state is unknown, so the next command is not skipped.
            logger.warning("gripper command failed: %s", e)
            return False

    def ack_fast_stop(self) -> bool:
        return True

    def set_verbose(self, verbose: bool = True) -> bool:
        return True

    def bye(self) -> None:
        pass

    def close(self) -> None:
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
        self._stop.set()
        self._reader.join(1.0)
        self._disconnect()

    def _disconnect(self) -> None:
        for end in (self._controller.stop, self._conn.close):
            try:
                end()
            except Exception:
                pass
