"""Synchronization between C++ ``std::chrono::steady_clock`` and Python ``time.monotonic()``.

Core native libraries in the ezmsg ecosystem (e.g. ``liblsl`` / ``pylsl``,
``CereLink`` / ``pycbsdk``, ``pyorion``) convert device timestamps onto the host's
C++ ``std::chrono::steady_clock``, whereas ezmsg pipelines operate in Python's
``time.monotonic()``.

Whether those two clocks agree depends on the platform and Python version:

* **Linux** and **Windows (Python >= 3.13)**: ``std::chrono::steady_clock`` and
  ``time.monotonic()`` are backed by the same OS clock (``CLOCK_MONOTONIC`` on
  Linux; ``QueryPerformanceCounter`` on Windows Python 3.13+). Conversion is an
  exact identity with zero overhead and zero drift.
* **macOS**: libc++ ``std::chrono::steady_clock`` uses ``CLOCK_MONOTONIC_RAW``
  (``mach_continuous_time``, which advances during host sleep), while CPython's
  ``time.monotonic()`` uses ``mach_absolute_time`` (which pauses during sleep).
  Both run on the same hardware timebase while awake (zero drift) and only
  diverge by a step jump across host sleep. We calibrate once with a bracketed
  median and check a single cheap sample on every conversion to detect sleep
  immediately with no wake-up race window.
* **Windows (Python < 3.13)**: ``time.monotonic()`` uses ``GetTickCount64()``
  (~15.625 ms coarse tick resolution, capable of slow drift relative to
  ``QueryPerformanceCounter``), while ``std::chrono::steady_clock`` and
  ``time.perf_counter()`` use ``QueryPerformanceCounter``. We align to
  ``GetTickCount64()`` tick transitions to eliminate the 15.625 ms quantization
  bias, harvest passive tick edges during normal calls, fit a bounded linear
  drift model over a sliding window, and detect step jumps.
"""

from __future__ import annotations

import statistics
import sys
import threading
import time
import typing
from collections import deque

if typing.TYPE_CHECKING:
    import numpy.typing as npt

_NS_PER_SECOND = 1_000_000_000

ClockFn = typing.Callable[[], int]
FloatOrArray = typing.TypeVar("FloatOrArray", float, "npt.NDArray")


def default_steady_clock_ns() -> int:
    """Read the host's ``std::chrono::steady_clock`` equivalent in integer nanoseconds."""
    if sys.platform == "darwin":
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    if sys.platform == "win32":
        return time.perf_counter_ns()
    return time.monotonic_ns()


def _bracketed_median_offset_ns(
    steady_clock_ns: ClockFn,
    monotonic_clock_ns: ClockFn = time.monotonic_ns,
    n_samples: int = 21,
    snap_zero_ns: int = 1_000_000,
) -> int:
    """Measure ``steady_clock_ns - monotonic_clock_ns`` via bracketed median.

    Each sample brackets ``steady_clock_ns()`` between two ``monotonic_clock_ns()``
    reads and takes the midpoint, rejecting OS scheduling or GC outliers via the
    median. Offsets smaller than ``snap_zero_ns`` (default 1 ms) snap to ``0``.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    offsets: list[int] = []
    for _ in range(n_samples):
        t1 = monotonic_clock_ns()
        steady = steady_clock_ns()
        t2 = monotonic_clock_ns()
        mono_mid = (t1 + t2) // 2
        offsets.append(steady - mono_mid)
    offset = int(round(statistics.median(offsets)))
    if abs(offset) < snap_zero_ns:
        return 0
    return offset


class _ClockSyncStrategy:
    """Internal strategy interface for ``steady_clock`` <-> ``time.monotonic`` conversion."""

    @property
    def offset_ns(self) -> int:
        raise NotImplementedError

    def steady_to_monotonic_ns(self, steady_ns: int) -> int:
        return steady_ns - self.offset_ns

    def monotonic_to_steady_ns(self, monotonic_ns: int) -> int:
        return monotonic_ns + self.offset_ns

    def steady_to_monotonic(self, steady_s: FloatOrArray) -> FloatOrArray:
        off_s = self.offset_ns / _NS_PER_SECOND
        return steady_s - off_s if off_s else steady_s

    def monotonic_to_steady(self, monotonic_s: FloatOrArray) -> FloatOrArray:
        off_s = self.offset_ns / _NS_PER_SECOND
        return monotonic_s + off_s if off_s else monotonic_s

    def recalibrate(self) -> int:
        return self.offset_ns


class _IdentityClockSync(_ClockSyncStrategy):
    """Zero-overhead identity mapping for Linux and Windows Python >= 3.13."""

    @property
    def offset_ns(self) -> int:
        return 0

    def steady_to_monotonic_ns(self, steady_ns: int) -> int:
        return steady_ns

    def monotonic_to_steady_ns(self, monotonic_ns: int) -> int:
        return monotonic_ns

    def steady_to_monotonic(self, steady_s: FloatOrArray) -> FloatOrArray:
        return steady_s

    def monotonic_to_steady(self, monotonic_s: FloatOrArray) -> FloatOrArray:
        return monotonic_s

    def recalibrate(self) -> int:
        return 0


class _StepCalibratedClockSync(_ClockSyncStrategy):
    """Piecewise-constant offset calibration with immediate sleep-jump detection.

    Designed for macOS (where ``CLOCK_MONOTONIC_RAW`` and ``time.monotonic()``
    share the same hardware tick rate while awake and only step-jump across host
    sleep), and also used when a custom ``steady_clock_ns`` callable is supplied.

    On every offset query, a single cheap ``(steady - monotonic)`` probe is
    compared against the cached offset. If it differs by at least
    ``recal_threshold_ns`` (default 1 ms), a full bracketed median recalibration
    runs immediately — eliminating any post-wake race window with < 1 µs
    per-call overhead and no background thread.
    """

    def __init__(
        self,
        steady_clock_ns: ClockFn,
        monotonic_clock_ns: ClockFn = time.monotonic_ns,
        *,
        recal_threshold_ns: int = 1_000_000,
        n_samples: int = 21,
    ) -> None:
        self._steady_ns = steady_clock_ns
        self._mono_ns = monotonic_clock_ns
        self._recal_threshold_ns = recal_threshold_ns
        self._n_samples = n_samples
        self._lock = threading.Lock()
        self._offset_ns: int = _bracketed_median_offset_ns(
            self._steady_ns,
            self._mono_ns,
            n_samples=self._n_samples,
            snap_zero_ns=self._recal_threshold_ns,
        )

    @property
    def offset_ns(self) -> int:
        # Cheap single-sample probe on every read: catches macOS host sleep on
        # the very first call after wake without any polling interval race.
        t1 = self._mono_ns()
        steady = self._steady_ns()
        t2 = self._mono_ns()
        probe = steady - ((t1 + t2) // 2)
        cached = self._offset_ns
        if abs(probe - cached) >= self._recal_threshold_ns:
            return self.recalibrate()
        return cached

    def recalibrate(self) -> int:
        new_offset = _bracketed_median_offset_ns(
            self._steady_ns,
            self._mono_ns,
            n_samples=self._n_samples,
            snap_zero_ns=self._recal_threshold_ns,
        )
        with self._lock:
            self._offset_ns = new_offset
        return new_offset


class _DriftingCoarseClockSync(_ClockSyncStrategy):
    """Tick-edge-aligned linear drift estimator for Windows Python < 3.13.

    On Windows Python 3.10-3.12, ``time.monotonic()`` uses ``GetTickCount64()``
    (~15.625 ms tick resolution, capable of slow drift relative to
    ``QueryPerformanceCounter``). A naive burst measurement carries up to
    +/- 7.8 ms of quantization bias and drifts over long sessions.

    This strategy:
    1. Aligns calibration samples to ``monotonic_ns`` tick transitions (when the
       staircase value increments), bracketing the transition with ``steady_ns``
       to eliminate the 15.625 ms quantization bias.
    2. Passively harvests tick transitions observed across consecutive calls
       whenever the bracket width is tight (<= ``max_edge_bracket_ns``), costing
       zero spin time during normal streaming.
    3. Actively samples a fresh tick edge if ``active_recal_interval_ns`` has
       elapsed without a recent edge, or immediately resets and recalibrates if
       a step jump (> ``step_threshold_ns``) is detected.
    4. Fits a clamped linear drift model ``offset(s) = off_ref + r * (s - s_ref)``
       over a sliding window of recent tick-edge pairs so conversions remain
       smooth and sub-millisecond accurate over multi-hour sessions.
    """

    def __init__(
        self,
        steady_clock_ns: ClockFn,
        monotonic_clock_ns: ClockFn = time.monotonic_ns,
        *,
        sleep_fn: typing.Callable[[float], None] = time.sleep,
        n_initial_edges: int = 3,
        max_edge_wait_ns: int = 50_000_000,
        max_edge_bracket_ns: int = 2_000_000,
        min_sample_interval_ns: int = 1_000_000_000,
        active_recal_interval_ns: int = 30_000_000_000,
        min_drift_span_ns: int = 5_000_000_000,
        max_drift_rate: float = 5e-4,  # +/- 500 ppm
        step_threshold_ns: int = 50_000_000,  # 50 ms (> 3x GetTickCount64 quantum)
        history_size: int = 32,
    ) -> None:
        self._steady_ns = steady_clock_ns
        self._mono_ns = monotonic_clock_ns
        self._sleep_fn = sleep_fn
        self._n_initial_edges = max(1, n_initial_edges)
        self._max_edge_wait_ns = max_edge_wait_ns
        self._max_edge_bracket_ns = max_edge_bracket_ns
        self._min_sample_interval_ns = min_sample_interval_ns
        self._active_recal_interval_ns = active_recal_interval_ns
        self._min_drift_span_ns = min_drift_span_ns
        self._max_drift_rate = max_drift_rate
        self._step_threshold_ns = step_threshold_ns

        self._lock = threading.Lock()
        self._history: deque[tuple[int, int]] = deque(maxlen=history_size)
        self._s_ref: int = 0
        self._off_ref: float = 0.0
        self._drift_rate: float = 0.0
        self._last_s: int | None = None
        self._last_m: int | None = None
        self._last_cal_s: int = 0

        self.recalibrate()

    def _sample_tick_edge(self) -> tuple[int, int, int]:
        """Spin-yield until ``monotonic_ns`` increments; return ``(s_mid, m_new, bracket_ns)``."""
        m0 = self._mono_ns()
        s_prev = self._steady_ns()
        deadline = s_prev + self._max_edge_wait_ns
        while True:
            m1 = self._mono_ns()
            s_curr = self._steady_ns()
            if m1 != m0:
                return (s_prev + s_curr) // 2, m1, max(0, s_curr - s_prev)
            if s_curr >= deadline:
                return s_curr, m1, self._max_edge_wait_ns
            s_prev = s_curr
            self._sleep_fn(0)

    def _refit_locked(self) -> None:
        """Fit ``offset(s) = off_ref + drift_rate * (s - s_ref)`` from ``self._history``."""
        pts = list(self._history)
        if not pts:
            return
        if len(pts) == 1 or (pts[-1][0] - pts[0][0]) < self._min_drift_span_ns:
            self._s_ref = pts[-1][0]
            self._off_ref = float(statistics.median(off for _, off in pts))
            self._drift_rate = 0.0
            return

        n = len(pts)
        s_mean = sum(s for s, _ in pts) / n
        off_mean = sum(off for _, off in pts) / n
        sxx = sum((s - s_mean) ** 2 for s, _ in pts)
        if sxx <= 0.0:
            self._s_ref = int(round(s_mean))
            self._off_ref = off_mean
            self._drift_rate = 0.0
            return
        sxy = sum((s - s_mean) * (off - off_mean) for s, off in pts)
        slope = sxy / sxx
        slope = max(-self._max_drift_rate, min(self._max_drift_rate, slope))
        self._s_ref = int(round(s_mean))
        self._off_ref = off_mean
        self._drift_rate = slope

    def _predict_offset_ns_locked(self, steady_ns: int) -> float:
        return self._off_ref + self._drift_rate * (steady_ns - self._s_ref)

    def _update_on_call(self) -> tuple[int, float, float]:
        """Observe current clocks, detect steps/edges, and return ``(s_ref, off_ref, drift_rate)``."""
        s_now = self._steady_ns()
        m_now = self._mono_ns()
        need_recal = False
        need_active_edge = False

        with self._lock:
            predicted = self._predict_offset_ns_locked(s_now)
            # Raw (s_now - m_now) sits in [true_offset, true_offset + tick_quantum).
            # Anything outside +/- step_threshold_ns indicates a clock step or sleep.
            if abs((s_now - m_now) - predicted) >= self._step_threshold_ns:
                need_recal = True
            else:
                # Passively harvest a tick edge if monotonic just stepped within a tight bracket.
                if (
                    self._last_m is not None
                    and self._last_s is not None
                    and m_now != self._last_m
                    and 0 <= (s_now - self._last_s) <= self._max_edge_bracket_ns
                    and (s_now - self._last_cal_s) >= self._min_sample_interval_ns
                ):
                    s_mid = (self._last_s + s_now) // 2
                    self._history.append((s_mid, s_mid - m_now))
                    self._last_cal_s = s_mid
                    self._refit_locked()
                elif (s_now - self._last_cal_s) >= self._active_recal_interval_ns:
                    need_active_edge = True

                self._last_s = s_now
                self._last_m = m_now

            state = (self._s_ref, self._off_ref, self._drift_rate)

        if need_recal:
            self.recalibrate()
            with self._lock:
                return self._s_ref, self._off_ref, self._drift_rate

        if need_active_edge:
            s_mid, m_new, bracket = self._sample_tick_edge()
            with self._lock:
                # Re-check in case another thread already updated while we sampled.
                if (s_mid - self._last_cal_s) >= self._min_sample_interval_ns:
                    if bracket <= self._max_edge_bracket_ns or not self._history:
                        self._history.append((s_mid, s_mid - m_new))
                        self._last_cal_s = s_mid
                        self._refit_locked()
                    else:
                        # Preempted during edge wait; retry on next interval.
                        self._last_cal_s = s_mid
                self._last_s = s_mid
                self._last_m = m_new
                return self._s_ref, self._off_ref, self._drift_rate

        return state

    def recalibrate(self) -> int:
        """Reset history and collect fresh tick-edge-aligned calibration samples."""
        edges: list[tuple[int, int]] = []
        good_edges: list[tuple[int, int]] = []
        for _ in range(self._n_initial_edges):
            s_mid, m_new, bracket = self._sample_tick_edge()
            pair = (s_mid, s_mid - m_new)
            edges.append(pair)
            if bracket <= self._max_edge_bracket_ns:
                good_edges.append(pair)

        chosen = good_edges if good_edges else edges
        s_rep = chosen[-1][0]
        off_med = int(round(statistics.median(off for _, off in chosen)))

        with self._lock:
            self._history.clear()
            self._history.append((s_rep, off_med))
            self._s_ref = s_rep
            self._off_ref = float(off_med)
            self._drift_rate = 0.0
            self._last_cal_s = s_rep
            self._last_s = s_rep
            self._last_m = s_rep - off_med
            return off_med

    @property
    def offset_ns(self) -> int:
        s_ref, off_ref, drift_rate = self._update_on_call()
        s_now = self._steady_ns()
        return int(round(off_ref + drift_rate * (s_now - s_ref)))

    def steady_to_monotonic_ns(self, steady_ns: int) -> int:
        s_ref, off_ref, drift_rate = self._update_on_call()
        off = int(round(off_ref + drift_rate * (steady_ns - s_ref)))
        return steady_ns - off

    def monotonic_to_steady_ns(self, monotonic_ns: int) -> int:
        s_ref, off_ref, drift_rate = self._update_on_call()
        if drift_rate == 0.0:
            return monotonic_ns + int(round(off_ref))
        # Invert m = s - (off_ref + r * (s - s_ref)) = (1 - r) * s - off_ref + r * s_ref
        return int(round((monotonic_ns + off_ref - drift_rate * s_ref) / (1.0 - drift_rate)))

    def steady_to_monotonic(self, steady_s: FloatOrArray) -> FloatOrArray:
        s_ref, off_ref, drift_rate = self._update_on_call()
        s_ref_s = s_ref / _NS_PER_SECOND
        off_ref_s = off_ref / _NS_PER_SECOND
        if drift_rate == 0.0:
            return steady_s - off_ref_s
        return steady_s - (off_ref_s + drift_rate * (steady_s - s_ref_s))

    def monotonic_to_steady(self, monotonic_s: FloatOrArray) -> FloatOrArray:
        s_ref, off_ref, drift_rate = self._update_on_call()
        s_ref_s = s_ref / _NS_PER_SECOND
        off_ref_s = off_ref / _NS_PER_SECOND
        if drift_rate == 0.0:
            return monotonic_s + off_ref_s
        return (monotonic_s + off_ref_s - drift_rate * s_ref_s) / (1.0 - drift_rate)


def _windows_monotonic_uses_qpc(platform: str, version_info: tuple[int, ...]) -> bool:
    """Whether Windows ``time.monotonic()`` is backed by ``QueryPerformanceCounter``.

    CPython switched Windows ``time.monotonic()`` from ``GetTickCount64()`` to
    ``QueryPerformanceCounter()`` in Python 3.13 (gh-88494). When running on
    Windows itself we inspect ``time.get_clock_info("monotonic").implementation``
    directly; for synthetic platform/version arguments in tests we fall back to
    the Python 3.13 version boundary.
    """
    if platform == sys.platform and version_info == sys.version_info:
        return "QueryPerformanceCounter" in time.get_clock_info("monotonic").implementation
    return version_info >= (3, 13)


def _select_strategy(
    steady_clock_ns: ClockFn | None = None,
    monotonic_clock_ns: ClockFn = time.monotonic_ns,
    *,
    platform: str = sys.platform,
    version_info: tuple[int, ...] = sys.version_info,
    recal_threshold_ns: int = 1_000_000,
    n_samples: int = 21,
) -> _ClockSyncStrategy:
    """Choose the platform-appropriate clock synchronization strategy."""
    if platform == "win32" and not _windows_monotonic_uses_qpc(platform, version_info):
        clock_fn = steady_clock_ns if steady_clock_ns is not None else time.perf_counter_ns
        return _DriftingCoarseClockSync(clock_fn, monotonic_clock_ns)

    if steady_clock_ns is None:
        if platform.startswith("linux") or (
            platform == "win32" and _windows_monotonic_uses_qpc(platform, version_info)
        ):
            return _IdentityClockSync()
        if platform == "darwin":
            return _StepCalibratedClockSync(
                lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW),
                monotonic_clock_ns,
                recal_threshold_ns=recal_threshold_ns,
                n_samples=n_samples,
            )
        # Other POSIX platforms: prefer CLOCK_MONOTONIC_RAW if available, else identity.
        if hasattr(time, "CLOCK_MONOTONIC_RAW"):
            return _StepCalibratedClockSync(
                lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW),
                monotonic_clock_ns,
                recal_threshold_ns=recal_threshold_ns,
                n_samples=n_samples,
            )
        return _IdentityClockSync()

    # Explicit custom steady_clock_ns provided on Linux / macOS / Windows Py >= 3.13.
    return _StepCalibratedClockSync(
        steady_clock_ns,
        monotonic_clock_ns,
        recal_threshold_ns=recal_threshold_ns,
        n_samples=n_samples,
    )


class SteadyClockSync:
    """Convert timestamps between C++ ``std::chrono::steady_clock`` and Python ``time.monotonic()``.

    Automatically selects the minimal platform-appropriate synchronization strategy:

    * **Linux** and **Windows (Python >= 3.13)**: zero-overhead identity.
    * **macOS**: bracketed median offset with per-call sleep-jump detection.
    * **Windows (Python < 3.13)**: tick-edge-aligned linear drift tracking.

    Offset convention::

        offset_ns = steady_clock_ns - monotonic_ns
        monotonic_ns = steady_clock_ns - offset_ns
        steady_clock_ns = monotonic_ns + offset_ns

    Args:
        steady_clock_ns: Optional callable returning the external steady clock in
            integer nanoseconds. When ``None`` (default), uses the platform's
            native ``std::chrono::steady_clock`` equivalent.
        recal_threshold_ns: Drift/jump threshold in nanoseconds (default 1 ms)
            used by the step-calibrated strategy.
        n_samples: Number of bracketed samples for median calibration (default 21).
    """

    def __init__(
        self,
        steady_clock_ns: ClockFn | None = None,
        *,
        recal_threshold_ns: int = 1_000_000,
        n_samples: int = 21,
    ) -> None:
        self._strategy: _ClockSyncStrategy = _select_strategy(
            steady_clock_ns=steady_clock_ns,
            recal_threshold_ns=recal_threshold_ns,
            n_samples=n_samples,
        )

    @property
    def offset_ns(self) -> int:
        """Current ``steady_clock_ns - monotonic_ns`` in integer nanoseconds."""
        return self._strategy.offset_ns

    @property
    def offset(self) -> float:
        """Current ``steady_clock - time.monotonic()`` in seconds."""
        return self._strategy.offset_ns / _NS_PER_SECOND

    def recalibrate(self) -> int:
        """Force immediate recalibration and return the updated ``offset_ns``."""
        return self._strategy.recalibrate()

    def steady_to_monotonic_ns(self, steady_ns: int) -> int:
        """Convert a ``steady_clock`` timestamp (ns) to ``time.monotonic_ns()``."""
        return self._strategy.steady_to_monotonic_ns(steady_ns)

    def monotonic_to_steady_ns(self, monotonic_ns: int) -> int:
        """Convert a ``time.monotonic_ns()`` timestamp to ``steady_clock`` (ns)."""
        return self._strategy.monotonic_to_steady_ns(monotonic_ns)

    @typing.overload
    def steady_to_monotonic(self, steady_s: float) -> float: ...

    @typing.overload
    def steady_to_monotonic(self, steady_s: npt.NDArray) -> npt.NDArray: ...

    def steady_to_monotonic(self, steady_s):
        """Convert ``steady_clock`` seconds (scalar or array) to ``time.monotonic()`` seconds."""
        return self._strategy.steady_to_monotonic(steady_s)

    @typing.overload
    def monotonic_to_steady(self, monotonic_s: float) -> float: ...

    @typing.overload
    def monotonic_to_steady(self, monotonic_s: npt.NDArray) -> npt.NDArray: ...

    def monotonic_to_steady(self, monotonic_s):
        """Convert ``time.monotonic()`` seconds (scalar or array) to ``steady_clock`` seconds."""
        return self._strategy.monotonic_to_steady(monotonic_s)


_default_sync_lock = threading.Lock()
_default_sync: SteadyClockSync | None = None


def get_steady_clock_sync() -> SteadyClockSync:
    """Return the process-wide default :class:`SteadyClockSync` instance."""
    global _default_sync
    if _default_sync is None:
        with _default_sync_lock:
            if _default_sync is None:
                _default_sync = SteadyClockSync()
    return _default_sync


def steady_to_monotonic_ns(steady_ns: int) -> int:
    """Convert a host ``std::chrono::steady_clock`` timestamp (ns) to ``time.monotonic_ns()``."""
    return get_steady_clock_sync().steady_to_monotonic_ns(steady_ns)


def monotonic_to_steady_ns(monotonic_ns: int) -> int:
    """Convert a ``time.monotonic_ns()`` timestamp to host ``std::chrono::steady_clock`` (ns)."""
    return get_steady_clock_sync().monotonic_to_steady_ns(monotonic_ns)


@typing.overload
def steady_to_monotonic(steady_s: float) -> float: ...


@typing.overload
def steady_to_monotonic(steady_s: npt.NDArray) -> npt.NDArray: ...


def steady_to_monotonic(steady_s):
    """Convert host ``std::chrono::steady_clock`` seconds (scalar or array) to ``time.monotonic()``."""
    return get_steady_clock_sync().steady_to_monotonic(steady_s)


@typing.overload
def monotonic_to_steady(monotonic_s: float) -> float: ...


@typing.overload
def monotonic_to_steady(monotonic_s: npt.NDArray) -> npt.NDArray: ...


def monotonic_to_steady(monotonic_s):
    """Convert ``time.monotonic()`` seconds (scalar or array) to host ``std::chrono::steady_clock``."""
    return get_steady_clock_sync().monotonic_to_steady(monotonic_s)
