"""Unit tests for ezmsg.baseproc.util.clocksync."""

from __future__ import annotations

import time

import numpy as np
import pytest

from ezmsg.baseproc import (
    SteadyClockSync,
    default_steady_clock_ns,
    get_steady_clock_sync,
    monotonic_to_steady,
    monotonic_to_steady_ns,
    steady_to_monotonic,
    steady_to_monotonic_ns,
)
from ezmsg.baseproc.util.clocksync import (
    _DriftingCoarseClockSync,
    _IdentityClockSync,
    _select_strategy,
    _StepCalibratedClockSync,
)

# ---------------------------------------------------------------------------
# Strategy selection
# ---------------------------------------------------------------------------


def test_strategy_selection_linux():
    strat = _select_strategy(platform="linux", version_info=(3, 10, 0))
    assert isinstance(strat, _IdentityClockSync)


def test_strategy_selection_windows_py313_plus():
    strat = _select_strategy(platform="win32", version_info=(3, 13, 0))
    assert isinstance(strat, _IdentityClockSync)

    strat_314 = _select_strategy(platform="win32", version_info=(3, 14, 0))
    assert isinstance(strat_314, _IdentityClockSync)


def test_strategy_selection_macos():
    # Use synthetic clocks so the test runs identically on any CI OS.
    t = 1_000_000_000
    strat = _select_strategy(
        steady_clock_ns=lambda: t + 5_000_000_000,
        monotonic_clock_ns=lambda: t,
        platform="darwin",
        version_info=(3, 12, 0),
    )
    assert isinstance(strat, _StepCalibratedClockSync)


@pytest.mark.parametrize("version_info", [(3, 10, 15), (3, 11, 9), (3, 12, 10)])
def test_strategy_selection_windows_pre313(version_info: tuple[int, ...]):
    now = [100_000_000_000]
    quantum = 15_625_000

    def steady():
        now[0] += 100_000
        return now[0]

    def mono():
        return (now[0] // quantum) * quantum

    strat = _select_strategy(
        steady_clock_ns=steady,
        monotonic_clock_ns=mono,
        platform="win32",
        version_info=version_info,
    )
    assert isinstance(strat, _DriftingCoarseClockSync)


# ---------------------------------------------------------------------------
# _IdentityClockSync (Linux / Windows Py >= 3.12)
# ---------------------------------------------------------------------------


def test_identity_strategy():
    strat = _IdentityClockSync()
    assert strat.offset_ns == 0
    assert strat.recalibrate() == 0
    assert strat.steady_to_monotonic_ns(123456789) == 123456789
    assert strat.monotonic_to_steady_ns(123456789) == 123456789
    assert strat.steady_to_monotonic(42.5) == 42.5
    assert strat.monotonic_to_steady(42.5) == 42.5

    arr = np.array([1.0, 2.0, 3.0])
    assert strat.steady_to_monotonic(arr) is arr
    assert strat.monotonic_to_steady(arr) is arr


# ---------------------------------------------------------------------------
# _StepCalibratedClockSync (macOS)
# ---------------------------------------------------------------------------


def test_step_calibrated_snap_to_zero():
    # Offset < 1 ms should snap cleanly to 0.
    strat = _StepCalibratedClockSync(
        steady_clock_ns=lambda: 10_000_000_000 + 250_000,
        monotonic_clock_ns=lambda: 10_000_000_000,
        recal_threshold_ns=1_000_000,
    )
    assert strat.offset_ns == 0


def test_step_calibrated_rejects_outliers():
    # Inject two huge GC-like spikes into a 21-sample burst; median must ignore them.
    calls = [0]
    true_offset = 42_000_000_000  # 42 s

    def steady():
        calls[0] += 1
        if calls[0] in (3, 15):
            return 100_000_000_000 + true_offset + 500_000_000  # +500 ms spike
        return 100_000_000_000 + true_offset

    strat = _StepCalibratedClockSync(
        steady_clock_ns=steady,
        monotonic_clock_ns=lambda: 100_000_000_000,
        n_samples=21,
    )
    assert strat.offset_ns == true_offset


def test_step_calibrated_immediate_sleep_jump_detection():
    mono_t = [500_000_000_000]
    sleep_offset = [10_000_000_000]  # 10 s accumulated sleep

    def mono():
        return mono_t[0]

    def steady():
        return mono_t[0] + sleep_offset[0]

    strat = _StepCalibratedClockSync(steady, mono, recal_threshold_ns=1_000_000)
    assert strat.offset_ns == 10_000_000_000
    assert strat.steady_to_monotonic_ns(mono_t[0] + 10_000_000_000) == mono_t[0]

    # Simulate host sleeping for 60 seconds: steady_clock jumps, monotonic pauses.
    sleep_offset[0] += 60_000_000_000

    # The VERY FIRST conversion after wake must detect the jump immediately.
    converted = strat.steady_to_monotonic_ns(mono_t[0] + 70_000_000_000)
    assert converted == mono_t[0]
    assert strat.offset_ns == 70_000_000_000

    # Array round-trip in seconds.
    ts_steady = np.array([570.0, 570.5, 571.0])
    ts_mono = strat.steady_to_monotonic(ts_steady)
    np.testing.assert_allclose(ts_mono, np.array([500.0, 500.5, 501.0]), atol=1e-9)
    np.testing.assert_allclose(strat.monotonic_to_steady(ts_mono), ts_steady, atol=1e-9)


# ---------------------------------------------------------------------------
# _DriftingCoarseClockSync (Windows Py < 3.12)
# ---------------------------------------------------------------------------


class _FakeCoarseClockPair:
    """Simulates QPC (steady) + GetTickCount64 (15.625 ms staircase with optional drift & steps)."""

    QUANTUM_NS = 15_625_000

    def __init__(
        self,
        initial_steady_ns: int = 100_000_000_000,
        initial_offset_ns: int = 5_000_000_000,
        drift_rate: float = 0.0,
        step_per_yield_ns: int = 200_000,
    ) -> None:
        self.s0 = initial_steady_ns
        self.steady_t = initial_steady_ns
        self.offset0 = initial_offset_ns
        self.drift_rate = drift_rate
        self.extra_step_ns = 0
        self.step_per_yield_ns = step_per_yield_ns

    def true_offset_ns(self, s: int | None = None) -> float:
        s_val = self.steady_t if s is None else s
        return self.offset0 + self.extra_step_ns + self.drift_rate * (s_val - self.s0)

    def steady_ns(self) -> int:
        return self.steady_t

    def mono_ns(self) -> int:
        continuous_mono = self.steady_t - self.true_offset_ns()
        return int(continuous_mono // self.QUANTUM_NS) * self.QUANTUM_NS

    def sleep(self, _dur: float) -> None:
        self.steady_t += self.step_per_yield_ns

    def advance(self, delta_ns: int) -> None:
        self.steady_t += delta_ns


@pytest.mark.parametrize("phase_frac", [0.0, 0.25, 0.5, 0.75, 0.95])
def test_drifting_coarse_eliminates_quantization_bias(phase_frac: float):
    # Starting at any phase inside the 15.625 ms tick, tick-edge alignment
    # must recover the true offset to well under 1 ms (vs +/- 7.8 ms naive).
    phase_ns = int(phase_frac * _FakeCoarseClockPair.QUANTUM_NS)
    clocks = _FakeCoarseClockPair(
        initial_steady_ns=200_000_000_000 + phase_ns,
        initial_offset_ns=7_123_456_789,
    )
    strat = _DriftingCoarseClockSync(
        clocks.steady_ns,
        clocks.mono_ns,
        sleep_fn=clocks.sleep,
    )
    error_ns = abs(strat.offset_ns - clocks.true_offset_ns())
    assert error_ns < 500_000  # < 0.5 ms


def test_drifting_coarse_tracks_drift_over_time():
    # +100 ppm drift (0.1 ms/s => 6 ms over 60 seconds).
    clocks = _FakeCoarseClockPair(
        initial_steady_ns=100_000_000_000,
        initial_offset_ns=3_000_000_000,
        drift_rate=100e-6,
    )
    strat = _DriftingCoarseClockSync(
        clocks.steady_ns,
        clocks.mono_ns,
        sleep_fn=clocks.sleep,
        active_recal_interval_ns=10_000_000_000,
        min_drift_span_ns=5_000_000_000,
    )

    # Advance 60 seconds in 10-second jumps, triggering active edge updates.
    for _ in range(6):
        clocks.advance(10_000_000_000)
        _ = strat.offset_ns

    # Verify the fitted drift rate is close to +100 ppm and offset error < 0.5 ms.
    assert abs(strat._drift_rate - 100e-6) < 20e-6
    error_ns = abs(strat.offset_ns - clocks.true_offset_ns())
    assert error_ns < 500_000

    # Verify steady <-> monotonic round-trip with non-zero drift.
    s_test = clocks.steady_ns()
    m_test = strat.steady_to_monotonic_ns(s_test)
    assert abs(strat.monotonic_to_steady_ns(m_test) - s_test) <= 1

    ts_s = np.array([s_test / 1e9, (s_test + 1_000_000_000) / 1e9])
    ts_m = strat.steady_to_monotonic(ts_s)
    np.testing.assert_allclose(strat.monotonic_to_steady(ts_m), ts_s, atol=1e-9)


def test_drifting_coarse_passive_edge_harvesting():
    clocks = _FakeCoarseClockPair(
        initial_steady_ns=100_000_000_000,
        initial_offset_ns=2_000_000_000,
        drift_rate=80e-6,
    )
    strat = _DriftingCoarseClockSync(
        clocks.steady_ns,
        clocks.mono_ns,
        sleep_fn=clocks.sleep,
        min_sample_interval_ns=1_000_000_000,
        active_recal_interval_ns=1_000_000_000_000,  # disable active recal
    )
    initial_history_len = len(strat._history)

    # Simulate periodic streaming calls every 1 ms across 10 seconds:
    # passive harvesting should capture tick edges with zero active spin.
    for _ in range(10_000):
        clocks.advance(1_000_000)
        _ = strat.steady_to_monotonic_ns(clocks.steady_ns())

    assert len(strat._history) > initial_history_len + 5
    assert abs(strat.offset_ns - clocks.true_offset_ns()) < 500_000


def test_drifting_coarse_detects_step_jump():
    clocks = _FakeCoarseClockPair(
        initial_steady_ns=100_000_000_000,
        initial_offset_ns=2_000_000_000,
    )
    strat = _DriftingCoarseClockSync(
        clocks.steady_ns,
        clocks.mono_ns,
        sleep_fn=clocks.sleep,
    )
    assert abs(strat.offset_ns - 2_000_000_000) < 500_000

    # Simulate a +5 second step jump (e.g. suspend/resume).
    clocks.extra_step_ns += 5_000_000_000
    assert abs(strat.offset_ns - 7_000_000_000) < 500_000


# ---------------------------------------------------------------------------
# Live host smoke tests
# ---------------------------------------------------------------------------


def test_live_host_steady_clock_sync():
    sync = SteadyClockSync()
    s_ns = default_steady_clock_ns()
    m_ns = time.monotonic_ns()
    converted_ns = sync.steady_to_monotonic_ns(s_ns)
    assert abs(converted_ns - m_ns) < 20_000_000  # generous 20 ms for coarse Win <3.12

    # Round-trip scalar & array
    assert sync.monotonic_to_steady_ns(converted_ns) == pytest.approx(s_ns, abs=2)
    s_s = s_ns / 1e9
    assert sync.monotonic_to_steady(sync.steady_to_monotonic(s_s)) == pytest.approx(s_s, abs=1e-6)
    arr = np.array([s_s, s_s + 0.1])
    np.testing.assert_allclose(sync.monotonic_to_steady(sync.steady_to_monotonic(arr)), arr, atol=1e-6)


def test_singleton_and_module_helpers():
    s1 = get_steady_clock_sync()
    s2 = get_steady_clock_sync()
    assert s1 is s2

    s_ns = default_steady_clock_ns()
    assert monotonic_to_steady_ns(steady_to_monotonic_ns(s_ns)) == pytest.approx(s_ns, abs=2)
    s_s = s_ns / 1e9
    assert monotonic_to_steady(steady_to_monotonic(s_s)) == pytest.approx(s_s, abs=1e-6)
