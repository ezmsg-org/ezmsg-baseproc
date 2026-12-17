"""Tests for BaseBranchSwitch / BranchSwitch routing and per-branch segment tracking."""

from __future__ import annotations

import asyncio
import dataclasses

import ezmsg.core as ez
import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray

from ezmsg.baseproc import (
    BaseBranchSwitch,
    BaseStatefulTransformer,
    BaseTransformerUnit,
    BranchSwitch,
    BranchSwitchSettings,
)

FS = 100.0


def _chunk(i: int, *, segment: int = 0, n_samples: int = 10, n_ch: int = 2) -> AxisArray:
    return AxisArray(
        np.full((n_samples, n_ch), float(i), dtype=np.float32),
        dims=["time", "ch"],
        axes={"time": AxisArray.TimeAxis(fs=FS, offset=i * n_samples / FS)},
        stream_dim="time",
        segment=segment,
    )


class _ViewSwitch(BaseBranchSwitch):
    OUTPUT_TIMESERIES = ez.OutputStream(AxisArray)
    OUTPUT_SPECTRAL = ez.OutputStream(AxisArray)


class _DummySettings(ez.Settings):
    pass


@dataclasses.dataclass
class _ResetCounterState:
    resets: int = 0
    segment_resets: int = 0
    flushes: int = 0
    seen_segments: list[int] = dataclasses.field(default_factory=list)


class _ResetCounter(BaseStatefulTransformer[_DummySettings, AxisArray, AxisArray, _ResetCounterState]):
    def _reset_state(self, message: AxisArray) -> None:
        self._state.resets += 1

    def _reset_segment(self, message: AxisArray) -> None:
        self._state.segment_resets += 1

    def _process(self, message: AxisArray) -> AxisArray:
        if message.data.shape[0] > 0:
            self._state.seen_segments.append(message.segment)
        return message

    def flush(self, message=None):
        self._state.flushes += 1
        return None


class _ResetCounterUnit(BaseTransformerUnit[_DummySettings, AxisArray, AxisArray, _ResetCounter]):
    SETTINGS = _DummySettings


class _Collector(ez.Unit):
    INPUT = ez.InputStream(AxisArray)

    def __init__(self, sink: list[AxisArray]) -> None:
        super().__init__()
        self._sink = sink

    @ez.subscriber(INPUT)
    async def on_msg(self, msg: AxisArray) -> None:
        self._sink.append(msg)


async def _drive_unit(unit: BaseBranchSwitch, steps: list[tuple[str, object]]) -> dict[str, list[AxisArray]]:
    """Drive a BranchSwitch directly through on_settings / _route_message without a full graph."""
    unit._instantiate_state()
    received: dict[str, list[AxisArray]] = {name: [] for name in unit._branch_attr_map}
    stream_to_name = {getattr(unit, attr): name for name, attr in unit._branch_attr_map.items()}
    for kind, payload in steps:
        if kind == "settings":
            await unit.on_settings(payload)  # type: ignore[arg-type]
        elif kind == "signal":
            async for stream, out_msg in unit._route_message(payload):
                received[stream_to_name[stream]].append(out_msg)
    return received


@pytest.mark.asyncio
async def test_branch_switch_routes_and_bumps_segment_with_eos() -> None:
    unit = BranchSwitch(BranchSwitchSettings(active="A", emit_end_of_stream=True))
    received = await _drive_unit(
        unit,
        [
            ("signal", _chunk(0, segment=0)),
            ("signal", _chunk(1, segment=0)),
            ("settings", BranchSwitchSettings(active="B", emit_end_of_stream=True)),
            ("signal", _chunk(2, segment=0)),
            ("signal", _chunk(3, segment=0)),
            ("settings", BranchSwitchSettings(active="A", emit_end_of_stream=True)),
            ("signal", _chunk(4, segment=0)),
            ("signal", _chunk(5, segment=0)),
        ],
    )

    # Branch A: chunk 0 (seg 0), chunk 1 (seg 0), EOS (seg 1, len 0), chunk 4 (seg 2), chunk 5 (seg 2)
    a_msgs = received["a"]
    assert [m.data.shape[0] for m in a_msgs] == [10, 10, 0, 10, 10]
    assert [m.segment for m in a_msgs] == [0, 0, 1, 2, 2]
    assert a_msgs[0].data[0, 0] == 0.0
    assert a_msgs[3].data[0, 0] == 4.0

    # Branch B: chunk 2 (seg 0), chunk 3 (seg 0), EOS (seg 1, len 0)
    b_msgs = received["b"]
    assert [m.data.shape[0] for m in b_msgs] == [10, 10, 0]
    assert [m.segment for m in b_msgs] == [0, 0, 1]


@pytest.mark.asyncio
async def test_branch_switch_without_eos_still_bumps_segment_on_reentry() -> None:
    unit = BranchSwitch(BranchSwitchSettings(active="a", emit_end_of_stream=False))
    received = await _drive_unit(
        unit,
        [
            ("signal", _chunk(0, segment=0)),
            ("settings", BranchSwitchSettings(active="b", emit_end_of_stream=False)),
            ("signal", _chunk(1, segment=0)),
            ("settings", BranchSwitchSettings(active="a", emit_end_of_stream=False)),
            ("signal", _chunk(2, segment=0)),
        ],
    )

    assert [m.segment for m in received["a"]] == [0, 1]
    assert [m.data.shape[0] for m in received["a"]] == [10, 10]
    assert [m.segment for m in received["b"]] == [0]


@pytest.mark.asyncio
async def test_branch_switch_none_gates_all_outputs() -> None:
    unit = BranchSwitch(BranchSwitchSettings(active=None))
    received = await _drive_unit(
        unit,
        [
            ("signal", _chunk(0)),
            ("settings", BranchSwitchSettings(active="A")),
            ("signal", _chunk(1)),
            ("settings", BranchSwitchSettings(active=None)),
            ("signal", _chunk(2)),
            ("settings", BranchSwitchSettings(active="A")),
            ("signal", _chunk(3)),
        ],
    )
    assert [m.data.shape[0] for m in received["a"]] == [10, 0, 10]
    assert [m.segment for m in received["a"]] == [0, 1, 2]
    assert received["b"] == []


@pytest.mark.asyncio
async def test_branch_switch_propagates_upstream_segment_change() -> None:
    unit = BranchSwitch(BranchSwitchSettings(active="A", emit_end_of_stream=False))
    received = await _drive_unit(
        unit,
        [
            ("signal", _chunk(0, segment=0)),
            ("signal", _chunk(1, segment=1)),
            ("settings", BranchSwitchSettings(active="B", emit_end_of_stream=False)),
            ("signal", _chunk(2, segment=1)),
            ("settings", BranchSwitchSettings(active="A", emit_end_of_stream=False)),
            # Even though upstream segment stayed at 1, re-entry bumps A's segment to 2.
            ("signal", _chunk(3, segment=1)),
        ],
    )
    assert [m.segment for m in received["a"]] == [0, 1, 2]
    assert [m.segment for m in received["b"]] == [1]


@pytest.mark.asyncio
async def test_branch_switch_unknown_branch_raises() -> None:
    unit = _ViewSwitch(BranchSwitchSettings(active="timeseries"))
    unit._instantiate_state()
    with pytest.raises(ValueError, match="Unknown branch"):
        await unit.on_settings(BranchSwitchSettings(active="nonexistent"))


def test_custom_subclass_in_ezmsg_graph_resets_stateful_downstream() -> None:
    """End-to-end ezmsg.run test: switching branches flushes & resets stateful downstream units."""
    ts_sink: list[AxisArray] = []
    sp_sink: list[AxisArray] = []
    ts_unit = _ResetCounterUnit(_DummySettings())
    sp_unit = _ResetCounterUnit(_DummySettings())

    class _Driver(ez.Unit):
        OUTPUT_SIGNAL = ez.OutputStream(AxisArray)
        OUTPUT_SETTINGS = ez.OutputStream(BranchSwitchSettings)

        @ez.publisher(OUTPUT_SIGNAL)
        @ez.publisher(OUTPUT_SETTINGS)
        async def run(self):
            yield self.OUTPUT_SIGNAL, _chunk(0)
            yield self.OUTPUT_SIGNAL, _chunk(1)
            await asyncio.sleep(0.05)
            yield self.OUTPUT_SETTINGS, BranchSwitchSettings(active="spectral")
            await asyncio.sleep(0.05)
            yield self.OUTPUT_SIGNAL, _chunk(2)
            yield self.OUTPUT_SIGNAL, _chunk(3)
            await asyncio.sleep(0.05)
            yield self.OUTPUT_SETTINGS, BranchSwitchSettings(active="timeseries")
            await asyncio.sleep(0.05)
            yield self.OUTPUT_SIGNAL, _chunk(4)
            await asyncio.sleep(0.05)
            raise ez.NormalTermination

    switch = _ViewSwitch(BranchSwitchSettings(active="timeseries"))
    driver = _Driver()
    ts_collector = _Collector(ts_sink)
    sp_collector = _Collector(sp_sink)

    ez.run(
        components={
            "DRIVER": driver,
            "SWITCH": switch,
            "TS_PROC": ts_unit,
            "SP_PROC": sp_unit,
            "TS_SINK": ts_collector,
            "SP_SINK": sp_collector,
        },
        connections=(
            (driver.OUTPUT_SIGNAL, switch.INPUT_SIGNAL),
            (driver.OUTPUT_SETTINGS, switch.INPUT_SETTINGS),
            (switch.OUTPUT_TIMESERIES, ts_unit.INPUT_SIGNAL),
            (switch.OUTPUT_SPECTRAL, sp_unit.INPUT_SIGNAL),
            (ts_unit.OUTPUT_SIGNAL, ts_collector.INPUT),
            (sp_unit.OUTPUT_SIGNAL, sp_collector.INPUT),
        ),
    )

    ts_non_empty = [m for m in ts_sink if m.data.shape[0] > 0]
    sp_non_empty = [m for m in sp_sink if m.data.shape[0] > 0]
    assert [int(m.data[0, 0]) for m in ts_non_empty] == [0, 1, 4]
    assert [int(m.data[0, 0]) for m in sp_non_empty] == [2, 3]
    # Segment on TS_PROC bumped across the spectral detour (0 -> 2, with EOS at 1)
    assert ts_non_empty[0].segment == ts_non_empty[1].segment
    assert ts_non_empty[2].segment > ts_non_empty[1].segment
    assert ts_unit.processor.state.segment_resets >= 2  # EOS + re-entry
    assert ts_unit.processor.state.flushes >= 2
