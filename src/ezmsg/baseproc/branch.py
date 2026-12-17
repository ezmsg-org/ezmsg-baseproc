"""Single-input, multi-output stream router with per-branch segment tracking.

A :class:`BranchSwitch` forwards incoming messages to whichever ``OUTPUT_*``
branch is currently selected by :attr:`BranchSwitchSettings.active` and drops
messages for inactive branches so downstream processing stays idle.

Because an inactive branch misses every message while another branch is
running, re-entering it creates a time discontinuity. :class:`BranchSwitch`
tracks a monotonic per-branch ``segment`` counter on ``AxisArray`` messages:

* Switching away from a branch optionally emits an :func:`end_of_stream`
  marker stamped with a fresh segment so stateful downstream units flush
  immediately instead of waiting for the branch to be re-entered.
* Re-entering a previously active branch always advances its ``segment`` so
  stateful downstream units reset cleanly instead of filtering or windowing
  across the gap.
* Upstream ``segment`` changes propagate into the active branch's counter as
  well, and steady-state messages pass through zero-copy without allocating a
  replacement ``AxisArray`` when their segment already matches.
"""

from __future__ import annotations

import typing
from dataclasses import field

import ezmsg.core as ez
from ezmsg.core.unit import UnitMeta
from ezmsg.util.messages.axisarray import AxisArray, replace

from .util.segment import end_of_stream

_OUTPUT_PREFIX = "OUTPUT_"


class BranchSwitchSettings(ez.Settings):
    """Settings for :class:`BaseBranchSwitch` / :class:`BranchSwitch`."""

    active: str | None = None
    """Name of the active branch (case-insensitive match against ``OUTPUT_<NAME>``),
    or ``None`` to drop all messages without forwarding."""

    emit_end_of_stream: bool = True
    """When switching away from an active branch that has received an
    :class:`~ezmsg.util.messages.axisarray.AxisArray`, emit an
    :func:`~ezmsg.baseproc.util.segment.end_of_stream` marker to that branch
    so downstream stateful units flush immediately."""


class BranchSwitchState(ez.State):
    """Per-branch routing and segment-tracking state."""

    current_branch: str | None = None
    out_segment: dict[str, int] = field(default_factory=dict)
    last_in_segment: dict[str, int] = field(default_factory=dict)
    needs_new_segment: set[str] = field(default_factory=set)
    last_msg: dict[str, AxisArray] = field(default_factory=dict)


class _BranchSwitchMeta(UnitMeta):
    """Register every ``OUTPUT_<NAME>`` stream on a branch-switch unit as a publisher."""

    def __init__(
        cls,
        name: str,
        bases: tuple[type, ...],
        fields: dict[str, typing.Any],
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(name, bases, fields, **kwargs)

        branches: dict[str, str] = {}
        streams = getattr(cls, "__streams__", {})
        for attr_name, stream in streams.items():
            if isinstance(stream, ez.OutputStream) and attr_name.startswith(_OUTPUT_PREFIX):
                branch_key = attr_name[len(_OUTPUT_PREFIX) :].lower()
                branches[branch_key] = attr_name
        cls._branch_attr_map: dict[str, str] = branches

        if branches:
            input_stream = streams["INPUT_SIGNAL"]

            async def on_signal(self: BaseBranchSwitch, message: typing.Any) -> typing.AsyncGenerator:
                async for item in self._route_message(message):
                    yield item

            decorated = ez.subscriber(input_stream)(on_signal)
            for attr_name in branches.values():
                decorated = ez.publisher(streams[attr_name])(decorated)

            cls.on_signal = decorated  # type: ignore[attr-defined]
            cls.__tasks__["on_signal"] = decorated


class BaseBranchSwitch(ez.Unit, metaclass=_BranchSwitchMeta):
    """Base class for single-input, multi-output stream switches.

    Subclass and declare one ``OUTPUT_<NAME> = ez.OutputStream(...)`` attribute
    per branch. Branch names are matched case-insensitively against the suffix
    after ``OUTPUT_`` (e.g. ``OUTPUT_TIMESERIES`` → ``active="timeseries"``).

    Example::

        class ViewSwitch(BaseBranchSwitch):
            OUTPUT_TIMESERIES = ez.OutputStream(AxisArray)
            OUTPUT_SPECTRAL = ez.OutputStream(AxisArray)
    """

    SETTINGS = BranchSwitchSettings
    STATE = BranchSwitchState

    INPUT_SIGNAL = ez.InputStream(typing.Any)
    INPUT_SETTINGS = ez.InputStream(BranchSwitchSettings)

    def _resolve_branch(self, name: str | None) -> str | None:
        if name is None:
            return None
        key = str(name).lower()
        if key not in self._branch_attr_map:
            available = ", ".join(sorted(self._branch_attr_map))
            raise ValueError(f"Unknown branch {name!r}; expected one of: {available} (or None)")
        return key

    def _stream_for(self, branch: str) -> ez.OutputStream:
        return getattr(self, self._branch_attr_map[branch])

    @ez.subscriber(INPUT_SETTINGS)
    async def on_settings(self, msg: BranchSwitchSettings) -> None:
        self._resolve_branch(msg.active)
        self.apply_settings(msg)

    async def _route_message(self, message: typing.Any) -> typing.AsyncGenerator:
        target = self._resolve_branch(self.SETTINGS.active)
        prev = self.STATE.current_branch

        if prev != target:
            if prev is not None:
                self.STATE.needs_new_segment.add(prev)
                if self.SETTINGS.emit_end_of_stream and prev in self.STATE.last_msg:
                    last = self.STATE.last_msg.pop(prev)
                    eos_seg = self.STATE.out_segment.get(prev, 0) + 1
                    self.STATE.out_segment[prev] = eos_seg
                    eos = replace(end_of_stream(last), segment=eos_seg)
                    yield self._stream_for(prev), eos
            self.STATE.current_branch = target

        if target is None:
            return

        out_msg = message
        if isinstance(message, AxisArray):
            in_seg = message.segment
            if target not in self.STATE.out_segment:
                # First message ever delivered to this branch: start at input's segment.
                out_seg = in_seg
                self.STATE.out_segment[target] = out_seg
                self.STATE.needs_new_segment.discard(target)
            else:
                prev_in_seg = self.STATE.last_in_segment.get(target)
                reentered = target in self.STATE.needs_new_segment
                if reentered or (prev_in_seg is not None and in_seg != prev_in_seg):
                    out_seg = self.STATE.out_segment[target] + 1
                    self.STATE.out_segment[target] = out_seg
                    self.STATE.needs_new_segment.discard(target)
                else:
                    out_seg = self.STATE.out_segment[target]
            self.STATE.last_in_segment[target] = in_seg
            if out_seg != in_seg:
                out_msg = replace(message, segment=out_seg)
            self.STATE.last_msg[target] = out_msg

        yield self._stream_for(target), out_msg


class BranchSwitch(BaseBranchSwitch):
    """Default two-branch switch exposing ``OUTPUT_A`` and ``OUTPUT_B``."""

    OUTPUT_A = ez.OutputStream(typing.Any)
    OUTPUT_B = ez.OutputStream(typing.Any)
