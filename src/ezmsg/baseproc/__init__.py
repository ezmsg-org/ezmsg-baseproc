"""
ezmsg-baseproc: Base processor classes for ezmsg.

This package provides the foundational processor architecture for building
signal processing pipelines in ezmsg.
"""

from .__version__ import __version__ as __version__
from .branch import (
    BaseBranchSwitch,
    BranchSwitch,
    BranchSwitchSettings,
    BranchSwitchState,
)

# Clock and Counter
from .clock import (
    Clock,
    ClockProducer,
    ClockSettings,
    ClockState,
)

# Clock-driven producers
from .clockdriven import (
    BaseClockDrivenProducer,
    ClockDrivenSettings,
    ClockDrivenSettingsType,
    ClockDrivenState,
)

# Composite processor classes
from .composite import (
    CompositeProcessor,
    CompositeProducer,
    CompositeStateful,
    _get_processor_message_type,
)
from .counter import (
    Counter,
    CounterSettings,
    CounterTransformer,
    CounterTransformerState,
)

# Base processor classes (non-stateful)
from .processor import (
    BaseConsumer,
    BaseProcessor,
    BaseProducer,
    BaseTransformer,
    _get_base_processor_message_in_type,
    _get_base_processor_message_out_type,
    _get_base_processor_settings_type,
)

# Protocols and type variables
from .protocols import (
    AdaptiveTransformer,
    Consumer,
    MessageInType,
    MessageOutType,
    Processor,
    Producer,
    SettingsType,
    StatefulConsumer,
    StatefulProcessor,
    StatefulProducer,
    StatefulTransformer,
    StateType,
    Transformer,
    processor_state,
)

# Stateful processor classes
from .stateful import (
    BaseAdaptiveTransformer,
    BaseAsyncTransformer,
    BaseStatefulConsumer,
    BaseStatefulProcessor,
    BaseStatefulProducer,
    BaseStatefulTransformer,
    Stateful,
    _get_base_processor_state_type,
)

# Unit classes for ezmsg integration
from .units import (
    AdaptiveTransformerType,
    BaseAdaptiveTransformerUnit,
    BaseClockDrivenUnit,
    BaseConsumerUnit,
    BaseProcessorUnit,
    BaseProducerUnit,
    BaseTransformerUnit,
    ClockDrivenProducerType,
    ConsumerType,
    GenAxisArray,
    ProducerType,
    TransformerType,
    get_base_adaptive_transformer_type,
    get_base_clockdriven_producer_type,
    get_base_consumer_type,
    get_base_producer_type,
    get_base_transformer_type,
)
from .util.asio import CoroutineExecutionError, SyncToAsyncGeneratorWrapper, run_coroutine_sync
from .util.clocksync import (
    SteadyClockSync,
    default_steady_clock_ns,
    get_steady_clock_sync,
    monotonic_to_steady,
    monotonic_to_steady_ns,
    steady_to_monotonic,
    steady_to_monotonic_ns,
)
from .util.deprecation import (
    DEFAULT_REMOVAL,
    suppress_axis_deprecation,
    warn_axis_deprecated,
)

# Utility classes and functions
from .util.message import SampleMessage, SampleTriggerMessage, is_sample_message
from .util.pipeline_settings import (
    INIT_FINAL_COMPONENT_ADDRESS,
    PipelineSettingsEvent,
    PipelineSettingsEventType,
    PipelineSettingsProducer,
    PipelineSettingsProducerSettings,
    PipelineSettingsProducerState,
    PipelineSettingsUnit,
    flatten_component_settings,
    flatten_ez_settings,
    sanitize_settings_column_name,
    sanitize_settings_value,
)
from .util.profile import profile_method, profile_subpub
from .util.segment import SegmentTracker, end_of_stream, find_gaps
from .util.streamdim import (
    STREAMING_DIMS,
    guess_stream_dim,
    resolve_configured_stream_dim,
    resolve_feature_dim,
    resolve_stream_dim,
    resolve_transform_dim,
)
from .util.typeresolution import check_message_type_compatibility, resolve_typevar

__all__ = [
    # Version
    "__version__",
    # Protocols
    "Processor",
    "Producer",
    "Consumer",
    "Transformer",
    "StatefulProcessor",
    "StatefulProducer",
    "StatefulConsumer",
    "StatefulTransformer",
    "AdaptiveTransformer",
    # Type variables
    "MessageInType",
    "MessageOutType",
    "SettingsType",
    "StateType",
    "ProducerType",
    "ConsumerType",
    "TransformerType",
    "AdaptiveTransformerType",
    "ClockDrivenProducerType",
    # Decorators
    "processor_state",
    # Base processor classes
    "BaseProcessor",
    "BaseProducer",
    "BaseConsumer",
    "BaseTransformer",
    # Stateful classes
    "Stateful",
    "BaseStatefulProcessor",
    "BaseStatefulProducer",
    "BaseStatefulConsumer",
    "BaseStatefulTransformer",
    "BaseAdaptiveTransformer",
    "BaseAsyncTransformer",
    # Clock-driven producers
    "BaseClockDrivenProducer",
    "ClockDrivenSettings",
    "ClockDrivenSettingsType",
    "ClockDrivenState",
    # Composite classes
    "CompositeStateful",
    "CompositeProcessor",
    "CompositeProducer",
    # Unit classes
    "BaseProducerUnit",
    "BaseProcessorUnit",
    "BaseConsumerUnit",
    "BaseTransformerUnit",
    "BaseAdaptiveTransformerUnit",
    "BaseClockDrivenUnit",
    "GenAxisArray",
    # Type resolution helpers
    "get_base_producer_type",
    "get_base_consumer_type",
    "get_base_transformer_type",
    "get_base_adaptive_transformer_type",
    "get_base_clockdriven_producer_type",
    "_get_base_processor_settings_type",
    "_get_base_processor_message_in_type",
    "_get_base_processor_message_out_type",
    "_get_base_processor_state_type",
    "_get_processor_message_type",
    # Message types
    "DEFAULT_REMOVAL",
    "STREAMING_DIMS",
    "SampleMessage",
    "SampleTriggerMessage",
    "SegmentTracker",
    "end_of_stream",
    "find_gaps",
    "is_sample_message",
    "resolve_configured_stream_dim",
    "resolve_feature_dim",
    "resolve_stream_dim",
    "resolve_transform_dim",
    "guess_stream_dim",
    "suppress_axis_deprecation",
    "warn_axis_deprecated",
    # Pipeline settings producer
    "INIT_FINAL_COMPONENT_ADDRESS",
    "PipelineSettingsEvent",
    "PipelineSettingsEventType",
    "PipelineSettingsProducer",
    "PipelineSettingsProducerSettings",
    "PipelineSettingsProducerState",
    "PipelineSettingsUnit",
    "flatten_component_settings",
    "flatten_ez_settings",
    "sanitize_settings_column_name",
    "sanitize_settings_value",
    # Profiling
    "profile_method",
    "profile_subpub",
    # Async utilities
    "CoroutineExecutionError",
    "SyncToAsyncGeneratorWrapper",
    "run_coroutine_sync",
    # Type utilities
    "check_message_type_compatibility",
    "resolve_typevar",
    # Clock and Counter
    "BaseBranchSwitch",
    "BranchSwitch",
    "BranchSwitchSettings",
    "BranchSwitchState",
    "Clock",
    "ClockProducer",
    "ClockSettings",
    "ClockState",
    "Counter",
    "CounterSettings",
    "CounterTransformer",
    "CounterTransformerState",
    # Steady clock synchronization
    "SteadyClockSync",
    "default_steady_clock_ns",
    "get_steady_clock_sync",
    "monotonic_to_steady",
    "monotonic_to_steady_ns",
    "steady_to_monotonic",
    "steady_to_monotonic_ns",
]
