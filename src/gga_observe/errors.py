"""Fail-closed exception hierarchy for GGA local harness.

Every unexpected state, missing field, transport failure, invalid server capability,
unparseable model output, or rejected game action must raise one of these errors
with full diagnostic context rather than falling back to defaults or no-ops.
"""
from __future__ import annotations

from typing import Any


class GGAFailClosedError(RuntimeError):
    """Base error for all fail-closed conditions in gga_observe."""

    stage: str = "unknown"

    # %% [method:GGAFailClosedError.__init__:start]
    def __init__(
        self,
        message: str,
        *,
        stage: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if stage is not None:
            self.stage = stage
        self.message = message
        self.details: dict[str, Any] = details if details is not None else {}
    # %% [method:GGAFailClosedError.__init__:end]

    # %% [method:GGAFailClosedError.to_dict:start]
    def to_dict(self) -> dict[str, Any]:
        return {
            "error_type": type(self).__name__,
            "stage": self.stage,
            "message": self.message,
            "details": self.details,
        }
    # %% [method:GGAFailClosedError.to_dict:end]


class ConfigValidationError(GGAFailClosedError):
    stage = "config_validation"


class ServerValidationError(GGAFailClosedError):
    stage = "server_validation"


class ObservationSchemaError(GGAFailClosedError):
    stage = "observation_validation"


class LLMRequestError(GGAFailClosedError):
    stage = "llm_request"


class ActionParseError(GGAFailClosedError):
    stage = "action_parse"


class ToolExecutionError(GGAFailClosedError):
    stage = "tool_execution"


class MemorySynthesisError(GGAFailClosedError):
    stage = "memory_synthesis"


class CalibrationError(GGAFailClosedError):
    stage = "calibration"


class HALError(GGAFailClosedError):
    stage = "hal"


class ReflexPolicyError(GGAFailClosedError):
    stage = "reflex_policy"
