"""Values the generation engine publishes to callers."""

from __future__ import annotations

from dataclasses import dataclass

from smol_infer.engine.generation.scheduler import ForwardKind


@dataclass(frozen=True, slots=True)
class TokenOutput:
    request_id: str
    token_id: int
    emitted_at: float


@dataclass(frozen=True, slots=True)
class ForwardTelemetry:
    request_count: int
    token_count: int
    duration: float
    group_usage: tuple[int, ...]
    obligations: tuple[int, ...]
    submitted_at: float
    retired_at: float
    succeeded: bool


@dataclass(frozen=True, slots=True)
class ForwardRecord:
    kind: ForwardKind
    request_ids: tuple[str, ...]
    token_counts: tuple[int, ...]
    telemetry: ForwardTelemetry
    execution_duration: float | None
