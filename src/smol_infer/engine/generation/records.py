"""Values the generation engine publishes to callers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TokenOutput:
    request_id: str
    token_id: int
    emitted_at: float
