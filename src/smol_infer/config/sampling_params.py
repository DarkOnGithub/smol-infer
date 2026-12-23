from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class SamplingParams:
    """How one request chooses tokens, greedy unless `temperature` is positive.

    `top_p` samples from the smallest set of most likely tokens whose
    probability reaches it. Greedy requests ignore `top_p` and `seed`. Without a
    seed, the engine chooses a random one at submission.
    """

    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer")


GREEDY = SamplingParams()
