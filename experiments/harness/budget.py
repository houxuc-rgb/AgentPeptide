"""Budget accounting shared by every optimizer (EXPERIMENTS.md section 2.2).

Budget-matched comparisons use ``predictor_calls`` as the single matching
quantity.  Definition used throughout the harness:

    one predictor call = one cache-MISS forward pass of ONE sequence through
    ONE property model.

So scoring a new sequence on all three properties costs 3 calls; a cache hit
costs 0 and is counted separately in ``cache_hits``.  Cache hit rates must be
reported next to any budget-matched result, otherwise a warm cache makes
"equal budget" meaningless.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


class BudgetExhausted(RuntimeError):
    """Raised BEFORE a forward pass that would exceed the predictor limit."""


@dataclass
class Budget:
    predictor_limit: Optional[int] = None  # None = unlimited
    predictor_calls: int = 0
    cache_hits: int = 0
    llm_calls: int = 0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_cached_tokens: int = 0  # subset of llm_prompt_tokens served from the provider prompt cache
    _t0: Optional[float] = field(default=None, repr=False)
    _elapsed: float = field(default=0.0, repr=False)

    # --- clock -------------------------------------------------------------
    def start(self) -> None:
        if self._t0 is None:
            self._t0 = time.monotonic()

    def stop(self) -> None:
        if self._t0 is not None:
            self._elapsed += time.monotonic() - self._t0
            self._t0 = None

    @property
    def wall_clock_s(self) -> float:
        running = (time.monotonic() - self._t0) if self._t0 is not None else 0.0
        return self._elapsed + running

    # --- predictor ---------------------------------------------------------
    @property
    def predictor_remaining(self) -> Optional[int]:
        if self.predictor_limit is None:
            return None
        return self.predictor_limit - self.predictor_calls

    def charge_predictor(self, n_forwards: int) -> None:
        """Charge ``n_forwards`` cache-miss forwards; raise if over the limit.

        All-or-nothing: if the charge does not fit, nothing is charged and the
        caller must not run the forward pass.
        """
        if n_forwards < 0:
            raise ValueError("n_forwards must be >= 0")
        if self.predictor_limit is not None and self.predictor_calls + n_forwards > self.predictor_limit:
            raise BudgetExhausted(
                f"predictor budget {self.predictor_limit} would be exceeded: "
                f"{self.predictor_calls} used + {n_forwards} requested"
            )
        self.predictor_calls += n_forwards

    def record_cache_hits(self, n: int) -> None:
        self.cache_hits += n

    @property
    def cache_hit_rate(self) -> Optional[float]:
        total = self.cache_hits + self.predictor_calls
        return None if total == 0 else self.cache_hits / total

    # --- llm ---------------------------------------------------------------
    def record_llm(self, prompt_tokens: int = 0, completion_tokens: int = 0,
                   cached_tokens: int = 0) -> None:
        self.llm_calls += 1
        self.llm_prompt_tokens += int(prompt_tokens)
        self.llm_completion_tokens += int(completion_tokens)
        self.llm_cached_tokens += int(cached_tokens)

    def to_dict(self) -> dict:
        return {
            "predictor_limit": self.predictor_limit,
            "predictor_calls": self.predictor_calls,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": self.cache_hit_rate,
            "llm_calls": self.llm_calls,
            "llm_prompt_tokens": self.llm_prompt_tokens,
            "llm_completion_tokens": self.llm_completion_tokens,
            "llm_cached_tokens": self.llm_cached_tokens,
            "wall_clock_s": round(self.wall_clock_s, 3),
        }
