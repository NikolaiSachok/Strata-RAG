"""Per-request LLM token/cost accounting — a non-invasive usage accumulator (issue #61).

WHY a contextvar accumulator (and not a return-value change):

A single `/chat` turn is a multi-call agent loop — the ReAct loop prompt, the compose prompt, and
the eval judge each call `LLMBackend.complete()`, often a dozen+ times per turn. We want to sum the
token usage (and cost) across ALL of those calls and attach the total to the response. The naive
way — make `complete()` RETURN usage alongside the text — would change the Protocol's signature and
force EVERY one of its many callers (generate.py, agent.py, eval.py, router.py, guardrails.py) to
thread a usage object through. That's invasive and error-prone.

Instead we use a `contextvars.ContextVar` as an ambient, opt-in sink. The API handler opens a
`with collect() as calls:` scope around the request; inside it, each backend's `complete()` calls
`record(CallUsage(...))` AFTER a successful call. Outside any `collect()` scope (CLI use, tests,
background code) `record()` is a silent no-op — so the instrumentation is invisible to every code
path that doesn't ask for it, and `complete()`'s signature is untouched.

contextvars (not a plain global) so the accumulator is correct under concurrency: FastAPI can serve
requests on different threads / async tasks, and a ContextVar gives each its OWN active list rather
than interleaving two requests' calls into one total.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from . import pricing


@dataclass
class CallUsage:
    """The token accounting for ONE `complete()` call.

    `cost_usd` is optional: None means "cost unknown for this call" (an unpriced model on a metered
    backend). The CLI backend fills it from the CLI's own `total_cost_usd`; the API/OpenAI backends
    fill it via `pricing.estimate_cost`; either may be None if the model isn't in the price table."""
    backend: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None = None

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
        }


# The ambient sink. When set to a list, `record()` appends to it; when None (the default, and after
# a `collect()` scope exits) `record()` is a no-op. Default None so non-request code is unaffected.
_active: contextvars.ContextVar[list[CallUsage] | None] = contextvars.ContextVar(
    "rageval_usage_active", default=None
)


def record(call: CallUsage) -> None:
    """Append one call's usage to the active accumulator, if a `collect()` scope is open.

    No-op when no scope is active (the common case for CLI/tests/background code) — this is what
    makes the instrumentation non-invasive: a backend always calls `record(...)`, but it only
    matters inside an API request that opened a `collect()`."""
    acc = _active.get()
    if acc is not None:
        acc.append(call)


@contextmanager
def collect() -> Iterator[list[CallUsage]]:
    """Open a usage-collection scope: sets a FRESH accumulator list, yields it, resets on exit.

    Usage (in the API handler)::

        with usage.collect() as calls:
            ... run the agent turn (many complete() calls) ...
        summary = usage.summarize(calls)

    The `reset(token)` in `finally` restores the PREVIOUS contextvar value (None at the top level,
    or an outer scope's list if nested), so scopes compose cleanly and never leak state between
    requests."""
    calls: list[CallUsage] = []
    token = _active.set(calls)
    try:
        yield calls
    finally:
        _active.reset(token)


def summarize(calls: list[CallUsage]) -> dict:
    """Fold a list of per-call usages into one render-ready summary dict.

    Totals input/output tokens and cost across all calls. Cost handling is the subtle part:
      * If EVERY call has a numeric cost → the total is their sum.
      * If ANY call's cost is None AND we cannot re-derive it from the price table → the TOTAL cost
        is None (honest "unknown"), because a partial sum would understate the real cost.
      * We DO try to re-price a None-cost call from `pricing.estimate_cost` (using its backend/model
        + tokens) before giving up — so a metered call that arrived without a cost but whose model
        IS in the table still contributes, and only a genuinely unpriceable call forces None.

    `backend`/`model` report the last call's values (a turn is single-backend in practice; if it
    weren't, the per-call list still carries the exact breakdown). Empty input → a zeroed summary
    with cost 0.0 (nothing ran, so nothing cost anything)."""
    n = len(calls)
    total_in = sum(c.input_tokens for c in calls)
    total_out = sum(c.output_tokens for c in calls)

    total_cost: float | None = 0.0
    for c in calls:
        cost = c.cost_usd
        if cost is None:
            # Try to re-derive from the price table before conceding "unknown".
            cost = pricing.estimate_cost(c.model, c.input_tokens, c.output_tokens)
        if cost is None:
            total_cost = None  # one unpriceable call → the whole total is unknown
            break
        total_cost = (total_cost or 0.0) + cost

    backend = calls[-1].backend if calls else ""
    model = calls[-1].model if calls else ""
    return {
        "n_calls": n,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cost_usd": total_cost,
        "backend": backend,
        "model": model,
        "calls": [c.to_dict() for c in calls],
    }
