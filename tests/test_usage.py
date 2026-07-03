"""Unit tests for the per-request usage accumulator (rageval/usage.py, issue #61).

The accumulator is a contextvar sink: `record()` is a no-op OUTSIDE a `collect()` scope (so
non-request code is unaffected) and appends INSIDE one. `summarize()` folds the collected calls
into totals, with the subtle cost rule — one unpriceable call makes the TOTAL cost unknown (None),
but a None-cost call whose model IS in the price table is re-priced rather than lost.
"""

from __future__ import annotations

import pytest

from rageval import usage
from rageval.usage import CallUsage, collect, record, summarize


def _call(inp=10, out=5, cost=0.001, backend="api", model="claude-sonnet-4"):
    return CallUsage(backend=backend, model=model, input_tokens=inp, output_tokens=out,
                     cost_usd=cost)


def test_record_outside_scope_is_noop():
    # No collect() scope open → record must silently do nothing (never raise), so CLI/tests/
    # background code that calls a backend is unaffected by the telemetry.
    record(_call())  # must not raise


def test_collect_captures_records():
    with collect() as calls:
        record(_call(inp=10, out=5))
        record(_call(inp=20, out=7))
    assert len(calls) == 2
    assert [c.input_tokens for c in calls] == [10, 20]


def test_collect_scope_resets_on_exit():
    # After a scope exits, record() is a no-op again (the contextvar is reset).
    with collect() as calls:
        record(_call())
    assert len(calls) == 1
    record(_call())  # outside now → no-op
    assert len(calls) == 1


def test_summarize_totals_tokens_and_cost():
    calls = [_call(inp=10, out=5, cost=0.001), _call(inp=20, out=10, cost=0.002)]
    s = summarize(calls)
    assert s["n_calls"] == 2
    assert s["input_tokens"] == 30
    assert s["output_tokens"] == 15
    assert s["cost_usd"] == pytest.approx(0.003)
    assert s["backend"] == "api"
    assert len(s["calls"]) == 2


def test_summarize_empty_is_zeroed():
    s = summarize([])
    assert s["n_calls"] == 0
    assert s["input_tokens"] == 0
    assert s["cost_usd"] == 0.0
    assert s["calls"] == []


def test_summarize_reprices_none_cost_from_table():
    # A call arriving with cost None but a KNOWN model must be re-priced from the table, not lost.
    calls = [CallUsage(backend="api", model="claude-sonnet-4",
                       input_tokens=1_000_000, output_tokens=0, cost_usd=None)]
    s = summarize(calls)
    assert s["cost_usd"] is not None
    assert s["cost_usd"] == pytest.approx(3.0)  # 1M input @ $3/Mtok


def test_summarize_unpriceable_call_makes_total_none():
    # A None-cost call whose model is NOT in the table can't be priced → the whole total is None
    # (honest "unknown"), never a misleadingly-low partial sum.
    calls = [
        _call(cost=0.001, model="claude-sonnet-4"),
        CallUsage(backend="openai", model="totally-unknown-model",
                  input_tokens=100, output_tokens=50, cost_usd=None),
    ]
    s = summarize(calls)
    assert s["cost_usd"] is None
    # tokens still sum even when cost is unknown.
    assert s["input_tokens"] == 110


def test_missing_field_safety_zeros():
    # A CallUsage built defensively with zeros (the backend's error path) summarizes cleanly.
    calls = [CallUsage(backend="cli", model="claude-opus-4-8",
                       input_tokens=0, output_tokens=0, cost_usd=None)]
    s = summarize(calls)
    # None cost model IS priceable (claude-opus-4-8) but with 0 tokens → 0.0, not None.
    assert s["cost_usd"] == 0.0
    assert s["n_calls"] == 1


def test_collect_is_isolated_between_scopes():
    with collect() as first:
        record(_call(inp=1))
    with collect() as second:
        record(_call(inp=2))
    # Each scope has its OWN list — no leakage between them.
    assert [c.input_tokens for c in first] == [1]
    assert [c.input_tokens for c in second] == [2]
