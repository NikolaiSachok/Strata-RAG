"""Unit tests for the approximate per-model price table (rageval/pricing.py, issue #61).

Cost display needs to turn token counts into dollars for the metered backends (api/openai) that
report tokens but no price. These tests pin the behaviour that matters: a KNOWN model prices, an
UNKNOWN model returns None (so the UI says "unavailable", never a misleading $0), a DATED id
resolves by prefix, the longest/most-specific prefix wins, and an env override patches the table.
"""

from __future__ import annotations

import pytest

from rageval import pricing


def test_known_model_prices_input_and_output():
    # 1M input @ $3/Mtok + 1M output @ $15/Mtok = $18 for claude-sonnet-4.
    cost = pricing.estimate_cost("claude-sonnet-4", 1_000_000, 1_000_000)
    assert cost == pytest.approx(18.0)


def test_unknown_model_returns_none():
    # None (not 0.0) so the UI can distinguish "free" from "we can't price this".
    assert pricing.estimate_cost("some-unlisted-model-xyz", 1000, 1000) is None


def test_dated_id_resolves_by_prefix():
    # A snapshot-dated id must resolve to its family row without a per-date table entry.
    base = pricing.estimate_cost("claude-opus-4", 1_000_000, 0)
    dated = pricing.estimate_cost("claude-opus-4-8-20260501", 1_000_000, 0)
    assert dated == base
    assert dated is not None


def test_longest_prefix_wins_over_shorter_sibling():
    # gpt-4o-mini is much cheaper than gpt-4o; the more specific prefix must win, not gpt-4o.
    mini = pricing.estimate_cost("gpt-4o-mini-2026-01-01", 1_000_000, 0)
    full = pricing.estimate_cost("gpt-4o-2026-01-01", 1_000_000, 0)
    assert mini is not None and full is not None
    assert mini < full


def test_zero_tokens_priced_model_is_zero_not_none():
    assert pricing.estimate_cost("gpt-4o", 0, 0) == 0.0


def test_env_override_patches_table(monkeypatch):
    monkeypatch.setenv("RAGEVAL_PRICE_OVERRIDES", '{"my-local-model": [2.0, 4.0]}')
    cost = pricing.estimate_cost("my-local-model", 1_000_000, 1_000_000)
    assert cost == pytest.approx(6.0)


def test_env_override_wins_over_builtin(monkeypatch):
    monkeypatch.setenv("RAGEVAL_PRICE_OVERRIDES", '{"gpt-4o": [0.0, 0.0]}')
    assert pricing.estimate_cost("gpt-4o", 1_000_000, 1_000_000) == 0.0


def test_gpt5_dated_id_resolves_to_mini_not_base(monkeypatch):
    """#63: a dated gpt-5.4-mini id must resolve to the MINI row (longest prefix), not the cheaper-
    looking-but-wrong `gpt-5` / `gpt-5.4` base rows. mini output is $2/Mtok, base is $10/Mtok."""
    monkeypatch.delenv("RAGEVAL_PRICE_OVERRIDES", raising=False)
    mini = pricing.price_for("gpt-5.4-mini-2026-03-17")
    assert mini == (0.25, 2.0)
    base = pricing.price_for("gpt-5.4-2026-03-17")
    assert base == (1.25, 10.0)
    # nano is the cheapest of the three families.
    assert pricing.price_for("gpt-5-nano") == (0.05, 0.40)


def test_price_for_returns_pair_or_none():
    """#63: the public price_for accessor returns the (in, out) pair for a known model, None else."""
    assert pricing.price_for("gpt-5") == (1.25, 10.0)
    assert pricing.price_for("claude-opus-4-8-20260501") == (15.0, 75.0)  # dated → family row
    assert pricing.price_for("some-unlisted-model-xyz") is None
    assert pricing.price_for("") is None


def test_malformed_override_is_ignored(monkeypatch):
    # A bad env value must never crash pricing — it falls back to the built-in table.
    monkeypatch.setenv("RAGEVAL_PRICE_OVERRIDES", "not-json{{")
    assert pricing.estimate_cost("gpt-4o", 1_000_000, 0) is not None
    # A malformed single entry is skipped but valid ones still apply.
    monkeypatch.setenv("RAGEVAL_PRICE_OVERRIDES", '{"bad": ["x"], "ok-model": [1.0, 1.0]}')
    assert pricing.estimate_cost("bad", 1000, 1000) is None
    assert pricing.estimate_cost("ok-model", 1_000_000, 0) == pytest.approx(1.0)
