"""Approximate per-model token prices — turn a token count into a dollar estimate.

WHY this exists: two of the three LLM backends (the Anthropic API and the OpenAI-compatible
API) return a token `usage` block but NO cost figure — the provider bills you out-of-band from a
price sheet. To show a per-answer / per-session cost in the UI (issue #61) we therefore need our
OWN price table. The third backend (the `claude` CLI) already reports its own `total_cost_usd`, so
it never consults this module.

HONESTY — these prices are APPROXIMATE and WILL go stale. Provider list prices change, and this
table is a hand-maintained snapshot, not a live feed. The UI labels the number an *estimate* for
exactly this reason. Treat it as an order-of-magnitude teaching signal ("this turn cost fractions
of a cent, and the CLI subscription cost nothing per request"), not an invoice.

Prices are expressed as USD per MILLION tokens (the unit every provider quotes), split input vs
output because output tokens are billed several times higher than input. `estimate_cost` converts
a raw token count into dollars.

OVERRIDE — set `RAGEVAL_PRICE_OVERRIDES` to a JSON object mapping a model-id prefix to a
`[input_per_mtok, output_per_mtok]` pair to patch or extend the table without a code change, e.g.

    RAGEVAL_PRICE_OVERRIDES='{"claude-opus-4-8": [15.0, 75.0], "my-local-model": [0, 0]}'

so a new/renamed model — or a negotiated rate — can be priced immediately. A malformed value is
ignored (never crash pricing over a bad env var); a valid one wins over the built-in table.
"""

from __future__ import annotations

import json
import os

# model-id PREFIX → (input_usd_per_mtok, output_usd_per_mtok). Approximate list prices; see the
# module docstring. Matched by PREFIX (see `estimate_cost`) so a dated id like
# `claude-opus-4-8-20260501` or `gpt-5.4-mini-2026-03-17` resolves to its family's row without a
# table entry per snapshot date. Keep the ids GENERIC (public provider names only).
#
# NOTE on the gpt-5.x rows: those figures are BEST-EFFORT ESTIMATES to verify against the live
# provider price sheet — the live model list (llm.list_models, #63) can now surface ids we haven't
# hand-priced, so we seed plausible rows here and let RAGEVAL_PRICE_OVERRIDES correct any that drift.
# Longest-prefix wins (see `_lookup`), so `gpt-5.4-mini` correctly beats both `gpt-5.4` and `gpt-5`;
# order below is for readability only, not correctness.
PRICES: dict[str, tuple[float, float]] = {
    # --- Anthropic Claude (USD / Mtok) ---
    "claude-opus-4": (15.0, 75.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-haiku-4": (1.0, 5.0),
    "claude-3-5-sonnet": (3.0, 15.0),
    "claude-3-5-haiku": (0.80, 4.0),
    "claude-3-opus": (15.0, 75.0),
    "claude-3-haiku": (0.25, 1.25),
    # --- OpenAI GPT (USD / Mtok) ---
    # gpt-5.x figures are ESTIMATES — verify against the provider price sheet (see note above).
    "gpt-5.4-mini": (0.25, 2.0),
    "gpt-5.4-nano": (0.05, 0.40),
    "gpt-5.4": (1.25, 10.0),
    "gpt-5-mini": (0.25, 2.0),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5": (1.25, 10.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.0),
    "gpt-4-turbo": (10.0, 30.0),
    "gpt-4": (30.0, 60.0),
    "gpt-3.5-turbo": (0.50, 1.50),
}


def _overrides() -> dict[str, tuple[float, float]]:
    """Parse RAGEVAL_PRICE_OVERRIDES (JSON: {prefix: [in, out]}) → a price map.

    Defensive: unset/blank/malformed → {} (pricing silently falls back to the built-in table). A
    single bad entry (wrong shape, non-numeric) is skipped rather than failing the whole parse —
    a price override is a convenience, never a reason to break cost display."""
    raw = os.environ.get("RAGEVAL_PRICE_OVERRIDES", "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, tuple[float, float]] = {}
    for key, val in data.items():
        try:
            in_p, out_p = val  # a 2-sequence [input, output]
            out[str(key)] = (float(in_p), float(out_p))
        except (TypeError, ValueError):
            continue  # skip a malformed entry, keep the rest
    return out


def _lookup(model: str) -> tuple[float, float] | None:
    """Resolve a model id to its (input, output) per-Mtok price by LONGEST-PREFIX match.

    Overrides are consulted first (they win over the built-in table), then PRICES. Longest-prefix
    so a more specific id (`gpt-4o-mini`) beats a shorter sibling (`gpt-4o`) — otherwise `gpt-4o`
    would shadow `gpt-4o-mini` and misprice it. Returns None when nothing matches (→ unknown model
    → no estimate)."""
    if not model:
        return None
    table = {**PRICES, **_overrides()}
    # Longest prefix first so the most specific family row wins.
    best: str | None = None
    for prefix in table:
        if model.startswith(prefix) and (best is None or len(prefix) > len(best)):
            best = prefix
    return table[best] if best is not None else None


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimate the USD cost of one call from its token counts, or None if the model is unpriced.

    None (not 0.0) signals "we can't price this model" so the UI can say "cost unavailable" rather
    than imply a call was free. A priced model with zero tokens correctly returns 0.0."""
    price = _lookup(model)
    if price is None:
        return None
    in_per_mtok, out_per_mtok = price
    return (input_tokens / 1_000_000) * in_per_mtok + (output_tokens / 1_000_000) * out_per_mtok


def price_for(model: str) -> tuple[float, float] | None:
    """Return the (input_per_mtok, output_per_mtok) price pair for a model id, or None if unpriced.

    The public accessor over `_lookup` (same longest-prefix + override rules). Callers that want to
    LABEL a model with its price — e.g. the /backends model menu (#63), which annotates each live
    model id with its per-Mtok rates — use this instead of estimate_cost (which needs token counts).
    None means 'we can't price this id' so the UI can say so rather than imply free."""
    return _lookup(model)
