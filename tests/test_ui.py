"""Unit tests for the thin Streamlit UI's PURE helpers (rageval/ui.py, issue #6).

These exercise the request builder, the HTTP-call wrappers, the response→view-model shaping, and
history handling — with a MOCKED transport. There is NO running server, NO browser, and NO live
backend; we never drive the Streamlit runtime (that glue is `main()`, excluded from coverage). The
point is that "the UI surfaces the engine's signals" is asserted against the view-model dicts the
render layer consumes, so the contract is testable without any of Streamlit's machinery.
"""

from __future__ import annotations

import pytest

from rageval import ui


# ---------------------------------------------------------------------------
# A tiny mock transport with the `requests` response/raise_for_status surface.
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, json_body=None, status_ok=True):
        self._json = json_body if json_body is not None else {}
        self._ok = status_ok

    def raise_for_status(self):
        if not self._ok:
            raise RuntimeError("HTTP 500")

    def json(self):
        return self._json


class RecordingPost:
    """Captures the args of the last call so we can assert the request shape."""
    def __init__(self, response: FakeResponse):
        self._response = response
        self.url = None
        self.json = None
        self.timeout = None
        self.calls = 0

    def __call__(self, url, json=None, timeout=None):  # mimics requests.post signature
        self.calls += 1
        self.url = url
        self.json = json
        self.timeout = timeout
        return self._response


# A representative full /chat response body (the ChatResponse contract from api.py).
CHAT_BODY = {
    "question": "list games and describe one",
    "answer": "Games: Alpha; Alpha is fruit-themed [1].",
    "sources": ["northwind/1 (overview.md)"],
    "trajectory": [
        {"tool": "query_metadata", "args": {"intent": "list"}, "thought": "list the games",
         "result_summary": "2 rows", "ok": True},
        {"tool": "semantic_search", "args": {"query": "describe Alpha"}, "thought": "now describe",
         "result_summary": "1 chunk", "ok": True},
    ],
    "routing": {"mode": "agent", "tool_calls": 2,
                "tools_used": ["query_metadata", "semantic_search"], "hybrid": True},
    "eval": {
        "faithfulness": {"score": 5, "severity": "none", "reason": "grounded"},
        "answer_relevance": {"score": 4, "severity": "minor", "reason": "on topic"},
        "overall_pass": True,
        "findings": [],
    },
    "guardrail": {
        "sentinel_used": True, "safe": True,
        "input_max_severity": "none", "output_max_severity": "none",
        "input_findings": [], "output_findings": [],
        "quarantined_chunks": [], "layers": {"input_scan": True, "output_scan": True},
    },
}


# ===========================================================================
# Base-URL resolution
# ===========================================================================

def test_api_url_default_when_unset():
    assert ui.api_url_from_env({}) == "http://localhost:8000"


def test_api_url_from_env_overrides_and_strips_slash():
    assert ui.api_url_from_env({"RAGEVAL_API_URL": "http://host:9000/"}) == "http://host:9000"


def test_chat_timeout_default_when_unset():
    assert ui.chat_timeout_from_env({}) == ui.DEFAULT_CHAT_TIMEOUT


def test_chat_timeout_from_env_override():
    assert ui.chat_timeout_from_env({"RAGEVAL_UI_TIMEOUT": "600"}) == 600.0


def test_chat_timeout_bad_or_nonpositive_values_fall_back():
    # A non-numeric, empty, zero, or negative override must never yield a zero/negative timeout
    # (which would fail every request) — it falls back to the safe default.
    for bad in ("", "abc", "0", "-5"):
        assert ui.chat_timeout_from_env({"RAGEVAL_UI_TIMEOUT": bad}) == ui.DEFAULT_CHAT_TIMEOUT


# ===========================================================================
# History handling + request building
# ===========================================================================

def test_append_turn_is_non_mutating():
    h0: list[dict] = []
    h1 = ui.append_turn(h0, "user", "hi")
    h2 = ui.append_turn(h1, "assistant", "hello")
    assert h0 == []                      # original untouched
    assert h1 == [{"role": "user", "content": "hi"}]
    assert h2[-1] == {"role": "assistant", "content": "hello"}
    assert len(h2) == 2


def test_build_chat_request_carries_history():
    history = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]
    body = ui.build_chat_request("q2", history)
    assert body["question"] == "q2"
    assert body["history"] == history
    # A copy, not the same list object, so later mutation of session state can't alias the request.
    assert body["history"] is not history


# ===========================================================================
# call_chat — the HTTP boundary, with a mocked transport
# ===========================================================================

def test_call_chat_posts_to_chat_with_body():
    post = RecordingPost(FakeResponse(CHAT_BODY))
    history = [{"role": "user", "content": "earlier"}]
    out = ui.call_chat(post, "http://localhost:8000", "now", history)
    assert post.url == "http://localhost:8000/chat"
    assert post.json == {"question": "now", "history": history}
    assert post.timeout == ui.DEFAULT_CHAT_TIMEOUT
    assert out["answer"].startswith("Games:")


def test_call_chat_timeout_error_carries_actionable_hint():
    # A read-timeout should surface the knob to raise it (not just the raw transport error), so the
    # user knows a slow agent turn isn't a broken backend.
    def slow(*a, **k):
        raise TimeoutError("Read timed out. (read timeout=300.0)")
    with pytest.raises(ui.APIError) as ei:
        ui.call_chat(slow, "http://localhost:8000", "q", [], timeout=300.0)
    msg = str(ei.value)
    assert "RAGEVAL_UI_TIMEOUT" in msg
    assert "300" in msg


def test_call_chat_wraps_transport_error_as_apierror():
    def boom(*a, **k):
        raise ConnectionError("refused")
    with pytest.raises(ui.APIError) as ei:
        ui.call_chat(boom, "http://localhost:8000", "q", [])
    assert "failed" in str(ei.value)


def test_call_chat_wraps_non_2xx_as_apierror():
    post = RecordingPost(FakeResponse({}, status_ok=False))
    with pytest.raises(ui.APIError):
        ui.call_chat(post, "http://localhost:8000", "q", [])


# ===========================================================================
# call_health — best-effort, never raises
# ===========================================================================

def test_call_health_returns_body():
    health = {"status": "ok", "chunks_indexed": 42, "pipeline_ready": True,
              "llm": {"backend": "anthropic"}}
    get = RecordingPost(FakeResponse(health))
    assert ui.call_health(get, "http://localhost:8000") == health
    assert get.url == "http://localhost:8000/health"


def test_call_health_returns_none_on_failure():
    def boom(*a, **k):
        raise ConnectionError("down")
    assert ui.call_health(boom, "http://localhost:8000") is None


# ===========================================================================
# Response → view-model shaping (the heart of "surface the signals")
# ===========================================================================

def test_shape_response_surfaces_all_signals():
    v = ui.shape_response(CHAT_BODY)
    assert v["answer"].startswith("Games:")
    assert v["sources"] == ["northwind/1 (overview.md)"]
    # routing
    assert v["routing"]["mode"] == "agent"
    assert v["routing"]["tools_used"] == ["query_metadata", "semantic_search"]
    assert v["routing"]["hybrid"] is True
    assert v["routing"]["tool_calls"] == 2
    # trajectory — ordered, numbered, show-your-work
    assert [s["n"] for s in v["trajectory"]] == [1, 2]
    assert [s["tool"] for s in v["trajectory"]] == ["query_metadata", "semantic_search"]
    assert v["trajectory"][0]["thought"] == "list the games"
    # eval
    assert v["eval"]["overall_pass"] is True
    assert "PASS" in v["eval"]["badge"]
    assert v["eval"]["faithfulness"]["score"] == 5
    assert v["eval"]["answer_relevance"]["severity"] == "minor"
    # guardrail
    assert v["guardrail"]["safe"] is True
    assert v["guardrail"]["layers_fired"] == ["input_scan", "output_scan"]


def test_shape_eval_fail_badge_is_red():
    body = {"eval": {"faithfulness": {"score": 1, "severity": "major", "reason": "hallucinated"},
                     "answer_relevance": {"score": 3, "severity": "minor", "reason": "ok"},
                     "overall_pass": False, "findings": ["unsupported claim"]}}
    ev = ui.shape_eval(body)
    assert ev["overall_pass"] is False
    assert "FAIL" in ev["badge"]
    assert ev["findings"] == ["unsupported claim"]


def test_shape_guardrail_collects_findings_and_unsafe():
    body = {"guardrail": {"safe": False, "layers": {"input_scan": True, "output_scan": False},
                          "input_findings": [{"pattern": "jailbreak", "severity": "high",
                                              "snippet": "ignore previous", "where": "input"}],
                          "output_findings": [{"pattern": "exfil_url", "severity": "high",
                                               "snippet": "http://x", "where": "output"}],
                          "quarantined_chunks": ["c3"]}}
    g = ui.shape_guardrail(body)
    assert g["safe"] is False
    assert g["layers_fired"] == ["input_scan"]
    assert {f["pattern"] for f in g["findings"]} == {"jailbreak", "exfil_url"}
    assert g["quarantined_chunks"] == ["c3"]


def test_shape_routing_handles_ask_shape():
    """/ask carries route/executed_route, not a tools list — still renders a uniform routing view."""
    body = {"routing": {"route": "semantic", "executed_route": "semantic", "method": "rules",
                        "confidence": 0.9, "reasoning": "meaning question", "fell_back": False}}
    r = ui.shape_routing(body)
    assert r["tools_used"] == ["semantic"]
    assert r["hybrid"] is False
    assert r["mode"] in ("rules", "semantic", "—")  # falls back to method when no mode


def test_shape_response_tolerates_missing_blocks():
    """A degraded/partial body must not KeyError the UI (e.g. an /ask response with no trajectory)."""
    v = ui.shape_response({"answer": "hi", "sources": []})
    assert v["answer"] == "hi"
    assert v["trajectory"] == []
    assert v["eval"]["overall_pass"] is False
    assert v["routing"]["tools_used"] == []
    assert v["guardrail"]["safe"] is True


@pytest.mark.parametrize("empty_answer", [None, ""])
def test_empty_answer_does_not_wedge_history(empty_answer):
    """Regression (review M1): a turn whose backend answer is empty/None must not poison the
    replayed transcript. The persisted assistant `content` must be non-empty so the NEXT turn's
    build_chat_request produces a body the API's ChatMessage.content (min_length=1) would accept —
    otherwise every subsequent /chat 422s and the conversation is wedged until "Clear conversation".
    """
    view = ui.shape_response({"answer": empty_answer, "sources": []})
    # This mirrors the persistence in main(): coalesce the assistant turn before appending.
    history = ui.append_turn([], "user", "q")
    history = ui.append_turn(history, "assistant", view["answer"] or "(no answer)")
    assistant_turn = history[-1]
    assert assistant_turn["role"] == "assistant"
    assert assistant_turn["content"]                       # non-empty placeholder, not ""/None
    assert len(assistant_turn["content"]) >= 1             # satisfies API min_length=1
    # And the replayed transcript is a valid request body (non-empty content on every turn).
    body = ui.build_chat_request("next", history)
    assert all(m["content"] for m in body["history"])


@pytest.mark.parametrize("bad_step", [None, "not-a-dict", 42, ["list"]])
def test_shape_trajectory_skips_malformed_step(bad_step):
    """Regression (review M2): a trajectory with a null/non-dict element must degrade gracefully
    (like the empty/absent case) instead of raising AttributeError out of shape_response — that
    exception would escape the APIError handler and error the whole Streamlit run."""
    body = {
        "answer": "ok",
        "trajectory": [
            {"tool": "semantic_search", "args": {}, "thought": "t", "result_summary": "1 chunk",
             "ok": True},
            bad_step,
        ],
    }
    # No exception, and a safe view model: the malformed step becomes a default ("?") row.
    traj = ui.shape_trajectory(body)
    assert [s["n"] for s in traj] == [1, 2]
    assert traj[0]["tool"] == "semantic_search"
    assert traj[1]["tool"] == "?"
    assert traj[1]["ok"] is True
    # And the full shape_response path is likewise exception-free.
    v = ui.shape_response(body)
    assert len(v["trajectory"]) == 2


# ===========================================================================
# Health status line
# ===========================================================================

def test_shape_health_formats_line():
    line = ui.shape_health({"chunks_indexed": 128, "pipeline_ready": True,
                            "llm": {"backend": "claude-cli"}})
    assert "claude-cli" in line
    assert "128" in line
    assert "ready" in line


def test_shape_health_marks_unreachable_index():
    line = ui.shape_health({"chunks_indexed": -1, "pipeline_ready": False, "llm": {"backend": "x"}})
    assert "unreachable" in line
    assert "not ready" in line


def test_shape_health_none_when_absent():
    assert ui.shape_health(None) is None
    assert ui.shape_health({}) is None


# ===========================================================================
# Usage + cost shaping (#61)
# ===========================================================================

USAGE_BODY = {
    "n_calls": 3, "input_tokens": 1500, "output_tokens": 300,
    "cost_usd": 0.006, "backend": "api", "model": "claude-sonnet-4",
    "calls": [{"input_tokens": 500, "output_tokens": 100}],
}


def test_shape_usage_reads_block():
    u = ui.shape_usage({"usage": USAGE_BODY})
    assert u["present"] is True
    assert u["n_calls"] == 3
    assert u["input_tokens"] == 1500
    assert u["output_tokens"] == 300
    assert u["cost_usd"] == 0.006
    assert u["cost_str"].startswith("$0.006")


def test_shape_usage_cli_cost_labels_subscription():
    body = {"usage": {**USAGE_BODY, "backend": "cli", "cost_usd": 0.006}}
    u = ui.shape_usage(body)
    # #67: a cli turn reads as a subscription equivalent, never a plain bill.
    assert u["cost_str"] == "~$0.0060 equivalent (subscription — not billed)"


def test_shape_usage_openai_cost_is_plain_dollars():
    """#67: a metered (openai) turn shows a plain ``$Z`` — real money, no subscription caveat."""
    body = {"usage": {**USAGE_BODY, "backend": "openai", "cost_usd": 0.006}}
    u = ui.shape_usage(body)
    assert u["cost_str"] == "$0.0060"
    assert "subscription" not in u["cost_str"]


def test_shape_usage_none_cost_reads_unavailable():
    body = {"usage": {**USAGE_BODY, "cost_usd": None}}
    u = ui.shape_usage(body)
    assert "unavailable" in u["cost_str"]


def test_shape_usage_absent_block_is_not_present():
    u = ui.shape_usage({"answer": "hi"})
    assert u["present"] is False
    assert u["n_calls"] == 0


def test_shape_response_includes_usage():
    body = {**CHAT_BODY, "usage": USAGE_BODY}
    v = ui.shape_response(body)
    assert v["usage"]["present"] is True
    assert v["usage"]["n_calls"] == 3


def test_add_usage_to_total_accumulates():
    total = {"n_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "cost_known": True}
    total = ui.add_usage_to_total(total, ui.shape_usage({"usage": USAGE_BODY}))
    total = ui.add_usage_to_total(total, ui.shape_usage({"usage": USAGE_BODY}))
    assert total["n_calls"] == 6
    assert total["input_tokens"] == 3000
    assert total["cost_usd"] == pytest.approx(0.012)
    assert total["cost_known"] is True


def test_add_usage_to_total_unknown_cost_poisons_total():
    total = {"n_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "cost_known": True}
    total = ui.add_usage_to_total(total, ui.shape_usage({"usage": USAGE_BODY}))
    total = ui.add_usage_to_total(
        total, ui.shape_usage({"usage": {**USAGE_BODY, "cost_usd": None}}))
    # Once a turn is unpriceable the running cost is None (honest) — but tokens still sum.
    assert total["cost_usd"] is None
    assert total["cost_known"] is False
    assert total["input_tokens"] == 3000
    # And a later priced turn does NOT resurrect a bogus number.
    total = ui.add_usage_to_total(total, ui.shape_usage({"usage": USAGE_BODY}))
    assert total["cost_usd"] is None


def test_add_usage_to_total_absent_block_leaves_total_unchanged():
    """Regression (review Major): a turn with NO usage block (present=False — a degraded/older
    server returning usage: null) carries no data and must leave the running total UNCHANGED. It
    must NOT be treated as 'unpriceable' and permanently poison the session cost to n/a — only a
    *present* turn with a None cost should do that."""
    total = ui.add_usage_to_total({}, ui.shape_usage({"usage": USAGE_BODY}))  # one real priced turn
    priced_before = total["cost_usd"]
    assert priced_before is not None and total["cost_known"] is True
    # a data-less turn (no 'usage' key → shape_usage present=False, cost_usd=None)
    total = ui.add_usage_to_total(total, ui.shape_usage({}))
    assert total["cost_usd"] == priced_before      # unchanged, not blanked
    assert total["cost_known"] is True             # not poisoned
    # a subsequent real priced turn keeps accumulating normally
    total = ui.add_usage_to_total(total, ui.shape_usage({"usage": USAGE_BODY}))
    assert total["cost_usd"] is not None and total["cost_known"] is True


def test_shape_session_total_metered_only_shows_cost():
    """#67: a metered-only session reads a plain ``cost $X`` (real money)."""
    total = ui.add_usage_to_total({}, ui.shape_usage({"usage": USAGE_BODY}))  # api backend
    total = ui.add_usage_to_total(total, ui.shape_usage({"usage": USAGE_BODY}))
    line = ui.shape_session_total(total)
    assert "6 calls" in line
    assert "3000 in" in line
    assert "cost $0.0120" in line
    assert "subscription" not in line


def test_shape_session_total_metered_unknown_reads_unknown():
    """#67: once a metered turn is unpriced the billed cost reads 'cost unknown', never a bare 0."""
    total = ui.add_usage_to_total({}, ui.shape_usage({"usage": USAGE_BODY}))
    total = ui.add_usage_to_total(
        total, ui.shape_usage({"usage": {**USAGE_BODY, "cost_usd": None}}))
    line = ui.shape_session_total(total)
    assert "cost unknown" in line


CLI_USAGE_BODY = {**USAGE_BODY, "backend": "cli", "cost_usd": 0.02}


def test_shape_session_total_subscription_only_never_bare_cost():
    """#67 acceptance: a subscription-only (cli) session NEVER shows a bare ``cost $X`` — it reads
    as 'no per-request charge' with an equivalent, so a subscription user isn't shown a fake bill."""
    total = ui.add_usage_to_total({}, ui.shape_usage({"usage": CLI_USAGE_BODY}))
    line = ui.shape_session_total(total)
    assert "subscription — no per-request charge" in line
    assert "~$0.0200 equivalent" in line
    assert "cost $" not in line
    assert "billed" not in line


def test_shape_session_total_mixed_separates_billed_and_subscription():
    """#67: a mixed session separates real money (billed) from the cli subscription equivalent."""
    total = ui.add_usage_to_total({}, ui.shape_usage({"usage": USAGE_BODY}))       # api → billed
    total = ui.add_usage_to_total(total, ui.shape_usage({"usage": CLI_USAGE_BODY}))  # cli → sub
    line = ui.shape_session_total(total)
    assert "billed $0.0060" in line
    assert "subscription ~$0.0200 (not billed)" in line


def test_shape_session_total_no_usage_is_tokens_only():
    """#67: before any priced turn (no billed/subscription seen), show tokens only — no cost clause."""
    total = {"n_calls": 0, "input_tokens": 0, "output_tokens": 0}
    line = ui.shape_session_total(total)
    assert "0 calls" in line
    assert "cost" not in line
    assert "subscription" not in line


def test_add_usage_to_total_cli_does_not_poison_billed():
    """#67: a cli turn with a None cost is subscription-equivalent (treated as 0), so it must NOT
    poison the billed bucket — cli is never a bill."""
    total = ui.add_usage_to_total({}, ui.shape_usage({"usage": USAGE_BODY}))  # api billed 0.006
    total = ui.add_usage_to_total(
        total, ui.shape_usage({"usage": {**CLI_USAGE_BODY, "cost_usd": None}}))
    assert total["billed_usd"] == pytest.approx(0.006)
    assert total["billed_known"] is True
    assert total["had_billed"] is True and total["had_subscription"] is True
    assert total["subscription_usd"] == pytest.approx(0.0)


# ===========================================================================
# Backend selector shaping (#58)
# ===========================================================================

# The NEW (#63) /backends shape: each `models` entry is a priced dict {id, input_per_mtok,
# output_per_mtok}, and the live list can surface gpt-5.x for a present backend.
BACKENDS_BODY = {
    "active": {"backend": "cli", "model": "claude-opus-4-8"},
    "available": [
        {"backend": "api", "present": False,
         "models": [{"id": "claude-opus-4-8", "input_per_mtok": 15.0, "output_per_mtok": 75.0}]},
        {"backend": "cli", "present": True,
         "models": [{"id": "claude-opus-4-8", "input_per_mtok": 15.0, "output_per_mtok": 75.0},
                    {"id": "claude-sonnet-4-5", "input_per_mtok": 3.0, "output_per_mtok": 15.0}]},
        {"backend": "openai", "present": False,
         "models": [{"id": "gpt-4o", "input_per_mtok": 2.5, "output_per_mtok": 10.0}]},
    ],
}


def test_shape_backends_filters_present():
    b = ui.shape_backends(BACKENDS_BODY)
    assert b["present"] == ["cli"]
    cli_ids = [m["id"] for m in b["models"]["cli"]]
    assert cli_ids == ["claude-opus-4-8", "claude-sonnet-4-5"]
    # Prices are preserved on the entries (so the picker can label them).
    assert b["models"]["cli"][0]["input_per_mtok"] == 15.0
    assert b["active_backend"] == "cli"
    assert b["active_model"] == "claude-opus-4-8"


def test_shape_backends_tolerates_none():
    b = ui.shape_backends(None)
    assert b["present"] == []
    assert b["active_backend"] is None


def test_shape_backends_tolerates_old_string_shape():
    """#63 back-compat: a newer UI must still render an OLDER server's `models: [str]` response —
    each bare string is normalized to an unpriced entry {id, None, None}, never a KeyError."""
    old_body = {
        "active": {"backend": "cli", "model": "claude-opus-4-8"},
        "available": [
            {"backend": "cli", "present": True,
             "models": ["claude-opus-4-8", "claude-sonnet-4-5"]},
        ],
    }
    b = ui.shape_backends(old_body)
    entries = b["models"]["cli"]
    assert [m["id"] for m in entries] == ["claude-opus-4-8", "claude-sonnet-4-5"]
    assert all(m["input_per_mtok"] is None and m["output_per_mtok"] is None for m in entries)
    # And the label helper degrades to "price n/a" for those unpriced entries.
    assert ui.format_model_option(entries[0]) == "claude-opus-4-8 — price n/a"


def test_format_model_option_priced_and_na():
    priced = ui.format_model_option(
        {"id": "gpt-5.4-mini", "input_per_mtok": 0.25, "output_per_mtok": 2.0})
    assert priced == "gpt-5.4-mini — ~$0.25/$2 /Mtok"
    na = ui.format_model_option({"id": "some-model", "input_per_mtok": None, "output_per_mtok": None})
    assert na == "some-model — price n/a"


def test_pending_switch_differs_returns_cue():
    """#67: a selected {backend, model} that differs from the active one yields a warning cue naming
    both the pending pick and what's still running."""
    cue = ui.pending_switch(("openai", "gpt-5.4-mini"), ("cli", "claude-sonnet-4-6"))
    assert cue is not None
    assert "openai/gpt-5.4-mini" in cue
    assert "still running cli/claude-sonnet-4-6" in cue


def test_pending_switch_match_returns_none():
    """#67: when selection == active there is nothing to apply — no cue."""
    assert ui.pending_switch(("cli", "claude-opus-4-8"), ("cli", "claude-opus-4-8")) is None


def test_call_get_json_returns_none_on_failure():
    def boom(*a, **k):
        raise ConnectionError("down")
    assert ui.call_get_json(boom, "http://localhost:8000/backends") is None


def test_call_post_json_raises_apierror_on_failure():
    def boom(*a, **k):
        raise ConnectionError("refused")
    with pytest.raises(ui.APIError):
        ui.call_post_json(boom, "http://localhost:8000/config", {"backend": "api", "model": "x"})
