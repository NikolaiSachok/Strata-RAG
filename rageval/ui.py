"""Optional Streamlit UI **over the running API** — a thin front end so you can *see* the engine.

WHY this exists (and why it's deliberately thin):
  The engine's distinctive value is not "it answers questions" — it's the *signals* it exposes
  around each answer: which route/tools served it, the agent's step-by-step trajectory, the
  LLM-as-judge eval verdict, and the guardrail report. Those are invisible on the command line.
  This UI makes them visible and expandable.

  It is a UI *over the API*, NOT a re-implementation of RAG. It holds **no** retrieval/eval/agent
  logic. It POSTs to ``/chat`` on the running FastAPI service and renders whatever comes back.
  That separation (UI talks to API, API owns the logic) is the same shape you'd use in production.

DESIGN: the HTTP call and the response→view-model shaping are factored into **plain functions**
(below) that take/return dicts and a tiny injected ``post`` callable. They are unit-tested with a
mocked transport — NO running server, NO browser. The Streamlit glue at the bottom is then just
"call helper, render dict", and is skipped entirely unless Streamlit is installed and this module
is run as a Streamlit app.

Run it with the API already serving on :8000::

    pip install -e ".[ui]"
    uvicorn rageval.api:app             # terminal 1
    streamlit run rageval/ui.py         # terminal 2  (or: python -m streamlit run rageval/ui.py)

Point it at a non-default backend with the ``RAGEVAL_API_URL`` env var or the sidebar field.
Raise the per-request read timeout with ``RAGEVAL_UI_TIMEOUT`` (seconds) when the agentic loop
runs long — see ``chat_timeout_from_env`` below.

Run from the repo root so ``.streamlit/config.toml`` is picked up (it sets ``toolbarMode=minimal``,
which hides the dev toolbar so Cmd/Ctrl+C copies text instead of triggering "clear cache"). If you
launch from another directory, pass ``--client.toolbarMode minimal`` on the command line instead.
"""

from __future__ import annotations

import os
from typing import Any, Callable

# Default backend. Overridable via env (read at import) or the sidebar field (read per-run).
DEFAULT_API_URL = "http://localhost:8000"

# Default per-request READ timeout for /chat, in seconds. A single /chat turn is an agentic ReAct
# loop of up to MAX_TOOL_CALLS tool steps, and EACH step re-enters the loop prompt, the compose
# prompt, AND the faithfulness judge. Over the CLI LLM backend (no API key — the zero-config
# default) every one of those is a fresh `claude` subprocess, so a worst-case turn is a dozen-plus
# model calls and legitimately takes minutes. 120s was shorter than that honest envelope, so a
# slow-but-successful turn showed the user a spurious "Read timed out" while the server was still
# working. 300s covers the worst case; override via RAGEVAL_UI_TIMEOUT (e.g. lower it for the fast
# API backend, raise it for Opus over CLI).
DEFAULT_CHAT_TIMEOUT = 300.0


def api_url_from_env(environ: dict[str, str] | None = None) -> str:
    """Resolve the backend base URL from the environment, falling back to the default.

    Pure + injectable so it's testable without touching the real process environment. A trailing
    slash is stripped so callers can safely append ``/chat`` etc."""
    env = environ if environ is not None else os.environ
    return env.get("RAGEVAL_API_URL", DEFAULT_API_URL).rstrip("/")


def chat_timeout_from_env(environ: dict[str, str] | None = None) -> float:
    """Resolve the /chat read timeout (seconds) from ``RAGEVAL_UI_TIMEOUT``, else the default.

    Pure + injectable (mirrors ``api_url_from_env``) so it's testable without the real environment.
    A missing, empty, non-numeric, or non-positive value falls back to ``DEFAULT_CHAT_TIMEOUT`` —
    a bad override must never make the timeout zero/negative (which would fail every request)."""
    env = environ if environ is not None else os.environ
    raw = env.get("RAGEVAL_UI_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_CHAT_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_CHAT_TIMEOUT
    return value if value > 0 else DEFAULT_CHAT_TIMEOUT


# ---------------------------------------------------------------------------
# History handling — the multi-turn transcript the client owns and replays.
# ---------------------------------------------------------------------------
# The server is stateless: it never stores conversation state, so the UI keeps the running
# transcript and replays it on every /chat call (matching the API's ChatRequest.history contract).
# These helpers are pure list transforms so the session-state glue stays trivial and testable.


def append_turn(history: list[dict[str, str]], role: str, content: str) -> list[dict[str, str]]:
    """Return a NEW history with one ``{role, content}`` turn appended (oldest first).

    Non-mutating so Streamlit's session_state assignment stays explicit and the function is a pure,
    testable transform."""
    return [*history, {"role": role, "content": content}]


def build_chat_request(question: str, history: list[dict[str, str]]) -> dict[str, Any]:
    """Shape the POST /chat request body from the new question + prior transcript.

    Mirrors the API's ``ChatRequest`` schema ({question, history}). Kept separate from the HTTP call
    so the request-building is unit-testable on its own."""
    return {"question": question, "history": list(history)}


# ---------------------------------------------------------------------------
# The HTTP call — the ONLY place the UI talks to the network.
# ---------------------------------------------------------------------------
# `post` / `get` are injected (a callable with the `requests` signature) so tests pass a mock and
# never open a socket. In the live app we bind them to `requests.post` / `requests.get`.


class APIError(RuntimeError):
    """A backend call failed (transport error or non-2xx). Carries a human-readable message that
    the UI surfaces verbatim — the UI never needs to know *how* it failed, only what to show."""


def call_chat(
    post: Callable[..., Any],
    base_url: str,
    question: str,
    history: list[dict[str, str]],
    timeout: float = DEFAULT_CHAT_TIMEOUT,
) -> dict[str, Any]:
    """POST one turn to ``{base_url}/chat`` and return the parsed JSON body.

    ``post`` is the injected transport (``requests.post`` in the app, a mock in tests). Any
    transport failure or non-2xx response is normalised into an ``APIError`` with a readable
    message, so the render layer has a single, simple failure mode to handle. A read-timeout is
    called out specifically (with the knob to raise) because the agentic loop legitimately runs
    long over the CLI backend — a timeout usually means "too slow", not "broken"."""
    body = build_chat_request(question, history)
    try:
        resp = post(f"{base_url}/chat", json=body, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except APIError:
        raise
    except Exception as e:  # noqa: BLE001 — collapse any transport/parse error into one UI error.
        hint = ""
        if "timed out" in str(e).lower() or "timeout" in type(e).__name__.lower():
            hint = (
                f" — the agent turn exceeded {timeout:.0f}s (the server may still be working). "
                "Raise RAGEVAL_UI_TIMEOUT, or use the faster API LLM backend."
            )
        raise APIError(f"Request to {base_url}/chat failed: {e}{hint}") from e


def call_get_json(
    get: Callable[..., Any],
    url: str,
    timeout: float = 5.0,
) -> dict[str, Any] | None:
    """GET a JSON endpoint and return the parsed body, or ``None`` if it's unreachable/non-2xx.

    A best-effort GET used for optional status endpoints (``/backends``): a failure returns None so
    the UI degrades (hides the selector) instead of erroring the whole page. Shares the never-raise
    contract with ``call_health``."""
    try:
        resp = get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception:  # noqa: BLE001 — optional decoration; never break the page.
        return None


def call_post_json(
    post: Callable[..., Any],
    url: str,
    body: dict[str, Any],
    timeout: float = 30.0,
) -> dict[str, Any]:
    """POST a JSON body and return the parsed response, normalising any failure into ``APIError``.

    Used for ``/config`` (the runtime backend switch). Unlike the best-effort GETs this RAISES on
    failure, because a failed switch is something the user must see (the sidebar surfaces the
    message) — a silent no-op would leave them thinking the backend changed when it didn't."""
    try:
        resp = post(url, json=body, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:  # noqa: BLE001 — collapse any transport/HTTP error into one UI error.
        raise APIError(f"POST {url} failed: {e}") from e


def call_health(
    get: Callable[..., Any],
    base_url: str,
    timeout: float = 5.0,
) -> dict[str, Any] | None:
    """GET ``{base_url}/health`` and return the parsed body, or ``None`` if it's unreachable.

    Health is best-effort status decoration (backend + chunks_indexed), so a failure returns None
    rather than raising — the UI just omits the status line instead of erroring the whole page."""
    try:
        resp = get(f"{base_url}/health", timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception:  # noqa: BLE001 — health is optional; never let it break the page.
        return None


# ---------------------------------------------------------------------------
# Response → view-model shaping (pure). The render layer consumes these dicts.
# ---------------------------------------------------------------------------
# These translate the API's ChatResponse into small, render-ready view models. Keeping them pure
# (dict in, dict out) is what lets us unit-test "the UI surfaces the right signals" with zero
# Streamlit/browser involvement: assert on the view model, not on pixels.


def shape_eval(data: dict[str, Any]) -> dict[str, Any]:
    """View model for the eval verdict badge + per-dimension metrics.

    ``overall_pass`` drives a green/red badge; faithfulness + answer_relevance give score/severity/
    reason. Tolerant of a missing ``eval`` block (older/degraded responses) so the UI never KeyErrors."""
    ev = data.get("eval") or {}
    faith = ev.get("faithfulness") or {}
    rel = ev.get("answer_relevance") or {}
    overall = bool(ev.get("overall_pass", False))
    return {
        "overall_pass": overall,
        "badge": ("PASS — grounded & relevant" if overall else "FAIL — flagged by the judge"),
        "faithfulness": {
            "score": faith.get("score"),
            "severity": faith.get("severity", ""),
            "reason": faith.get("reason", ""),
        },
        "answer_relevance": {
            "score": rel.get("score"),
            "severity": rel.get("severity", ""),
            "reason": rel.get("reason", ""),
        },
        "findings": list(ev.get("findings") or []),
    }


def shape_routing(data: dict[str, Any]) -> dict[str, Any]:
    """View model for the routing block — *which path answered*.

    Handles BOTH shapes: /chat's agent summary ({mode, tools_used, tool_calls, hybrid}) and /ask's
    single decision ({route, executed_route, ...}). Returns a normalised, render-ready dict and
    keeps the raw block for the expandable detail view."""
    r = data.get("routing") or {}
    mode = r.get("mode") or r.get("method") or "—"
    tools_used = list(r.get("tools_used") or [])
    # /ask carries route/executed_route instead of a tools list; fold that in for a uniform display.
    if not tools_used and r.get("executed_route"):
        tools_used = [r["executed_route"]]
    return {
        "mode": mode,
        "tools_used": tools_used,
        "tool_calls": r.get("tool_calls", len(tools_used)),
        "hybrid": bool(r.get("hybrid", False)),
        "raw": r,
    }


def shape_trajectory(data: dict[str, Any]) -> list[dict[str, Any]]:
    """View model for the agent's 'show your work' timeline.

    One render-ready row per tool call — tool, args, thought, result_summary, ok — in execution
    order. Empty when the response carries no trajectory (e.g. an /ask response)."""
    steps = data.get("trajectory") or []
    out: list[dict[str, Any]] = []
    for i, s in enumerate(steps, start=1):
        # A present-but-malformed element (null or non-dict) degrades gracefully instead of
        # crashing the whole shape_response (which the APIError handler would NOT catch). Treat
        # it like the empty/absent case: a placeholder row with default fields.
        if not isinstance(s, dict):
            s = {}
        out.append(
            {
                "n": i,
                "tool": s.get("tool", "?"),
                "args": s.get("args", {}),
                "thought": s.get("thought", ""),
                "result_summary": s.get("result_summary", ""),
                "ok": bool(s.get("ok", True)),
            }
        )
    return out


def shape_guardrail(data: dict[str, Any]) -> dict[str, Any]:
    """View model for the guardrail report — which layers fired, whether the turn is safe, findings.

    Surfaces ``safe`` (the headline), the per-layer on/off map, and the input/output findings so a
    user can SEE the injection defenses ran and what (if anything) they caught."""
    g = data.get("guardrail") or {}
    layers = g.get("layers") or {}
    findings = list(g.get("input_findings") or []) + list(g.get("output_findings") or [])
    return {
        "safe": bool(g.get("safe", True)),
        "layers": layers,
        "layers_fired": [name for name, fired in layers.items() if fired],
        "input_max_severity": g.get("input_max_severity", ""),
        "output_max_severity": g.get("output_max_severity", ""),
        "findings": findings,
        "quarantined_chunks": list(g.get("quarantined_chunks") or []),
    }


def shape_response(data: dict[str, Any]) -> dict[str, Any]:
    """Shape a full ChatResponse into the complete view model the render layer consumes.

    One pure function the renderer calls once; everything below ``shape_response`` in the UI is then
    just 'read this dict and draw it', and this single function is what the tests assert against."""
    return {
        "answer": data.get("answer", ""),
        "sources": list(data.get("sources") or []),
        "routing": shape_routing(data),
        "trajectory": shape_trajectory(data),
        "eval": shape_eval(data),
        "guardrail": shape_guardrail(data),
        "usage": shape_usage(data),
    }


def _format_cost(cost: float | None, backend: str) -> str:
    """Format a cost figure for display, or a clear placeholder when it's unknown/subscription.

    The CLI backend runs on a flat-rate subscription, so its cost is an *equivalent* figure, not a
    per-request charge — we say so explicitly rather than imply a bill. A None cost (unpriced model
    on a metered backend) reads as 'cost unavailable', never a misleading '$0.00'."""
    if cost is None:
        return "cost unavailable (model not in price table)"
    if backend == "cli":
        return f"~${cost:.4f} equivalent (subscription — not billed)"
    return f"${cost:.4f}"


def shape_usage(data: dict[str, Any]) -> dict[str, Any]:
    """View model for the per-answer token/cost panel (issue #61).

    Reads the response's ``usage`` block (may be absent on a degraded/older response) into a small,
    render-ready dict: raw token/call counts (for accumulating a session total) plus a preformatted
    cost string that already accounts for the CLI-subscription vs metered distinction. Tolerant of a
    missing block so the UI never KeyErrors."""
    u = data.get("usage") or {}
    backend = u.get("backend", "")
    cost = u.get("cost_usd")
    return {
        "present": bool(u),
        "n_calls": int(u.get("n_calls", 0) or 0),
        "input_tokens": int(u.get("input_tokens", 0) or 0),
        "output_tokens": int(u.get("output_tokens", 0) or 0),
        "cost_usd": cost,
        "backend": backend,
        "model": u.get("model", ""),
        "cost_str": _format_cost(cost, backend),
    }


def add_usage_to_total(total: dict[str, Any], usage_view: dict[str, Any]) -> dict[str, Any]:
    """Fold one answer's usage into the running SESSION total (issue #61, #67), non-mutating.

    Returns a NEW total dict so the Streamlit session_state assignment stays explicit (mirrors
    ``append_turn``). Tokens and call counts always sum.

    Cost is kept in TWO buckets, routed by the turn's ``backend`` (#67), because a cli turn's
    ``cost_usd`` is a flat-rate subscription *equivalent* (no per-request charge), NOT a bill —
    mixing it into one "cost" figure would present a subscription as money owed:
      - ``billed_usd`` — real money. Only *metered* backends (``api``/``openai``) add here. The
        honest None-poisoning lives HERE: once a metered turn is unpriceable (cost None), billed
        becomes None and ``billed_known`` flips False, because a partial sum understates real spend.
      - ``subscription_usd`` — the informational cli equivalent. Only ``cli`` turns add here; a None
        cli cost is treated as 0 (it's never a bill, so it can't poison anything).
    ``had_billed`` / ``had_subscription`` record which kinds of turn were seen (so the renderer knows
    which clause to show). The legacy ``cost_usd`` / ``cost_known`` keys are kept for back-compat
    (they mirror the billed bucket), but the #67 display reads the buckets.

    A turn with NO usage block (``present`` False — e.g. an older/degraded server that returned
    ``usage: null``) carries no data to fold, so the running total is returned UNCHANGED. Only a
    *present* metered turn whose cost is None blanks the billed cost — absence of data must never be
    mistaken for "unpriceable" (a data-less turn was otherwise permanently poisoning the total)."""
    if not usage_view.get("present"):
        return dict(total)
    n_calls = total.get("n_calls", 0) + usage_view["n_calls"]
    input_tokens = total.get("input_tokens", 0) + usage_view["input_tokens"]
    output_tokens = total.get("output_tokens", 0) + usage_view["output_tokens"]

    billed_usd = total.get("billed_usd", 0.0)
    billed_known = total.get("billed_known", True)
    subscription_usd = total.get("subscription_usd", 0.0)
    had_billed = total.get("had_billed", False)
    had_subscription = total.get("had_subscription", False)

    backend = usage_view.get("backend", "")
    this_cost = usage_view["cost_usd"]
    if backend == "cli":
        # Subscription-equivalent: informational only, never a bill → a None cost is just 0.
        had_subscription = True
        subscription_usd = (subscription_usd or 0.0) + (this_cost or 0.0)
    else:
        # Metered (api/openai): real money, so keep the honest None-poisoning here.
        had_billed = True
        if not billed_known or this_cost is None:
            billed_usd, billed_known = None, False
        else:
            billed_usd = (billed_usd or 0.0) + this_cost

    return {
        "n_calls": n_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "billed_usd": billed_usd,
        "billed_known": billed_known,
        "subscription_usd": subscription_usd,
        "had_billed": had_billed,
        "had_subscription": had_subscription,
        # Back-compat: legacy keys mirror the billed bucket for any older reader (#61).
        "cost_usd": billed_usd,
        "cost_known": billed_known,
    }


def shape_session_total(total: dict[str, Any]) -> str:
    """One-line render of the running session total (tokens + cost) for the sidebar (#61, #67).

    Cost is split into BILLED (real money, api/openai) vs SUBSCRIPTION-equivalent (cli, flat-rate —
    not a bill), so a subscription-only session never reads a bare "cost $X" that looks like a charge:
      - metered only     → ``… · cost $X.XX``   (or ``cost unknown`` once a metered turn was unpriced)
      - subscription only → ``… · subscription — no per-request charge (~$Y equivalent)``
      - mixed            → ``… · billed $X.XX · subscription ~$Y (not billed)``
      - neither (no usage yet) → tokens only, no cost clause.
    Pure so the sidebar formatting is unit-tested without Streamlit."""
    prefix = (
        f"{total.get('n_calls', 0)} calls · "
        f"{total.get('input_tokens', 0)} in / {total.get('output_tokens', 0)} out tokens"
    )
    had_billed = total.get("had_billed", False)
    had_subscription = total.get("had_subscription", False)
    billed = total.get("billed_usd")
    billed_known = total.get("billed_known", True)
    sub = total.get("subscription_usd") or 0.0

    billed_str = f"${billed:.4f}" if (billed_known and billed is not None) else "unknown"
    if had_billed and had_subscription:
        return f"{prefix} · billed {billed_str} · subscription ~${sub:.4f} (not billed)"
    if had_subscription:
        return f"{prefix} · subscription — no per-request charge (~${sub:.4f} equivalent)"
    if had_billed:
        return f"{prefix} · cost {billed_str}"
    return prefix


def _normalize_model_entry(m: Any) -> dict[str, Any]:
    """Coerce one ``/backends`` model entry into the priced dict shape ``{id, input_per_mtok,
    output_per_mtok}`` (#63), tolerating BOTH the new dict shape AND the old bare-string shape.

    An older server (or a hand-rolled client) may still send ``models: ["gpt-4o", ...]``; we treat
    a plain string as an unpriced id so the selector keeps working (degrade gracefully, never
    KeyError). A malformed/None entry becomes an empty-id unpriced row rather than crashing."""
    if isinstance(m, dict):
        return {
            "id": m.get("id", ""),
            "input_per_mtok": m.get("input_per_mtok"),
            "output_per_mtok": m.get("output_per_mtok"),
        }
    if isinstance(m, str):
        return {"id": m, "input_per_mtok": None, "output_per_mtok": None}
    return {"id": "", "input_per_mtok": None, "output_per_mtok": None}


def format_model_option(m: dict[str, Any]) -> str:
    """Human label for one model dropdown option (#63): ``<id> — ~$<in>/$<out> /Mtok`` when priced,
    else ``<id> — price n/a``.

    Pure so the selectbox's ``format_func`` is unit-tested without Streamlit. The dropdown DISPLAYS
    this label but the selected VALUE stays the bare ``id`` (the label→value split keeps the price a
    pure display concern — /config only ever receives the model id)."""
    mid = m.get("id", "")
    in_p, out_p = m.get("input_per_mtok"), m.get("output_per_mtok")
    if in_p is None or out_p is None:
        return f"{mid} — price n/a"
    return f"{mid} — ~${in_p:g}/${out_p:g} /Mtok"


def shape_backends(data: dict[str, Any] | None) -> dict[str, Any]:
    """View model for the runtime backend/model selector (issue #58, #63).

    Reads ``/backends`` into: the list of PRESENT backend names (the only ones worth offering), a
    ``models`` map (backend → list of priced model dicts ``{id, input_per_mtok, output_per_mtok}``
    to seed + label the picker), and the ACTIVE {backend, model}. Tolerant of a missing/None body
    (an older server without /backends) → an empty selector the UI hides, AND of the OLD ``models:
    [str]`` shape (each string is normalized to an unpriced entry) so a newer UI still renders an
    older server's response."""
    d = data or {}
    available = d.get("available") or []
    present = [b.get("backend") for b in available if b.get("present")]
    models = {
        b.get("backend"): [_normalize_model_entry(m) for m in (b.get("models") or [])]
        for b in available
    }
    active = d.get("active") or {}
    return {
        "present": present,
        "models": models,
        "active_backend": active.get("backend"),
        "active_model": active.get("model"),
    }


def pending_switch(
    selected: tuple[str | None, str | None], active: tuple[str | None, str | None]
) -> str | None:
    """Cue string when the sidebar's SELECTED {backend, model} differs from the server's ACTIVE one
    (issue #67), or None when they match.

    The selectbox holds a *pending* choice; the server keeps serving its active backend/model until
    Apply POSTs /config. Without a signal a switch looks like it never registered (and usage/cost
    then read against the wrong backend). Pure so the 'differs → warn / matches → clear' logic is
    unit-tested; the Streamlit caption + primary-button styling around it stay untested glue."""
    if tuple(selected) == tuple(active):
        return None
    sb, sm = selected
    ab, am = active
    return (
        f"⚠ selected {sb}/{sm} — click Apply to switch "
        f"(still running {ab}/{am})"
    )


def shape_health(health: dict[str, Any] | None) -> str | None:
    """Render-ready one-line health string, or None when health is unavailable.

    Pure so the (tiny) status-line formatting is tested without a backend."""
    if not health:
        return None
    backend = (health.get("llm") or {}).get("backend") or health.get("llm") or "?"
    chunks = health.get("chunks_indexed", "?")
    ready = health.get("pipeline_ready")
    ready_str = "ready" if ready else "not ready"
    chunks_str = "unreachable" if chunks == -1 else chunks
    return f"backend: {backend} · pipeline {ready_str} · chunks_indexed: {chunks_str}"


# ---------------------------------------------------------------------------
# Streamlit render layer — thin glue, skipped unless run as a Streamlit app.
# ---------------------------------------------------------------------------
# Everything above is import-safe with NO third-party deps beyond the stdlib, so the tests import
# this module and exercise the helpers even when `streamlit`/`requests` aren't installed. The render
# code below imports them lazily inside `main()` so a plain `import rageval.ui` never requires them.


def _render_routing(st, routing: dict[str, Any]) -> None:
    tools = ", ".join(routing["tools_used"]) or "—"
    flag = " · hybrid (chained engines)" if routing["hybrid"] else ""
    st.markdown(f"**Routing** — mode: `{routing['mode']}` · tools: {tools}"
                f" · {routing['tool_calls']} call(s){flag}")
    with st.expander("Routing detail"):
        st.json(routing["raw"])


def _render_trajectory(st, trajectory: list[dict[str, Any]]) -> None:
    if not trajectory:
        return
    st.markdown("**Trajectory** — the agent's tool calls, in order (show your work):")
    for step in trajectory:
        status = "✅" if step["ok"] else "⚠️"
        with st.expander(f"{status} step {step['n']}: `{step['tool']}`"):
            if step["thought"]:
                st.markdown(f"_thought:_ {step['thought']}")
            st.markdown("_args:_")
            st.json(step["args"])
            st.markdown(f"_result:_ {step['result_summary']}")


def _render_eval(st, ev: dict[str, Any]) -> None:
    if ev["overall_pass"]:
        st.success(ev["badge"])
    else:
        st.error(ev["badge"])
    c1, c2 = st.columns(2)
    f, r = ev["faithfulness"], ev["answer_relevance"]
    c1.metric("Faithfulness", f"{f['score']}/5" if f["score"] is not None else "—", f["severity"])
    c2.metric("Answer relevance", f"{r['score']}/5" if r["score"] is not None else "—", r["severity"])
    with st.expander("Why (judge reasoning + findings)"):
        st.markdown(f"**Faithfulness:** {f['reason']}")
        st.markdown(f"**Answer relevance:** {r['reason']}")
        for item in ev["findings"]:
            st.markdown(f"- {item}")


def _render_guardrail(st, g: dict[str, Any]) -> None:
    if g["safe"]:
        st.markdown("**Guardrail** — :green[safe]")
    else:
        st.markdown("**Guardrail** — :red[NOT safe — findings below]")
    with st.expander("Guardrail detail (layers fired + findings)"):
        st.markdown("_layers:_")
        st.json(g["layers"])
        if g["findings"]:
            st.markdown("_findings:_")
            for f in g["findings"]:
                st.json(f)
        else:
            st.markdown("_no findings._")
        if g["quarantined_chunks"]:
            st.markdown(f"_quarantined chunks:_ {', '.join(g['quarantined_chunks'])}")


def _render_usage(st, u: dict[str, Any]) -> None:
    if not u["present"]:
        return
    st.markdown(
        f"**Usage** — {u['n_calls']} LLM call(s) · "
        f"{u['input_tokens']} in / {u['output_tokens']} out tokens · {u['cost_str']}"
    )
    with st.expander("Usage detail (per-call token/cost breakdown)"):
        st.markdown(f"_backend:_ `{u['backend'] or '—'}` · _model:_ `{u['model'] or '—'}`")
        st.json(u)


def _render_turn(st, view: dict[str, Any]) -> None:
    """Render one assistant turn's full view model (answer + every engine signal)."""
    st.markdown(view["answer"] or "_(no answer)_")
    st.markdown("**Sources:** " + (", ".join(view["sources"]) or "—"))
    _render_routing(st, view["routing"])
    _render_trajectory(st, view["trajectory"])
    _render_eval(st, view["eval"])
    _render_guardrail(st, view["guardrail"])
    _render_usage(st, view["usage"])


def main() -> None:  # pragma: no cover — Streamlit glue, exercised manually, not in unit tests.
    """The Streamlit entry point. Lazy-imports streamlit/requests so importing this module for its
    pure helpers never requires the ``[ui]`` extra."""
    import requests
    import streamlit as st

    st.set_page_config(page_title="Strata-RAG", page_icon=":books:", layout="centered")
    st.title("Strata-RAG — see your RAG")
    st.caption("A thin UI over the engine's `/chat` API. Ask about the bundled sample corpus; "
               "every answer carries its routing, the agent's trajectory, the eval verdict, and "
               "the guardrail report — all expandable below.")

    # --- Sidebar: configurable backend + health status line. ---
    with st.sidebar:
        st.header("Backend")
        base_url = st.text_input("API base URL", value=api_url_from_env()).rstrip("/")
        health = call_health(requests.get, base_url)
        line = shape_health(health)
        if line:
            st.success(line)
        else:
            st.warning(f"No /health from {base_url} — is `uvicorn rageval.api:app` running?")

        # --- Runtime backend + model selector (#58). Shows only backends present on the host; on
        # change POSTs /config to hot-swap the server's active LLM (documented server-global). ---
        backends_view = shape_backends(call_get_json(requests.get, f"{base_url}/backends"))
        present = backends_view["present"]
        if present:
            st.subheader("LLM backend / model")
            active_backend = backends_view["active_backend"]
            idx = present.index(active_backend) if active_backend in present else 0
            chosen_backend = st.selectbox("Backend", present, index=idx)
            models = backends_view["models"].get(chosen_backend, [])
            # Live/curated dropdown + a free-text override so a newer/renamed id still works. Each
            # option is the priced model DICT; the selectbox renders its price label via format_func
            # but the selected VALUE stays the dict (we pull its bare `id` for /config — the price is
            # display-only and must never reach the API).
            ids = [m["id"] for m in models if m.get("id")]
            if ids:
                picked = st.selectbox(
                    "Model", [m for m in models if m.get("id")],
                    index=0, format_func=format_model_option,
                )
                picked_id = picked["id"]
            else:
                picked_id = ""
            override = st.text_input("…or model override (free text)", value="")
            model = override.strip() or picked_id
            # Selected-but-not-applied cue (#67): the selectbox holds a PENDING choice; the server
            # keeps serving `active_*` until Apply. When they differ, warn and make Apply primary so
            # a switch that "looks like it never registered" is visibly a click away; else a calm ✓.
            active_pair = (backends_view["active_backend"], backends_view["active_model"])
            cue = pending_switch((chosen_backend, model), active_pair)
            if cue:
                st.caption(cue)
            else:
                st.caption("✓ active")
            apply_type = "primary" if cue else "secondary"
            if st.button("Apply backend/model", type=apply_type) and model:
                try:
                    result = call_post_json(
                        requests.post, f"{base_url}/config",
                        {"backend": chosen_backend, "model": model},
                    )
                    # Re-render so the "Active" line + the pending-switch cue read the SWITCHED
                    # server state immediately. They were read from /backends at the TOP of this run
                    # — before this click flipped the server — so without a rerun the page shows
                    # "Now serving openai" and "Active: cli" at the SAME TIME (a one-render lag that
                    # looks like the switch half-failed). The toast survives the rerun as the
                    # confirmation; the refreshed Active line + "✓ active" is the durable proof.
                    st.toast(f"Now serving: {result['backend']} · {result['model']}")
                    st.rerun()
                except APIError as e:
                    st.error(str(e))
            st.caption(f"Active: `{backends_view['active_backend']}` · "
                       f"`{backends_view['active_model']}` (server-global switch)")

        # --- Session cumulative usage total (#61). ---
        session_total: dict[str, Any] = st.session_state.setdefault(
            "usage_total", {"n_calls": 0, "input_tokens": 0, "output_tokens": 0,
                            "billed_usd": 0.0, "billed_known": True,
                            "subscription_usd": 0.0, "had_billed": False,
                            "had_subscription": False,
                            "cost_usd": 0.0, "cost_known": True})
        st.subheader("Session usage")
        st.info(shape_session_total(session_total))

        if st.button("Clear conversation"):
            st.session_state.pop("history", None)
            st.session_state.pop("turns", None)
            st.session_state.pop("usage_total", None)
            st.rerun()

    # --- Multi-turn state: the client owns the transcript and replays it each /chat call. ---
    history: list[dict[str, str]] = st.session_state.setdefault("history", [])
    turns: list[dict[str, Any]] = st.session_state.setdefault("turns", [])

    # Replay the conversation so far (user bubbles + the full signal panel per assistant turn).
    for msg in turns:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_turn(st, msg["view"])

    question = st.chat_input("Ask about the sample corpus…")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Routing, retrieving, reasoning, and evaluating…"):
                try:
                    data = call_chat(
                        requests.post, base_url, question, history,
                        timeout=chat_timeout_from_env(),
                    )
                except APIError as e:
                    st.error(str(e))
                    st.stop()
                view = shape_response(data)
                _render_turn(st, view)

        # Persist BOTH the API-facing transcript (for replay to the server) and the rich turn
        # records (for re-rendering the page). The assistant's API turn is the plain answer text.
        # Coalesce an empty/None answer to a non-empty placeholder: the replayed transcript is
        # POSTed back to /chat where ChatMessage.content has min_length=1, so persisting ""/None
        # would 422 every subsequent turn and wedge the conversation until "Clear conversation".
        new_history = append_turn(history, "user", question)
        new_history = append_turn(new_history, "assistant", view["answer"] or "(no answer)")
        st.session_state["history"] = new_history
        st.session_state["turns"] = [
            *turns,
            {"role": "user", "content": question},
            {"role": "assistant", "view": view},
        ]
        # Fold this turn's usage into the running session total (#61).
        st.session_state["usage_total"] = add_usage_to_total(
            st.session_state.get("usage_total", {}), view["usage"])
        # The session-total line in the sidebar was already rendered at the TOP of this run, BEFORE
        # this turn was folded in — so without a rerun it would lag one turn behind (the just-asked
        # question appears to not count, and a mid-conversation backend switch looks like it never
        # registered). Rerun so the sidebar re-renders with the updated total. Safe: on the rerun
        # `st.chat_input` is empty, so this block doesn't re-run (no double LLM call, no double fold).
        st.rerun()


if __name__ == "__main__":  # pragma: no cover
    main()
