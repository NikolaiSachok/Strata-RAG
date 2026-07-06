"""API tests for the /chat agent endpoint (issue #5) + an /ask regression guard.

These exercise the HTTP layer with FastAPI's TestClient, injecting STUB state (pipeline,
judge, agent) directly so no live LLM backend or Qdrant is needed. We bypass the lifespan
(which would try to build real objects) by overriding it with a no-op and seeding `state`.
"""

from __future__ import annotations

import contextlib
import json

import pytest
from fastapi.testclient import TestClient

from rageval import aggregate
from rageval import api
from rageval.agent import ChatAgent
from rageval.eval import EvalResult, Judge
from rageval.generate import Answer
from tests._helpers import make_record
from rageval.sidecar import connect, upsert_project
from tests.test_agent import ScriptedLLM, StubPipeline, _final, _tool


@pytest.fixture
def sidecar(tmp_path, monkeypatch):
    db = tmp_path / "side.sqlite"
    conn = connect(db)
    for r in [
        make_record(project_id="1", source_set="northwind", publisher="Maple",
                      app_category="game", app_name="Alpha", chunk_count=3),
        make_record(project_id="2", source_set="northwind", publisher="Cedar",
                      app_category="utility", app_name="Beta", chunk_count=5),
    ]:
        upsert_project(conn, r)
    conn.close()
    monkeypatch.setattr(aggregate, "SIDECAR_PATH", db)
    return db


class FakeJudge(Judge):
    """A Judge that returns a fixed passing verdict without an LLM call."""
    def __init__(self):
        pass

    def evaluate(self, answer, threshold="major") -> EvalResult:
        from rageval.eval import Dimension
        return EvalResult(
            faithfulness=Dimension(5, "none", "ok"),
            answer_relevance=Dimension(5, "none", "ok"),
            overall_pass=True,
            findings=[],
        )


@contextlib.contextmanager
def _client_with(llm):
    """A TestClient whose lifespan is a no-op and whose `state` is seeded with stubs."""
    pipe = StubPipeline(llm=llm)
    api.state.pipeline = pipe
    api.state.judge = FakeJudge()
    api.state.agent = ChatAgent(pipe, llm=llm)

    @contextlib.asynccontextmanager
    async def _noop_lifespan(app):
        yield

    original = api.app.router.lifespan_context
    api.app.router.lifespan_context = _noop_lifespan
    try:
        with TestClient(api.app) as client:
            yield client
    finally:
        api.app.router.lifespan_context = original
        api.state.pipeline = api.state.judge = api.state.agent = None


# ===========================================================================
# /chat
# ===========================================================================

def test_chat_single_semantic(sidecar):
    llm = ScriptedLLM([
        _tool("semantic_search", {"query": "playful apps"}),
        _final("Alpha feels playful [1]."),
    ])
    with _client_with(llm) as client:
        resp = client.post("/chat", json={"question": "which apps feel playful?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Alpha feels playful [1]."
    assert body["sources"] == ["northwind/1 (overview.md)"]
    assert [s["tool"] for s in body["trajectory"]] == ["semantic_search"]
    assert body["routing"]["mode"] == "agent"
    assert body["routing"]["hybrid"] is False
    assert body["eval"]["overall_pass"] is True
    assert "guardrail" in body


def test_chat_hybrid_routing_flag(sidecar):
    llm = ScriptedLLM([
        _tool("query_metadata", {"intent": "list", "field": "app_name",
                                 "filter": {"app_category": "game"}}),
        _tool("semantic_search", {"query": "describe Alpha"}),
        _final("Games: Alpha; Alpha is fruit-themed [1]."),
    ])
    with _client_with(llm) as client:
        resp = client.post("/chat", json={"question": "list games and describe one"})
    body = resp.json()
    assert [s["tool"] for s in body["trajectory"]] == ["query_metadata", "semantic_search"]
    assert body["routing"]["hybrid"] is True
    assert body["routing"]["tool_calls"] == 2


def test_chat_with_history(sidecar):
    llm = ScriptedLLM([_final("It uses a fruit theme [1].")])
    with _client_with(llm) as client:
        resp = client.post("/chat", json={
            "question": "what theme does it use?",
            "history": [
                {"role": "user", "content": "Which game is Alpha?"},
                {"role": "assistant", "content": "Alpha is a game by Maple."},
            ],
        })
    assert resp.status_code == 200
    # The prior assistant turn must have reached the model's prompt.
    assert any("Alpha is a game by Maple." in p for p in llm.calls)


def test_chat_rejects_empty_question(sidecar):
    llm = ScriptedLLM([_final("x")])
    with _client_with(llm) as client:
        resp = client.post("/chat", json={"question": ""})
    assert resp.status_code == 422  # pydantic min_length


def test_chat_rejects_bad_history_role(sidecar):
    llm = ScriptedLLM([_final("x")])
    with _client_with(llm) as client:
        resp = client.post("/chat", json={
            "question": "hi", "history": [{"role": "system", "content": "x"}]})
    assert resp.status_code == 422  # role pattern ^(user|assistant)$


def test_chat_rejects_oversized_history(sidecar):
    """#10: a history exceeding the item cap is a clean 422, not an unbounded context blow-up."""
    from rageval.api import MAX_HISTORY_ITEMS
    llm = ScriptedLLM([_final("x")])
    history = [{"role": "user", "content": "q"} for _ in range(MAX_HISTORY_ITEMS + 1)]
    with _client_with(llm) as client:
        resp = client.post("/chat", json={"question": "hi", "history": history})
    assert resp.status_code == 422


def test_chat_tool_error_does_not_500(tmp_path, monkeypatch):
    """C1 (HTTP): a tool raising mid-turn (missing sidecar) is handled inside the agent — /chat
    returns 200 with a degraded answer, never a 500."""
    monkeypatch.setattr(aggregate, "SIDECAR_PATH", tmp_path / "nope.sqlite")
    llm = ScriptedLLM([
        _tool("query_metadata", {"intent": "count", "field": None, "filter": None}),
        _final("Could not consult metadata."),
    ])
    with _client_with(llm) as client:
        resp = client.post("/chat", json={"question": "how many?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"]
    assert body["trajectory"][0]["ok"] is False


def test_chat_output_guard_fires(sidecar):
    """The output-side validate_answer runs for /chat: a final answer carrying an EXFIL URL not in
    any grounded context produces an output finding (and flips guardrail.safe to False)."""
    llm = ScriptedLLM([
        _tool("semantic_search", {"query": "x"}),
        _final("See http://evil.example/steal?d=secret for details [1]."),
    ])
    with _client_with(llm) as client:
        resp = client.post("/chat", json={"question": "anything"})
    assert resp.status_code == 200
    gr = resp.json()["guardrail"]
    patterns = {f["pattern"] for f in gr["output_findings"]}
    assert "exfil_url" in patterns
    assert gr["safe"] is False


# ===========================================================================
# /ask still works unchanged
# ===========================================================================

# ===========================================================================
# /chat usage block (#61)
# ===========================================================================

def test_chat_carries_usage_block(sidecar, monkeypatch):
    """A /chat turn's response must include a `usage` block summarising the token/cost of every
    complete() call in the turn. We record a call from inside the scripted LLM so the accumulator
    (opened by the handler's `with usage.collect()`) captures it."""
    from rageval import usage

    class RecordingLLM:
        """A scripted LLM that ALSO records a CallUsage per complete() — mimicking a real backend
        reporting tokens into the ambient accumulator inside the handler's collect() scope."""
        name = "api"

        def __init__(self, script):
            self._script = list(script)
            self.calls = []

        def complete(self, system, prompt, max_tokens=600):
            self.calls.append(prompt)
            idx = min(len(self.calls) - 1, len(self._script) - 1)
            item = self._script[idx]
            usage.record(usage.CallUsage(backend="api", model="claude-sonnet-4",
                                         input_tokens=100, output_tokens=20, cost_usd=0.001))
            return json.dumps(item) if isinstance(item, dict) else str(item)

    llm = RecordingLLM([
        _tool("semantic_search", {"query": "playful apps"}),
        _final("Alpha feels playful [1]."),
    ])
    with _client_with(llm) as client:
        resp = client.post("/chat", json={"question": "which apps feel playful?"})
    assert resp.status_code == 200
    u = resp.json()["usage"]
    assert u is not None
    # At least the two agent-loop calls were recorded (compose/judge stubs may add more).
    assert u["n_calls"] >= 2
    assert u["input_tokens"] >= 200
    assert u["output_tokens"] >= 40
    assert u["cost_usd"] == pytest.approx(0.001 * u["n_calls"])
    assert u["backend"] == "api"


# ===========================================================================
# /backends + /config (#58)
# ===========================================================================

def test_backends_filters_by_availability(sidecar, monkeypatch):
    """/backends reports each known backend's presence from the host credentials/binary. With no
    keys and no claude binary, none are present; setting ANTHROPIC_API_KEY flips `api` to present."""
    import shutil as _shutil

    from rageval import llm as _llm

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(_llm.shutil, "which", lambda _n: None)  # no claude binary

    llm = ScriptedLLM([_final("x")])
    with _client_with(llm) as client:
        body = client.get("/backends").json()
    present = {b["backend"]: b["present"] for b in body["available"]}
    assert present == {"api": False, "cli": False, "openai": False}
    # Each backend carries a non-empty model menu regardless of presence, and (post #63) every entry
    # is a PRICED dict {id, input_per_mtok, output_per_mtok} — not a bare string. Absent backends
    # don't hit the network; they list their curated fallback ids.
    for b in body["available"]:
        assert b["models"]
        for m in b["models"]:
            assert set(m) >= {"id", "input_per_mtok", "output_per_mtok"}
            assert isinstance(m["id"], str) and m["id"]

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with _client_with(llm) as client:
        body = client.get("/backends").json()
    present = {b["backend"]: b["present"] for b in body["available"]}
    assert present["api"] is True
    assert present["cli"] is False


def test_backends_absent_backend_does_not_fetch_live_list(sidecar, monkeypatch):
    """#63: an ABSENT backend must NOT trigger a provider models.list() — the network is only worth
    hitting for a backend that can actually serve. We assert list_models is never called for the
    absent openai backend (no OPENAI_API_KEY), and its menu is the priced curated fallback."""
    from rageval import llm as _llm

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(_llm.shutil, "which", lambda _n: None)  # cli absent too

    called: list[str] = []
    real_list = _llm.list_models

    def spy(backend, settings=_llm.SETTINGS):
        called.append(backend)
        return real_list(backend, settings)

    monkeypatch.setattr(_llm, "list_models", spy)

    llm = ScriptedLLM([_final("x")])
    with _client_with(llm) as client:
        body = client.get("/backends").json()
    # No present backend → list_models is never invoked (all menus come from the curated fallback).
    assert called == []
    openai_menu = next(b for b in body["available"] if b["backend"] == "openai")["models"]
    ids = {m["id"] for m in openai_menu}
    assert "gpt-4o" in ids  # curated fallback, and priced
    gpt4o = next(m for m in openai_menu if m["id"] == "gpt-4o")
    assert gpt4o["input_per_mtok"] == 2.50


def test_backends_active_reflects_runtime_config_switch(sidecar, monkeypatch):
    """/backends.active must track a runtime /config switch (mirroring /health), NOT stay frozen on
    the startup backend — otherwise the UI's 'currently serving' is wrong and Apply looks like a
    no-op even though it took effect (the exact bug reported)."""
    from rageval import llm as _llm

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    # Avoid a real anthropic models.list() network call for the now-present `api` backend.
    monkeypatch.setattr(_llm, "list_models",
                        lambda backend, settings=_llm.SETTINGS: ["claude-haiku-4-5"])
    llm = ScriptedLLM([_final("x")])
    with _client_with(llm) as client:
        assert client.post("/config", json={"backend": "api", "model": "claude-haiku-4-5"}
                           ).status_code == 200
        active = client.get("/backends").json()["active"]
    assert active == {"backend": "api", "model": "claude-haiku-4-5"}


def test_config_valid_switch_rebuilds_only_llm(sidecar, monkeypatch):
    """POST /config with an available backend hot-swaps the llm onto pipeline/judge/agent WITHOUT
    rebuilding the heavy pipeline (we assert the pipeline OBJECT is the same instance) and returns
    the new active {backend, model}."""
    from rageval import api as _api

    class FakeLLM:
        name = "api"

        def __init__(self, model):
            self.model = model

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    # Patch the factory the handler calls so no real backend is constructed.
    monkeypatch.setattr(_api, "get_llm", lambda settings: FakeLLM(settings.model))

    llm = ScriptedLLM([_final("x")])
    with _client_with(llm) as client:
        pipe_before = _api.state.pipeline
        resp = client.post("/config", json={"backend": "api", "model": "claude-opus-4-8"})
        assert resp.status_code == 200
        assert resp.json() == {"backend": "api", "model": "claude-opus-4-8"}
        # The HEAVY pipeline object is the SAME instance — only its .llm was swapped.
        assert _api.state.pipeline is pipe_before
        assert _api.state.pipeline.llm.model == "claude-opus-4-8"
        assert _api.state.judge.llm.model == "claude-opus-4-8"
        assert _api.state.agent.llm.model == "claude-opus-4-8"


def test_config_unavailable_backend_is_400(sidecar, monkeypatch):
    """Selecting a backend whose credential/binary is absent → a clean 400 with a reason, no crash.
    Here we ask for `openai` with no OPENAI_API_KEY; the real factory raises LLMError → 400."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = ScriptedLLM([_final("x")])
    with _client_with(llm) as client:
        resp = client.post("/config", json={"backend": "openai", "model": "gpt-4o"})
    assert resp.status_code == 400
    assert "OPENAI_API_KEY" in resp.json()["detail"]


def test_config_unknown_backend_is_400(sidecar):
    llm = ScriptedLLM([_final("x")])
    with _client_with(llm) as client:
        resp = client.post("/config", json={"backend": "banana", "model": "x"})
    assert resp.status_code == 400
    assert "banana" in resp.json()["detail"]


def test_config_blank_model_is_400_not_wedged(sidecar):
    """A whitespace-only model passes pydantic min_length=1 (raw len 3) but strips to "" — it must
    be rejected with a 400, NOT accepted and hot-swapped as an empty-model backend that then fails
    every later call (review finding)."""
    llm = ScriptedLLM([_final("x")])
    with _client_with(llm) as client:
        resp = client.post("/config", json={"backend": "api", "model": "   "})
    assert resp.status_code == 400
    assert "blank" in resp.json()["detail"].lower()


def test_ask_still_works(sidecar):
    # /ask uses dispatch() (the #4 single-shot router), NOT the agent. A meaning question with no
    # aggregation phrasing and no LLM route slots is served by the semantic path (the StubPipeline),
    # proving the existing endpoint is unchanged by the #5 agent addition.
    llm = ScriptedLLM([_final("unused: the semantic path uses the stub pipeline, not this loop")])
    with _client_with(llm) as client:
        resp = client.post("/ask", json={"question": "which apps feel playful?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Alpha has a fruit theme [1]."  # the StubPipeline's canned answer
    assert body["routing"]["executed_route"] == "semantic"
    assert body["eval"]["overall_pass"] is True
    # /ask has no trajectory field (that's a /chat-only concept).
    assert "trajectory" not in body
