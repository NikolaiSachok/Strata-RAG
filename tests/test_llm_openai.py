"""The OpenAI-compatible backend: request shape, base-URL override, error handling, and the
opt-in-only selection rule. Mocks the `openai` SDK — no network, no key needed.
"""
import types

import pytest

import rageval.llm as llm_mod
from rageval.llm import LLMError, OpenAIBackend, get_llm, resolve_backend


# --- a tiny fake `openai` SDK -------------------------------------------------
class _Resp:
    def __init__(self, content):
        self.choices = [types.SimpleNamespace(message=types.SimpleNamespace(content=content))]


class _Completions:
    def __init__(self, sink):
        self._sink = sink

    def create(self, **kwargs):
        self._sink["kwargs"] = kwargs
        if self._sink.get("raise"):
            raise RuntimeError("upstream boom")
        reject = self._sink.get("reject")
        if reject and reject in kwargs:
            # mimic OpenAI's 400 for the wrong token-limit param (e.g. gpt-5.x rejecting max_tokens)
            raise RuntimeError(f"Unsupported parameter: '{reject}' is not supported with this model.")
        return _Resp("hello from the model")


@pytest.fixture
def fake_openai(monkeypatch):
    sink = {}

    def OpenAI(base_url=None):
        sink["base_url"] = base_url
        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=_Completions(sink)))

    monkeypatch.setattr(llm_mod, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    return sink


# --- request shape ------------------------------------------------------------
def test_openai_sends_system_then_user(fake_openai):
    out = OpenAIBackend("gpt-4o").complete("SYS", "PROMPT")
    assert out == "hello from the model"
    kw = fake_openai["kwargs"]
    assert kw["model"] == "gpt-4o"
    assert kw["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "PROMPT"},
    ]
    # modern token param is tried first and accepted by the (permissive) fake
    assert kw.get("max_completion_tokens") == 1024


def test_openai_falls_back_to_max_tokens(fake_openai):
    # a model/endpoint that rejects max_completion_tokens must transparently fall back to max_tokens
    fake_openai["reject"] = "max_completion_tokens"
    backend = OpenAIBackend("older-compat-model")
    out = backend.complete("SYS", "PROMPT")
    assert out == "hello from the model"
    assert fake_openai["kwargs"].get("max_tokens") == 1024
    assert backend._token_param == "max_tokens"  # winner is cached for later calls


def test_openai_base_url_override(fake_openai, monkeypatch):
    monkeypatch.setenv("RAGEVAL_OPENAI_BASE_URL", "http://localhost:11434/v1")
    OpenAIBackend("llama3")
    assert fake_openai["base_url"] == "http://localhost:11434/v1"


def test_openai_default_base_url_is_none(fake_openai, monkeypatch):
    monkeypatch.delenv("RAGEVAL_OPENAI_BASE_URL", raising=False)
    OpenAIBackend("gpt-4o")
    assert fake_openai["base_url"] is None


def test_openai_errors_wrapped_as_llmerror(fake_openai):
    fake_openai["raise"] = True
    with pytest.raises(LLMError):
        OpenAIBackend("gpt-4o").complete("s", "p")


def test_openai_missing_sdk_is_clear(monkeypatch):
    monkeypatch.setattr(llm_mod, "openai", None)
    with pytest.raises(LLMError):
        OpenAIBackend("gpt-4o")


# --- selection rules ----------------------------------------------------------
def test_resolve_openai_requires_key(monkeypatch):
    settings = types.SimpleNamespace(llm_backend="openai", model="gpt-4o")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMError):
        resolve_backend(settings)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert resolve_backend(settings) == "openai"


def test_openai_is_never_auto_selected(monkeypatch):
    # auto + only OPENAI_API_KEY present (no ANTHROPIC key, no `claude` CLI) must NOT pick openai —
    # it's explicit-only, because OPENAI_API_KEY is commonly set for the embeddings backend.
    settings = types.SimpleNamespace(llm_backend="auto", model="gpt-4o")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(llm_mod.shutil, "which", lambda name: None)
    with pytest.raises(LLMError):
        resolve_backend(settings)


def test_get_llm_builds_openai_backend(fake_openai, monkeypatch):
    settings = types.SimpleNamespace(llm_backend="openai", model="gpt-4o")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    backend = get_llm(settings)
    assert isinstance(backend, OpenAIBackend)
    assert backend.name == "openai"
