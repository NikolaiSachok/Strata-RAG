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


# --- list_models (#63): live provider catalog, filtered/sorted, cached, with a curated fallback ---

@pytest.fixture(autouse=True)
def _clear_model_cache():
    """list_models caches per-PROCESS; reset it around every test so cases don't leak state."""
    llm_mod._MODEL_CACHE.clear()
    yield
    llm_mod._MODEL_CACHE.clear()


class _Model:
    def __init__(self, id):
        self.id = id


def _fake_openai_models(ids, calls):
    """A fake `openai` module whose OpenAI(...).models.list() returns ._Model objects, counting
    calls so a cache test can prove the network is hit at most once."""
    def OpenAI(base_url=None):
        def _list():
            calls.append(1)
            return [_Model(i) for i in ids]
        return types.SimpleNamespace(models=types.SimpleNamespace(list=_list))
    return types.SimpleNamespace(OpenAI=OpenAI)


def test_list_models_openai_filters_and_sorts_newest_first(monkeypatch):
    calls: list = []
    ids = [
        "gpt-4o", "gpt-5.4-mini", "gpt-5", "text-embedding-3-small", "whisper-1",
        "gpt-image-1", "gpt-4o-realtime-preview", "omni-moderation-latest",
        "dall-e-3", "gpt-4o-search-preview", "davinci-002", "gpt-3.5-turbo-instruct",
        "gpt-5-codex", "tts-1",
    ]
    monkeypatch.setattr(llm_mod, "openai", _fake_openai_models(ids, calls))
    out = llm_mod.list_models("openai")
    # Non-chat ids are dropped; chat ids survive.
    assert set(out) == {"gpt-5.4-mini", "gpt-5", "gpt-4o", "davinci-002"}
    # Reverse sort groups newer families first (gpt-5.x before gpt-4.x).
    assert out.index("gpt-5.4-mini") < out.index("gpt-4o")
    assert out.index("gpt-5") < out.index("gpt-4o")


def test_list_models_excludes_video_deep_research_and_ranks_gpt_first(monkeypatch):
    # Regression: sora-* (video), *-deep-research, and *-search-api leaked in as "chat" models, and
    # the reverse-alpha sort floated them ABOVE the gpt models (buried what the user came for). They
    # must be dropped, and gpt-* must rank before the o-series.
    calls: list = []
    ids = [
        "sora-2-pro", "sora-2", "o4-mini-deep-research", "gpt-5-search-api",
        "o4-mini", "gpt-4o", "gpt-5.4-mini", "gpt-5",
    ]
    monkeypatch.setattr(llm_mod, "openai", _fake_openai_models(ids, calls))
    out = llm_mod.list_models("openai")
    assert not any(("sora" in m or "deep-research" in m or "search" in m) for m in out)
    assert set(out) == {"gpt-5.4-mini", "gpt-5", "gpt-4o", "o4-mini"}
    assert out[0].startswith("gpt-")                         # a gpt model tops the menu, not o4/sora
    assert out.index("gpt-4o") < out.index("o4-mini")        # gpt-* group ranks before o-series


def test_list_models_caches_after_first_success(monkeypatch):
    calls: list = []
    monkeypatch.setattr(llm_mod, "openai", _fake_openai_models(["gpt-5", "gpt-4o"], calls))
    first = llm_mod.list_models("openai")
    second = llm_mod.list_models("openai")
    assert first == second
    assert len(calls) == 1  # the second call is served from the per-process cache, no re-fetch


def test_list_models_falls_back_to_curated_on_error(monkeypatch):
    def OpenAI(base_url=None):
        def _list():
            raise RuntimeError("network down")
        return types.SimpleNamespace(models=types.SimpleNamespace(list=_list))

    monkeypatch.setattr(llm_mod, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    out = llm_mod.list_models("openai")
    assert out == llm_mod.CURATED_MODELS["openai"]  # curated fallback, never raises
    # A failed fetch is NOT cached, so a later SUCCESS is picked up (retry once a key/endpoint works).
    calls: list = []
    monkeypatch.setattr(llm_mod, "openai", _fake_openai_models(["gpt-5"], calls))
    out2 = llm_mod.list_models("openai")
    assert out2 == ["gpt-5"]
    assert len(calls) == 1


def test_list_models_empty_result_is_treated_as_failure(monkeypatch):
    calls: list = []
    monkeypatch.setattr(llm_mod, "openai", _fake_openai_models([], calls))
    out = llm_mod.list_models("openai")
    assert out == llm_mod.CURATED_MODELS["openai"]  # empty live list → curated fallback


def test_list_models_missing_sdk_falls_back(monkeypatch):
    monkeypatch.setattr(llm_mod, "openai", None)
    assert llm_mod.list_models("openai") == llm_mod.CURATED_MODELS["openai"]


def test_list_models_cli_returns_curated_without_a_call(monkeypatch):
    # The CLI is a subprocess backend — no SDK list. Even with the openai SDK set to something that
    # WOULD raise if touched, the cli path must return curated without calling it.
    def OpenAI(base_url=None):
        raise AssertionError("cli path must not touch the openai SDK")

    monkeypatch.setattr(llm_mod, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    assert llm_mod.list_models("cli") == llm_mod.CURATED_MODELS["cli"]


def test_list_models_anthropic_returns_ids(monkeypatch):
    def Anthropic():
        return types.SimpleNamespace(
            models=types.SimpleNamespace(
                list=lambda: [_Model("claude-opus-4-8"), _Model("claude-sonnet-4-5")]
            )
        )

    monkeypatch.setattr(llm_mod, "anthropic", types.SimpleNamespace(Anthropic=Anthropic))
    assert llm_mod.list_models("api") == ["claude-opus-4-8", "claude-sonnet-4-5"]
