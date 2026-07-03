"""The LLM backend — one interface, three implementations.

WHY this matters for RAG: the "G" (generation) and the eval judge both need to
call a language model. We want that call to work across situations:

  * API backend — you have an ANTHROPIC_API_KEY. Uses the official `anthropic`
    SDK over HTTPS. Costs API credits.
  * CLI backend — you have the local `claude` CLI (Claude Code) signed in with a
    Claude.ai subscription. We shell out to `claude -p --output-format json`,
    which uses your subscription and spends NO API credits.
  * OpenAI backend — any OpenAI-COMPATIBLE chat API (`openai` SDK). Point it at
    OpenAI, or via RAGEVAL_OPENAI_BASE_URL at Azure OpenAI / OpenRouter / DeepSeek /
    a Gemini compat proxy / a local Ollama or vLLM server. This exists to prove the
    engine is **provider-portable**: the agent's tool protocol is plain TEXT (the
    model emits JSON actions we parse), not vendor function-calling, so it runs on
    any capable instruction-following model.

All backends expose ONE method:

    complete(system: str, prompt: str) -> str

so generate.py and eval.py never need to know which one is active.

Backend selection (priority):
  1. RAGEVAL_LLM_BACKEND=api|cli|openai   (explicit override)
  2. ANTHROPIC_API_KEY present            → api
  3. `claude` on PATH                     → cli
  4. otherwise                            → a clear error

`openai` is **opt-in via the explicit override only** — never auto-selected, because
OPENAI_API_KEY is commonly present for the *embeddings* backend and would otherwise
hijack generation. Set RAGEVAL_MODEL to the chosen provider's model id (e.g. gpt-4o).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Protocol

from . import pricing, usage
from .config import SETTINGS, Settings

try:
    import anthropic  # only needed for the API backend
except ImportError:  # pragma: no cover - import guard
    anthropic = None

try:
    import openai  # only needed for the OpenAI-compatible backend
except ImportError:  # pragma: no cover - import guard
    openai = None


class LLMError(RuntimeError):
    """Raised for any backend/credential/transport problem so callers can catch one type."""


# ---------------------------------------------------------------------------
# Usage telemetry (#61) — record token/cost per call into the ambient accumulator.
# ---------------------------------------------------------------------------
# These run AFTER a successful completion and feed rageval.usage.record(). They are wrapped so a
# malformed/missing usage field can NEVER turn a good completion into an error: telemetry is
# best-effort decoration, and a metrics hiccup must not break the actual answer.

def _record_usage(backend: str, model: str, resp) -> None:
    """Record usage from an SDK response (Anthropic or OpenAI). The two SDKs name the token fields
    differently, so we read whichever is present. Cost is ESTIMATED from pricing.py (these
    providers return tokens but no price). Fully defensive: on any error, record zeros/None rather
    than raise."""
    try:
        u = getattr(resp, "usage", None)
        # Anthropic: input_tokens/output_tokens. OpenAI: prompt_tokens/completion_tokens.
        input_tokens = int(
            getattr(u, "input_tokens", None)
            or getattr(u, "prompt_tokens", None)
            or 0
        )
        output_tokens = int(
            getattr(u, "output_tokens", None)
            or getattr(u, "completion_tokens", None)
            or 0
        )
        cost = pricing.estimate_cost(model, input_tokens, output_tokens)
        usage.record(usage.CallUsage(
            backend=backend, model=model,
            input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost,
        ))
    except Exception:  # noqa: BLE001 — never fail a completion over telemetry
        usage.record(usage.CallUsage(backend=backend, model=model,
                                     input_tokens=0, output_tokens=0, cost_usd=None))


def _record_cli_usage(backend: str, model: str, data: dict) -> None:
    """Record usage from the parsed `claude -p --output-format json` payload. The CLI reports both a
    `usage` block AND `total_cost_usd`, so we take its cost directly (an *equivalent* figure — the
    subscription isn't per-request-billed). Input tokens sum the plain + cache-read + cache-creation
    counts so the number reflects everything the call actually consumed. Defensive throughout."""
    try:
        u = data.get("usage") or {}
        input_tokens = int(
            (u.get("input_tokens") or 0)
            + (u.get("cache_read_input_tokens") or 0)
            + (u.get("cache_creation_input_tokens") or 0)
        )
        output_tokens = int(u.get("output_tokens") or 0)
        cost = data.get("total_cost_usd")
        cost = float(cost) if cost is not None else None
        usage.record(usage.CallUsage(
            backend=backend, model=model,
            input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost,
        ))
    except Exception:  # noqa: BLE001 — never fail a completion over telemetry
        usage.record(usage.CallUsage(backend=backend, model=model,
                                     input_tokens=0, output_tokens=0, cost_usd=None))


class LLMBackend(Protocol):
    """The contract every backend satisfies. A Protocol (structural typing) lets us
    swap implementations without a shared base class — generate.py/eval.py just need
    `.complete(system, prompt) -> str` and a `.name`."""

    name: str

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str: ...


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------

def resolve_backend(settings: Settings = SETTINGS) -> str:
    """Decide which backend to use. Returns 'api' or 'cli'. Raises LLMError if no
    credential path is available — surfaced to the user with a fix-it message."""
    override = settings.llm_backend
    if override in ("api", "cli", "openai"):
        if override == "api" and not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMError("RAGEVAL_LLM_BACKEND=api but ANTHROPIC_API_KEY is not set.")
        if override == "cli" and not shutil.which("claude"):
            raise LLMError("RAGEVAL_LLM_BACKEND=cli but the `claude` CLI is not on PATH.")
        if override == "openai" and not os.environ.get("OPENAI_API_KEY"):
            raise LLMError(
                "RAGEVAL_LLM_BACKEND=openai but OPENAI_API_KEY is not set. (For a local/keyless "
                "OpenAI-compatible server, set OPENAI_API_KEY to any placeholder + RAGEVAL_OPENAI_BASE_URL.)"
            )
        return override
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "api"
    if shutil.which("claude"):
        return "cli"
    raise LLMError(
        "No LLM backend available. Either set ANTHROPIC_API_KEY, or install the "
        "`claude` CLI (Claude Code) and sign in with your Claude.ai subscription."
    )


# Curated model ids offered per backend for the runtime selector (#58). The UI shows these in a
# dropdown but ALSO allows free-text, so this list is a convenience menu, not a hard allowlist — a
# newer/renamed id the user types still works. api and cli both target Claude ids (same provider,
# different transport); openai targets GPT ids. Kept short + GENERIC (public provider names only).
CURATED_MODELS: dict[str, list[str]] = {
    "api": ["claude-opus-4-8", "claude-sonnet-4-5", "claude-haiku-4-5"],
    "cli": ["claude-opus-4-8", "claude-sonnet-4-5", "claude-haiku-4-5"],
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"],
}


def _backend_present(backend: str) -> bool:
    """Is `backend` usable on THIS host right now? Mirrors resolve_backend's credential/binary
    checks, but as a pure boolean (no raise) so /backends can filter the menu to what will actually
    work: api ⇐ ANTHROPIC_API_KEY, openai ⇐ OPENAI_API_KEY, cli ⇐ the `claude` binary on PATH."""
    if backend == "api":
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
    if backend == "openai":
        return bool(os.environ.get("OPENAI_API_KEY"))
    if backend == "cli":
        return shutil.which("claude") is not None
    return False


def available_backends(settings: Settings = SETTINGS) -> dict:
    """Describe the backend menu for the runtime selector (#58): the ACTIVE {backend, model} plus,
    for each known backend, whether it's present on this host and its curated model list. The UI
    uses `present` to show only backends that will work, and `models` to seed the model dropdown."""
    st = backend_status(settings)
    available = [
        {"backend": b, "present": _backend_present(b), "models": CURATED_MODELS.get(b, [])}
        for b in ("api", "cli", "openai")
    ]
    return {
        "active": {"backend": st["active_backend"], "model": st["model"]},
        "available": available,
    }


def backend_status(settings: Settings = SETTINGS) -> dict:
    """Diagnostics for /health and the CLI: which backend is active and what's present."""
    try:
        active: str | None = resolve_backend(settings)
    except LLMError:
        active = None
    return {
        "active_backend": active,
        "anthropic_api_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "openai_api_key": bool(os.environ.get("OPENAI_API_KEY")),
        "claude_cli": shutil.which("claude") is not None,
        "model": settings.model,
    }


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------

class ApiBackend:
    """Calls Anthropic over HTTPS with the official SDK. Needs ANTHROPIC_API_KEY."""

    name = "api"

    def __init__(self, model: str):
        if anthropic is None:
            raise LLMError("The 'anthropic' package is not installed. Run: pip install anthropic")
        # The SDK reads ANTHROPIC_API_KEY from the environment automatically.
        self.client = anthropic.Anthropic()
        self.model = model

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as e:  # noqa: BLE001 - normalise to one error type
            raise LLMError(f"Anthropic API call failed: {e}") from e
        # TELEMETRY (#61): record token usage + an estimated cost for this call. The SDK returns a
        # token count but no price, so we estimate from pricing.py. Wrapped defensively — a missing
        # usage field or a pricing hiccup must NEVER fail a completion that already succeeded.
        _record_usage(self.name, self.model, resp)
        # A response is a list of content blocks; collect the text ones.
        parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
        return "\n".join(parts).strip()


class OpenAIBackend:
    """Calls any OpenAI-COMPATIBLE chat API via the `openai` SDK. Needs OPENAI_API_KEY.

    PORTABILITY backend. Point it at OpenAI itself, or — via `RAGEVAL_OPENAI_BASE_URL` — at any
    OpenAI-compatible endpoint (Azure OpenAI, OpenRouter, DeepSeek, a Gemini compat proxy, or a
    local Ollama / vLLM server), with `RAGEVAL_MODEL` set to that provider's model id. It works on
    any capable model because the agent's tool protocol is plain TEXT (the model emits JSON actions
    we parse), not vendor-specific function-calling.

    Note the contrast with the CLI backend: there is NO agent scaffolding to strip here. A raw chat
    API carries only what we send — our system prompt + the user message — which is the clean,
    self-contained case the CLI's `--append-system-prompt` workaround exists to emulate.
    """

    name = "openai"

    def __init__(self, model: str):
        if openai is None:
            raise LLMError('The "openai" package is not installed. Run: pip install "strata-rag[openai]"')
        # The SDK reads OPENAI_API_KEY from the environment. We also honour a RAGEVAL-namespaced
        # base URL so pointing at an OpenAI-compatible endpoint is a one-variable change.
        base_url = os.environ.get("RAGEVAL_OPENAI_BASE_URL", "").strip() or None
        self.client = openai.OpenAI(base_url=base_url) if base_url else openai.OpenAI()
        self.model = model
        # Which token-limit param this model wants — discovered on the first call, then reused.
        # Newer OpenAI models (gpt-5.x, o-series) reject `max_tokens` and require
        # `max_completion_tokens`; older models and many OpenAI-compatible servers only accept
        # `max_tokens`. Neither is universal, so we adapt instead of hard-coding one.
        self._token_param: str | None = None

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        # Try the known-good param; on the very first call, try the modern one then fall back — but
        # ONLY when the error is specifically that the token param is unsupported (anything else is a
        # real failure we must not mask behind a retry).
        candidates = [self._token_param] if self._token_param else ["max_completion_tokens", "max_tokens"]
        last_err: Exception | None = None
        for pname in candidates:
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, **{pname: max_tokens}
                )
            except Exception as e:  # noqa: BLE001 - normalise to one error type
                last_err = e
                msg = str(e).lower()
                if "unsupported" in msg and ("max_tokens" in msg or "max_completion_tokens" in msg):
                    continue  # wrong token param for this model → try the other
                raise LLMError(f"OpenAI API call failed: {e}") from e
            self._token_param = pname  # remember the winner so later calls don't re-probe
            # TELEMETRY (#61): record usage + estimated cost, same defensive contract as the API
            # backend — the OpenAI SDK reports tokens but no price, so we estimate from pricing.py.
            _record_usage(self.name, self.model, resp)
            content = resp.choices[0].message.content if resp.choices else None
            return (content or "").strip()
        raise LLMError(f"OpenAI API call failed: {last_err}")


# Built-in agent tools we DENY on every call (see CliBackend for why). Denying a tool drops its
# schema from the request; an unknown/renamed name only emits a harmless stderr warning (verified),
# so this list is safe to keep broad and needs no per-version maintenance.
_CLI_DISABLED_TOOLS = (
    "Bash", "Read", "Edit", "Write", "MultiEdit", "Glob", "Grep", "WebFetch", "WebSearch",
    "Task", "Agent", "TodoWrite", "NotebookEdit", "BashOutput", "KillBash", "SlashCommand",
    "ExitPlanMode", "Skill",
)


class CliBackend:
    """Shells out to the local `claude` CLI in headless print mode. Uses the user's
    Claude.ai subscription — no API credits. Text-only.

    `claude -p --output-format json` returns a JSON object whose `result` field holds
    the model's text. We parse that out.

    FRUGAL INVOCATION. `claude -p` is a full Claude Code *agent* session, not a bare completion:
    by default each call ships the default agent system prompt, skills/hooks, every configured MCP
    server, AND all built-in tool schemas — tens of thousands of input tokens of overhead, on EVERY
    call, billed to the subscription. We strip the parts a RAG completion doesn't need:
      * `--disallowedTools …`   drop the built-in tool schemas (~14.5k tokens/call) — the big win.
      * `--strict-mcp-config`   with no `--mcp-config` → ignore all MCP servers.
      * `--setting-sources ""`  load no user/project/local settings (no skills/hooks). Small token
                                effect, but keeps corpus-irrelevant config out of the prompt.
      * `--no-session-persistence`  don't write a transcript per call to ~/.claude/projects.
      * the prompt is passed on STDIN so the variadic `--disallowedTools` can't consume it.

    CAUTION — do NOT use `--system-prompt` (replace) here. The agent's tool protocol is *text-based*
    (the model emits a JSON action naming semantic_search/query_metadata; the loop parses it). That
    behaviour relies on the default agent scaffolding, so we APPEND our system prompt. Replacing it
    (plus dropping tool schemas) made the model treat those as missing external/MCP tools and REFUSE
    to answer — tokens fell ~3.3x but the eval verdict flipped PASS→FAIL. Verified against the eval
    judge: this (append + disable-tools) config keeps PASS.
    Measured: ~32k → ~17k input tokens/call (~1.9x), answer quality preserved (eval PASS).
    """

    name = "cli"

    def __init__(self, model: str):
        self.bin = shutil.which("claude")
        if not self.bin:
            raise LLMError("`claude` CLI not found on PATH.")
        self.model = model

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        # Note: the CLI controls its own output length; max_tokens is accepted for a
        # uniform interface but not forwarded (the print mode has no such flag).
        # The prompt goes on STDIN (not a positional arg) so the variadic --disallowedTools
        # can't swallow it; see the class docstring for the frugality rationale.
        cmd = [
            self.bin, "-p",
            "--output-format", "json",
            "--model", self.model,
            "--append-system-prompt", system,   # APPEND, never --system-prompt (see class docstring)
            "--setting-sources", "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--disallowedTools", *_CLI_DISABLED_TOOLS,
        ]
        try:
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired as e:
            raise LLMError("claude CLI timed out after 600s") from e
        if proc.returncode != 0:
            raise LLMError(f"claude CLI exited {proc.returncode}: {proc.stderr[:300]}")
        data = _parse_cli_json(proc.stdout)
        if data is None:
            raise LLMError(f"could not parse claude CLI output: {proc.stdout[:300]}")
        if data.get("is_error"):
            raise LLMError(f"claude CLI reported error: {str(data.get('result', ''))[:300]}")
        # TELEMETRY (#61): the CLI json carries its OWN usage block AND a `total_cost_usd`, so —
        # unlike the API/OpenAI backends — we take the cost straight from the CLI rather than
        # estimating it. NOTE that figure is an *equivalent* cost: a Claude.ai subscription is flat
        # -rate, NOT billed per request, so `total_cost_usd` is "what this would cost on the API",
        # not an actual charge. The UI labels it as such. Defensive: any missing field → zeros/None.
        _record_cli_usage(self.name, self.model, data)
        return str(data.get("result", "")).strip()


def _parse_cli_json(stdout: str) -> dict | None:
    """The CLI usually prints one JSON object; some versions stream several lines.
    Try the whole blob first, then fall back to the last parseable `{...}` line."""
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        last = None
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    last = json.loads(line)
                except json.JSONDecodeError:
                    continue
        return last


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_llm(settings: Settings = SETTINGS) -> LLMBackend:
    """Build the active backend. Call this once and reuse the instance."""
    backend = resolve_backend(settings)
    if backend == "api":
        return ApiBackend(settings.model)
    if backend == "openai":
        return OpenAIBackend(settings.model)
    return CliBackend(settings.model)
