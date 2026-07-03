"""CliBackend builds a FRUGAL `claude -p` invocation.

`claude -p` is a full agent session, not a bare completion — by default every call ships the
default system prompt, CLAUDE.md, skills/hooks, all MCP servers, and every tool schema (tens of
thousands of tokens, billed to the subscription). These tests pin the flags that strip that
overhead, so a refactor can't silently reintroduce the fat invocation.
"""
import json

import pytest

import rageval.llm as llm_mod
from rageval.llm import CliBackend, LLMError, _CLI_DISABLED_TOOLS


class _FakeProc:
    def __init__(self, stdout, returncode=0, stderr=""):
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr


@pytest.fixture
def captured_cli(monkeypatch):
    """Stub `claude` on PATH and capture the argv + stdin of the one subprocess call."""
    seen = {}

    def fake_run(cmd, input=None, capture_output=None, text=None, timeout=None):
        seen["cmd"] = cmd
        seen["input"] = input
        return _FakeProc(json.dumps({"result": "hi", "is_error": False}))

    monkeypatch.setattr(llm_mod.shutil, "which", lambda name: "/usr/bin/claude")
    monkeypatch.setattr(llm_mod.subprocess, "run", fake_run)
    return seen


def test_cli_lean_invocation(captured_cli):
    out = CliBackend("claude-sonnet-4-6").complete("SYSTEM_PROMPT", "USER_PROMPT")
    assert out == "hi"
    cmd = captured_cli["cmd"]

    # Prompt travels on STDIN, never as a positional arg (so variadic --disallowedTools can't eat it).
    assert captured_cli["input"] == "USER_PROMPT"
    assert "USER_PROMPT" not in cmd

    # APPEND our system prompt — must NOT replace the default agent scaffolding via --system-prompt
    # (replacing it breaks the agent's text tool-protocol; verified against the eval judge).
    assert "--append-system-prompt" in cmd
    assert "--system-prompt" not in cmd  # the bare replace flag, distinct from --append-system-prompt
    assert cmd[cmd.index("--append-system-prompt") + 1] == "SYSTEM_PROMPT"

    # No CLAUDE.md / skills / hooks, no MCP servers, no transcript on disk.
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert "--strict-mcp-config" in cmd
    assert "--no-session-persistence" in cmd

    # Drop the built-in tool schemas (a completion uses no tools).
    assert "--disallowedTools" in cmd
    for tool in ("Bash", "Read", "Task"):
        assert tool in cmd
    assert set(_CLI_DISABLED_TOOLS).issubset(set(cmd))


def test_cli_reports_backend_error(captured_cli, monkeypatch):
    def erroring_run(cmd, input=None, capture_output=None, text=None, timeout=None):
        return _FakeProc(json.dumps({"result": "boom", "is_error": True}))

    monkeypatch.setattr(llm_mod.subprocess, "run", erroring_run)
    with pytest.raises(LLMError):
        CliBackend("claude-sonnet-4-6").complete("s", "p")
