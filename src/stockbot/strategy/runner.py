"""Running Claude Code non-interactively (docs/STRATEGY.md §2).

- Only WebSearch and WebFetch exist in the session (``--tools``) and are approved
  (``--allowedTools``); anything else that would need approval is denied
  (``--permission-mode dontAsk``). No MCP servers (``--strict-mcp-config``).
- The CLI runs in an empty temporary directory, so the repository's CLAUDE.md,
  settings and hooks are not loaded, with a minimal environment.
- ``--bare`` is NOT used: bare mode ignores ``CLAUDE_CODE_OAUTH_TOKEN``.
- The prompt goes through stdin; the JSON envelope (``--output-format json``)
  gives ``result``, ``session_id`` and usage metadata.
- When the answer is not valid JSON for the stage, the same session is resumed
  once and asked to re-emit only the JSON, without searching again.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

TOOLS = "WebSearch,WebFetch"
DEFAULT_TIMEOUT_SEC = 40 * 60
DEFAULT_MAX_TURNS = 150  # safety stop; the prompts set the search budgets
ENV_PASSTHROUGH = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "NODE_OPTIONS",
                   "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY")
RETRY_INSTRUCTION = (
    "前の回答を、指定の形式のJSONだけで出し直してください。調べ直さないでください。"
    "前置きや説明文は付けないでください。形式の誤り：\n")
META_KEYS = ("num_turns", "duration_ms", "duration_api_ms", "total_cost_usd", "usage",
             "is_error", "subtype", "modelUsage")

Runner = Callable[..., Any]  # same signature as subprocess.run


@dataclass
class ClaudeCall:
    """One CLI invocation (§2)."""

    ok: bool
    text: str = ""
    session_id: Optional[str] = None
    structured: Optional[dict] = None
    meta: dict = field(default_factory=dict)
    error: str = ""


def build_command(cli: str = "claude", *, model: Optional[str] = None,
                  max_turns: int = DEFAULT_MAX_TURNS, resume: Optional[str] = None,
                  json_schema: Optional[str] = None) -> list[str]:
    """CLI arguments (§2). Flag names follow the Claude Code CLI reference."""
    cmd = [cli, "-p", "--output-format", "json",
           "--tools", TOOLS, "--allowedTools", TOOLS,
           "--disallowedTools", "mcp__*",
           "--permission-mode", "dontAsk", "--strict-mcp-config",
           "--max-turns", str(max_turns)]
    if model:
        cmd += ["--model", model]
    if resume:
        cmd += ["--resume", resume]
    if json_schema:
        cmd += ["--json-schema", json_schema]
    return cmd


def minimal_env(source: Optional[dict] = None) -> dict:
    """Environment passed to the CLI: only what it needs (§2, D-S3)."""
    src = os.environ if source is None else source
    return {k: src[k] for k in ENV_PASSTHROUGH if k in src}


def run_claude(prompt: str, *, cli: str = "claude", model: Optional[str] = None,
               timeout_sec: int = DEFAULT_TIMEOUT_SEC, max_turns: int = DEFAULT_MAX_TURNS,
               resume: Optional[str] = None, json_schema: Optional[str] = None,
               runner: Optional[Runner] = None, workdir: Optional[str] = None,
               env: Optional[dict] = None) -> ClaudeCall:
    """Run ``claude -p`` once and parse the JSON envelope (§2)."""
    run = runner or subprocess.run
    cmd = build_command(cli, model=model, max_turns=max_turns, resume=resume,
                        json_schema=json_schema)
    started = time.monotonic()
    tmp = None
    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="strategy-claude-")
        workdir = tmp.name
    # Lone surrogates (possible after json round trips) cannot be encoded to UTF-8.
    safe_prompt = prompt.encode("utf-8", "replace").decode("utf-8")
    try:
        proc = run(cmd, input=safe_prompt, capture_output=True, text=True,
                   timeout=timeout_sec, cwd=workdir,
                   env=minimal_env() if env is None else env)
    except subprocess.TimeoutExpired:
        return ClaudeCall(ok=False, error=f"時間切れ（{timeout_sec // 60}分）",
                          meta={"elapsed_sec": round(time.monotonic() - started, 1)})
    except OSError as e:  # CLI not installed
        return ClaudeCall(ok=False, error=f"CLI を起動できない: {e}")
    finally:
        if tmp is not None:
            tmp.cleanup()
    elapsed = round(time.monotonic() - started, 1)
    stdout = getattr(proc, "stdout", "") or ""
    stderr = getattr(proc, "stderr", "") or ""
    code = int(getattr(proc, "returncode", 1))
    try:
        env_json = json.loads(stdout)
    except ValueError:
        tail = (stderr or stdout).strip()[-500:]
        return ClaudeCall(ok=False, error=f"CLI の出力が JSON でない（終了コード {code}）: {tail}",
                          meta={"elapsed_sec": elapsed, "returncode": code})
    if not isinstance(env_json, dict):
        return ClaudeCall(ok=False, error="CLI の出力の形が違う",
                          meta={"elapsed_sec": elapsed, "returncode": code})
    meta = {k: env_json[k] for k in META_KEYS if k in env_json}
    meta.update({"elapsed_sec": elapsed, "returncode": code})
    text = str(env_json.get("result") or "")
    structured = env_json.get("structured_output")
    is_error = bool(env_json.get("is_error")) or code != 0
    return ClaudeCall(ok=not is_error, text=text, session_id=env_json.get("session_id"),
                      structured=structured if isinstance(structured, dict) else None,
                      meta=meta, error=(text[-500:] if is_error else ""))


def extract_json(text: str, last: bool = False) -> Optional[dict]:
    """First (or last) JSON object in a model answer (§2).

    Accepts a bare object, a fenced ```json block, or an object surrounded by text.
    """
    if not text:
        return None
    s = text.strip()
    if not last:
        try:
            v = json.loads(s)
            if isinstance(v, dict):
                return v
        except ValueError:
            pass
    decoder = json.JSONDecoder()
    positions = [i for i, ch in enumerate(text) if ch == "{"]
    if last:
        positions.reverse()
    for i in positions:
        try:
            v, _end = decoder.raw_decode(text, i)
        except ValueError:
            continue
        if isinstance(v, dict):
            return v
    return None


@dataclass
class StageOutcome:
    """Result of one stage after the optional re-emit (§2, §4)."""

    data: Optional[dict]
    errors: list[str]
    calls: list[ClaudeCall]
    retried: bool = False

    @property
    def ok(self) -> bool:
        return self.data is not None and not self.errors

    def meta(self) -> dict:
        return {"ok": self.ok, "retried": self.retried, "errors": self.errors[:30],
                "calls": [dict(c.meta, ok=c.ok, error=c.error) for c in self.calls]}


def call_stage(prompt: str, validate: Callable[[Optional[dict]], list[str]], *,
               call: Callable[..., ClaudeCall] = run_claude, **kwargs: Any) -> StageOutcome:
    """Run a stage, validate, and re-emit once in the same session if needed (§2).

    The first call and the re-emit share one working directory, so ``--resume``
    finds the session even on CLI versions that search only the current project.
    """
    if call is run_claude and "workdir" not in kwargs:
        with tempfile.TemporaryDirectory(prefix="strategy-stage-") as wd:
            return call_stage(prompt, validate, call=call, workdir=wd, **kwargs)
    first = call(prompt, **kwargs)
    calls = [first]
    if not first.ok:
        return StageOutcome(None, [first.error or "Claude の実行に失敗"], calls)
    data = first.structured or extract_json(first.text)
    errors = validate(data) if data is not None else ["JSONとして読めない"]
    if not errors or not first.session_id:
        return StageOutcome(data, errors, calls)
    msg = RETRY_INSTRUCTION + "\n".join(f"- {e}" for e in errors[:10])
    retry_kwargs = dict(kwargs)
    retry_kwargs["resume"] = first.session_id
    second = call(msg, **retry_kwargs)
    calls.append(second)
    if second.ok:
        data2 = second.structured or extract_json(second.text)
        errors2 = validate(data2) if data2 is not None else ["JSONとして読めない"]
        if data2 is not None and len(errors2) <= len(errors):
            return StageOutcome(data2, errors2, calls, retried=True)
    return StageOutcome(data, errors, calls, retried=True)
