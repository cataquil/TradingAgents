"""The ``claude_code`` provider: a person's own Claude plan, through Claude Code.

Every model call runs the installed, unmodified Claude Code program once
(``claude -p``). Claude Code does its own sign-in: this module never reads,
stores or forwards a Claude credential, and it withholds API keys from the
program so that a run cannot be billed to one by accident.

Claude Code gets no tools of its own. When an agent offers tools, the model
answers with the calls it wants as schema-checked JSON; the graph runs them, as
for any other provider, and the results go back in the next call.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool

from .base_client import BaseLLMClient, ProviderStopError
from .validators import validate_model

logger = logging.getLogger(__name__)

# A long report at high effort takes minutes; past this the call has hung.
CALL_TIMEOUT_SECONDS = 900
# An empty answer is asked again this many times in all before the run stops.
MAX_ATTEMPTS = 3
# What Claude Code can be asked for; other settings have no equivalent.
_UNSUPPORTED = ("temperature", "max_tokens", "max_retries")


class ClaudeCodeError(RuntimeError):
    """A call to Claude Code failed."""


class ClaudeCodeSetupError(ClaudeCodeError, ProviderStopError):
    """Claude Code is missing, not signed in to a plan, or refuses the model."""


class ClaudeCodeLimitError(ClaudeCodeError, ProviderStopError):
    """The plan's usage limit is reached."""


# --- the program --------------------------------------------------------------

def find_claude() -> str:
    """The path of the Claude Code program."""
    # npm's claude.cmd goes through cmd.exe, which mangles the JSON arguments.
    path = shutil.which("claude.exe" if sys.platform == "win32" else "claude")
    if path is None:
        raise ClaudeCodeSetupError(
            "Claude Code was not found. Install the native version from "
            "https://code.claude.com/docs/en/setup, then run `claude auth login`.")
    return path


def child_env() -> dict[str, str]:
    """This process's environment without anything that redirects Claude Code.

    An API key, a gateway address or a cloud provider's switch would take the
    call off the person's plan; the settings of a Claude Code session this runs
    inside of do not apply either. Only the choice of config folder is kept.
    """
    return {name: value for name, value in os.environ.items()
            if name.upper() == "CLAUDE_CONFIG_DIR" or not name.upper().startswith(("ANTHROPIC", "CLAUDE"))}


def plan_status() -> str:
    """The signed-in Claude plan's name, e.g. ``pro``; raises when there is none."""
    try:
        done = subprocess.run([find_claude(), "auth", "status", "--json"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env=child_env(), timeout=60,
                              stdin=subprocess.DEVNULL)
        status = json.loads(done.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        raise ClaudeCodeSetupError(f"Could not read Claude Code's sign-in ({type(exc).__name__}); "
                                   "check it with `claude auth status`.") from exc
    if not status.get("loggedIn") or status.get("authMethod") != "claude.ai":
        raise ClaudeCodeSetupError("Claude Code is not signed in to a Claude plan; run `claude auth login`.")
    return str(status.get("subscriptionType") or "Claude")


def _reset_time(limit: dict) -> str:
    try:
        return f" It resets {datetime.fromtimestamp(limit['resetsAt']):%b %d at %H:%M}."
    except (KeyError, TypeError, ValueError, OSError, OverflowError):
        return ""


def _raise_failure(result: dict, events: list[dict], returncode: int, stderr: str, model: str) -> None:
    """Raise the error that says what to do about a failed call."""
    said = str(result.get("result") or "").strip()
    kinds = {event.get("error") for event in events if isinstance(event.get("error"), str)}
    limits = [event.get("rate_limit_info") or {} for event in events if event.get("type") == "rate_limit_event"]
    rejected = next((limit for limit in limits if limit.get("status") == "rejected"), None)
    status = result.get("api_error_status")

    if rejected is not None or status == 429 or "rate_limit" in kinds:
        when = _reset_time(rejected or (limits[-1] if limits else {}))
        raise ClaudeCodeLimitError(f"Your Claude plan's usage limit is reached.{when}")
    if "authentication_failed" in kinds or status == 401 or result.get("api_error") == "no_credential":
        raise ClaudeCodeSetupError("Claude Code is not signed in to a Claude plan; run `claude auth login`.")
    if "model_not_found" in kinds:
        raise ClaudeCodeSetupError(f"Your Claude plan does not offer the model '{model}'.")
    detail = said or stderr.strip()[-500:] or "no output"
    raise ClaudeCodeError(f"Claude Code failed (exit code {returncode}): {detail}")


def run_claude(system: str, prompt: str, model: str, effort: str | None = None,
               schema: dict | None = None) -> dict:
    """One Claude Code call; its ``result`` event."""
    # Run from an empty folder, so no project's files or instructions are read.
    with tempfile.TemporaryDirectory(prefix="tradingagents-claude-", ignore_cleanup_errors=True) as folder:
        system_file = Path(folder) / "system.txt"
        system_file.write_text(system or "You are a helpful assistant.", encoding="utf-8")
        command = [find_claude(), "-p", "--output-format", "stream-json", "--verbose", "--model", model,
                   "--tools", "", "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
                   "--system-prompt-file", str(system_file)]
        if effort:
            command += ["--effort", effort]
        if schema:
            command += ["--json-schema", json.dumps(schema)]
        try:
            done = subprocess.run(command, input=prompt, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", env=child_env(), cwd=folder, timeout=CALL_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            # Not chained: the original error carries the whole command line.
            raise ClaudeCodeError(f"Claude Code did not answer within {CALL_TIMEOUT_SECONDS} seconds.") from None
        except OSError as exc:
            raise ClaudeCodeError(f"Claude Code could not be started: {exc}") from exc

    events = []
    for line in done.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    result = next((event for event in reversed(events) if event.get("type") == "result"), {})
    if done.returncode or not result or result.get("is_error"):
        _raise_failure(result, events, done.returncode, done.stderr, model)
    source = next((event.get("apiKeySource") for event in events if event.get("subtype") == "init"), None)
    if source not in (None, "none"):
        raise ClaudeCodeSetupError(f"Claude Code used an API key ({source}) instead of your plan; remove the key "
                                   "from its settings, then run `claude auth login`.")
    return result


# --- messages -----------------------------------------------------------------

_TAGS = re.compile(r"<(/?)(user|assistant|tool_result)\b", re.IGNORECASE)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(block if isinstance(block, str) else str(block.get("text", "")) for block in content)


def render(messages: Sequence[BaseMessage]) -> tuple[str, str]:
    """The system prompt and the conversation as the one text Claude Code takes.

    Fetched text (a news story, a post) must not be able to end its own block
    and pose as the user, so the tags used here are defused inside content.
    """
    system = "\n\n".join(_text(m.content) for m in messages if isinstance(m, SystemMessage))
    turns = [m for m in messages if not isinstance(m, SystemMessage)]
    if len(turns) == 1 and turns[0].type == "human":
        return system, _text(turns[0].content) or "Begin."
    parts = []
    for message in turns:
        content = _TAGS.sub(r"&lt;\1\2", _text(message.content))
        if isinstance(message, ToolMessage):
            parts.append(f'<tool_result id="{message.tool_call_id}" name="{message.name or "tool"}">\n'
                         f"{content}\n</tool_result>")
        elif isinstance(message, AIMessage):
            calls = [{"id": c["id"], "name": c["name"], "args": c["args"]} for c in message.tool_calls]
            asked = f"\nRequested tool calls: {json.dumps(calls, default=str)}" if calls else ""
            parts.append(f"<assistant>\n{content}{asked}\n</assistant>")
        else:
            parts.append(f"<user>\n{content}\n</user>")
    return system, "\n\n".join(parts) or "Begin."


def _tool_protocol(tools: list[dict]) -> str:
    return ("\n\nThe host program runs the tools for you. Set `reply` to ONE of: {\"tool_calls\": [...]} to use "
            "tools (independent calls may go together; results arrive in the next message), or {\"report\": "
            "\"...\"} with your complete answer once you need no more tools. Never invent a tool result."
            "\n\nTools:\n" + json.dumps(tools, indent=1))


def _object(properties: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


def _tool_schema(tools: list[dict]) -> dict:
    """Tool calls or a report: a reply holding neither does not fit the schema."""
    call = {"anyOf": [_object({"name": {"const": tool["name"]}, "args": tool["parameters"]}) for tool in tools]}
    return _object({"reply": {"anyOf": [
        _object({"tool_calls": {"type": "array", "minItems": 1, "items": call}}),
        _object({"report": {"type": "string", "minLength": 1}}),
    ]}})


class ClaudeCodeChat(BaseChatModel):
    """A chat model that answers each call with one run of Claude Code."""

    model: str
    effort: str | None = None

    @property
    def _llm_type(self) -> str:
        return "claude-code"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, "effort": self.effort}

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(tool)["function"] for tool in tools])

    def with_structured_output(self, schema, *, include_raw: bool = False, **kwargs):
        if include_raw:
            raise NotImplementedError("claude_code does not support include_raw")
        if isinstance(schema, dict):
            return self.bind(response_schema=schema) | RunnableLambda(lambda m: json.loads(m.content))
        return (self.bind(response_schema=schema.model_json_schema())
                | RunnableLambda(lambda m: schema.model_validate_json(m.content)))

    def _generate(self, messages, stop=None, run_manager=None, *, tools=None, response_schema=None, **kwargs):
        system, prompt = render(messages)
        schema = response_schema
        if tools:
            system, schema = system + _tool_protocol(tools), _tool_schema(tools)

        used = {"input_tokens": 0, "output_tokens": 0}
        for _ in range(MAX_ATTEMPTS):
            result = run_claude(system, prompt, self.model, self.effort, schema)
            usage = result.get("usage") or {}
            used["input_tokens"] += sum(usage.get(key) or 0 for key in (
                "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            used["output_tokens"] += usage.get("output_tokens") or 0
            content, calls = self._read(result, bool(tools), bool(response_schema))
            if content.strip() or calls:
                break
            logger.warning("Claude Code returned an empty answer; asking again.")
        else:
            raise ClaudeCodeError(f"Claude Code returned an empty answer {MAX_ATTEMPTS} times.")

        message = AIMessage(content=content, tool_calls=calls, usage_metadata={
            **used, "total_tokens": used["input_tokens"] + used["output_tokens"]})
        return ChatResult(generations=[ChatGeneration(message=message)])

    @staticmethod
    def _read(result: dict, with_tools: bool, structured: bool) -> tuple[str, list[dict]]:
        """The answer's text and tool calls; both empty when there is none."""
        if not with_tools and not structured:
            return str(result.get("result") or ""), []
        answer = result.get("structured_output")
        if not isinstance(answer, dict):
            return "", []
        if structured:
            return json.dumps(answer), []
        reply = answer.get("reply")
        if not isinstance(reply, dict):
            return "", []
        calls = [{"name": call["name"], "args": call["args"], "id": f"call_{uuid.uuid4().hex}", "type": "tool_call"}
                 for call in reply.get("tool_calls") or []]
        return str(reply.get("report") or ""), calls


class ClaudeCodeClient(BaseLLMClient):
    """Client for a Claude plan used through Claude Code."""

    provider = "claude_code"

    def get_llm(self) -> Any:
        check_no_endpoint(self.base_url)
        find_claude()  # a missing program stops the run before any work
        for name in _UNSUPPORTED:
            if self.kwargs.get(name) is not None:
                logger.warning("Claude Code does not accept %s; it is not sent.", name)
        options = {key: self.kwargs[key] for key in ("effort", "callbacks") if self.kwargs.get(key)}
        return ClaudeCodeChat(model=self.model, **options)

    def validate_model(self) -> bool:
        return validate_model(self.provider, self.model)


def check_no_endpoint(base_url: str | None) -> None:
    """Claude Code picks its own endpoint; one configured here would be ignored."""
    if base_url:
        raise ValueError("Provider 'claude_code' has no endpoint to set; "
                         "unset backend_url / TRADINGAGENTS_LLM_BACKEND_URL for it.")
