"""Tool registry: a typed function-call surface for the agent loop.

Each tool is a Python coroutine annotated with a Pydantic input model.
The registry auto-generates OpenAI-style tool JSON schemas from those models
so they can be passed straight into the `tools=[...]` arg of OpenRouter /
Claude / OpenAI chat completion calls.

Usage:

    @tool(
        name="search_web",
        description="Search the open web for current information.",
        input_model=SearchWebInput,
    )
    async def search_web(args: SearchWebInput, ctx: ToolContext) -> ToolResult:
        ...

Tools receive a `ToolContext` (chat_id, user_id, etc.) so they can scope
side effects to the calling user.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Generic, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

InputT = TypeVar("InputT", bound=BaseModel)


@dataclass
class ToolContext:
    """Per-invocation context passed to every tool."""

    chat_id: str
    user_id: str | None = None
    user_message: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    """Structured tool output. `content` is what's fed back to the LLM as
    the tool message; `display` is what the UI shows in the tool-call card.
    `artifact_id` lets a tool flag that it produced a downloadable artifact.
    """

    content: str
    display: str | None = None
    artifact_id: str | None = None
    error: bool = False


@dataclass
class _RegisteredTool(Generic[InputT]):
    name: str
    description: str
    input_model: type[InputT]
    fn: Callable[[InputT, ToolContext], Awaitable[ToolResult]]
    timeout_seconds: float


class ToolRegistry:
    """In-process registry of all tools the agent can call."""

    def __init__(self) -> None:
        self._tools: dict[str, _RegisteredTool] = {}

    def register(self, registered: _RegisteredTool) -> None:
        if registered.name in self._tools:
            raise ValueError(f"Tool already registered: {registered.name}")
        self._tools[registered.name] = registered

    def get(self, name: str) -> _RegisteredTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def openai_schema(self, allowed: list[str] | None = None) -> list[dict[str, Any]]:
        """Return tool list in OpenAI/OpenRouter `tools=[...]` format."""
        tools: list[dict[str, Any]] = []
        for name, t in self._tools.items():
            if allowed is not None and name not in allowed:
                continue
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": _pydantic_to_json_schema(t.input_model),
                    },
                }
            )
        return tools

    async def invoke(
        self,
        name: str,
        raw_args: dict[str, Any] | None,
        ctx: ToolContext,
    ) -> ToolResult:
        """Validate args + run the tool with a timeout. Errors are returned
        as ToolResult(error=True) so the agent loop can show the failure
        to the model without crashing the stream."""
        registered = self.get(name)
        if registered is None:
            return ToolResult(
                content=f"Tool '{name}' is not available.",
                display=f"Unknown tool: {name}",
                error=True,
            )

        try:
            parsed = registered.input_model.model_validate(raw_args or {})
        except Exception as exc:
            logger.info("tool '%s' arg validation failed: %s", name, exc)
            return ToolResult(
                content=f"Invalid arguments for {name}: {exc}",
                display=f"Bad arguments for {name}",
                error=True,
            )

        start = time.monotonic()
        try:
            result = await asyncio.wait_for(
                registered.fn(parsed, ctx),
                timeout=registered.timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "tool '%s' timed out after %.1fs",
                name,
                registered.timeout_seconds,
            )
            return ToolResult(
                content=f"{name} did not return within {registered.timeout_seconds:.0f}s.",
                display=f"{name} timed out",
                error=True,
            )
        except Exception as exc:
            logger.exception("tool '%s' raised: %s", name, exc)
            return ToolResult(
                content=f"{name} failed: {exc}",
                display=f"{name} failed",
                error=True,
            )
        finally:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            logger.info("tool '%s' completed in %sms", name, elapsed_ms)
        return result


registry = ToolRegistry()


def tool(
    *,
    name: str,
    description: str,
    input_model: type[BaseModel],
    timeout_seconds: float = 30.0,
) -> Callable[
    [Callable[[InputT, ToolContext], Awaitable[ToolResult]]],
    Callable[[InputT, ToolContext], Awaitable[ToolResult]],
]:
    """Decorator: register an async function as a tool."""

    def decorator(
        fn: Callable[[InputT, ToolContext], Awaitable[ToolResult]],
    ) -> Callable[[InputT, ToolContext], Awaitable[ToolResult]]:
        if not inspect.iscoroutinefunction(fn):
            raise TypeError(f"Tool '{name}' must be an async function.")
        registry.register(
            _RegisteredTool(
                name=name,
                description=description,
                input_model=input_model,
                fn=fn,
                timeout_seconds=timeout_seconds,
            )
        )
        return fn

    return decorator


def _pydantic_to_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Return a JSON Schema for the model, stripped of Pydantic-specific keys
    that OpenRouter/OpenAI tool calling does not accept."""
    raw = model_cls.model_json_schema()
    # Pydantic emits `$defs` for nested models; tool callers handle these fine,
    # but `title` clutter is unnecessary.
    raw.pop("title", None)
    for prop in (raw.get("properties") or {}).values():
        if isinstance(prop, dict):
            prop.pop("title", None)
    return raw
