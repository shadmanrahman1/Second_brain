"""Tool registry and built-in tools for the agent loop.

Importing this package registers all built-in tools as a side effect via
`builtins.py`. The exposed surface is `registry` and `tool`.
"""

from app.tools.registry import registry, tool

# Import for side-effects: builtins.py decorates functions with @tool which
# self-registers them on import.
from app.tools import builtins  # noqa: F401

__all__ = ["registry", "tool"]
