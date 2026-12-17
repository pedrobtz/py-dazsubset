"""How code a search runs is named and hashed in its record (design §6.3, §7.2).

A custom step or a `ds.custom` rule is recorded by ``module:qualname`` and the
SHA-256 of its source, so a rerun can tell whether it imports the same code.
"""

from __future__ import annotations

import hashlib
import inspect
from typing import Any

__all__ = ["qualified", "source_hash"]


def qualified(obj: Any) -> tuple[str, Any]:
    """``module:qualname`` of a function or of a callable's class, and that object."""
    target = obj if inspect.isroutine(obj) else type(obj)
    module = getattr(target, "__module__", None) or "?"
    qualname = getattr(target, "__qualname__", None) or getattr(target, "__name__", "?")
    return f"{module}:{qualname}", target


def source_hash(target: Any) -> str | None:
    """The SHA-256 of `inspect.getsource(target)`, or None where there is no source."""
    try:
        source = inspect.getsource(target)
    except (OSError, TypeError):
        return None
    return hashlib.sha256(source.encode("utf-8")).hexdigest()
