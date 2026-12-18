"""How code a search runs is named and hashed in its record (design §6.3, §7.2).

A custom step or a `ds.custom` rule is recorded by ``module:qualname`` and the
SHA-256 of its source, so a rerun can tell whether it imports the same code. A
callable bound to values (a `functools.partial`'s arguments, a closure's captured
variables, a function's defaults) also records the SHA-256 of those values as
``state`` (#47, D38), so two such callables of one source get two search ids; a
bound value that is not JSON data is refused, since the id could not tell it apart.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import types
from typing import Any

import dazmodel as dm
import numpy as np

__all__ = ["Unrepresentable", "qualified", "source_hash", "state"]


class Unrepresentable(TypeError):
    """A callable is bound to a value that is not JSON data (`state`)."""


def _unwrap(obj: Any) -> Any:
    """The function a `functools.partial` wraps, however deep; the object otherwise."""
    while isinstance(obj, functools.partial):
        obj = obj.func
    return obj


def qualified(obj: Any) -> tuple[str, Any]:
    """``module:qualname`` of a function or of a callable's class, and that object.

    A `functools.partial` is named after the function it wraps; its arguments are
    its `state`.
    """
    obj = _unwrap(obj)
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


def state(obj: Any) -> str | None:
    """The SHA-256 of the values a callable is bound to, or None when it is bound to none.

    The values are a `functools.partial`'s ``args`` and ``keywords`` (and those of the
    function it wraps), a function's closure cells by name and its defaults, as JSON
    data: a NumPy value or array as its values, a callable by its name, source hash and
    own state, an object with ``to_dict()`` by its class and that dict.

    Raises
    ------
    Unrepresentable
        A bound value that is not JSON data, naming it.
    """
    doc = _state(obj, set())
    if doc is None:
        return None
    try:
        data = dm.canonical(doc)
    except dm.ValidationError as err:
        name = qualified(obj)[0]
        raise Unrepresentable(
            f"{name} is bound to values that are not JSON data ({err}), so the search id "
            "could not tell it from another such callable"
        ) from None
    return hashlib.sha256(data).hexdigest()


def _state(obj: Any, seen: set[int]) -> dict[str, Any] | None:
    if id(obj) in seen:  # a function that captures itself: named only
        return None
    seen = seen | {id(obj)}
    if isinstance(obj, functools.partial):
        return {
            "func": _state(obj.func, seen),
            "args": [_data(a, f"argument {i}", obj, seen) for i, a in enumerate(obj.args)],
            "keywords": {k: _data(v, k, obj, seen) for k, v in sorted(obj.keywords.items())},
        }
    if isinstance(obj, types.MethodType):
        return _state(obj.__func__, seen)
    if not isinstance(obj, types.FunctionType):
        return None
    out: dict[str, Any] = {}
    cells = obj.__closure__ or ()
    if cells:
        closure = {}
        for name, cell in zip(obj.__code__.co_freevars, cells, strict=True):
            try:
                value = cell.cell_contents
            except ValueError:  # a cell not yet bound
                closure[name] = {"unbound": True}
                continue
            closure[name] = _data(value, name, obj, seen)
        out["closure"] = closure
    if obj.__defaults__:
        out["defaults"] = [
            _data(v, f"default {i}", obj, seen) for i, v in enumerate(obj.__defaults__)
        ]
    if obj.__kwdefaults__:
        out["kwdefaults"] = {
            k: _data(v, k, obj, seen) for k, v in sorted(obj.__kwdefaults__.items())
        }
    return out or None


def _data(value: Any, name: str, owner: Any, seen: set[int]) -> Any:
    """A bound value as JSON data, or `Unrepresentable` naming it."""
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, np.generic):  # np.float64 is a float, np.int64 is not an int
        return _data(value.item(), name, owner, seen)
    if isinstance(value, int | float):
        return value
    if isinstance(value, np.ndarray):
        values = _data(value.ravel().tolist(), name, owner, seen)
        return {"dtype": str(value.dtype), "shape": list(value.shape), "values": values}
    if isinstance(value, list | tuple):
        return [_data(v, name, owner, seen) for v in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: _data(v, name, owner, seen) for k, v in sorted(value.items())}
    if isinstance(value, types.ModuleType):
        return {"module": value.__name__}
    if callable(value) and (
        inspect.isroutine(value) or isinstance(value, functools.partial | type)
    ):
        label, target = qualified(value)
        return {"callable": label, "sha256": source_hash(target), "state": _state(value, seen)}
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict) and not isinstance(value, type):
        return {
            "type": qualified(type(value))[0],
            "params": _data(to_dict(), name, owner, seen),
        }
    raise Unrepresentable(
        f"{qualified(owner)[0]} captures {name}, a {type(value).__module__}."
        f"{type(value).__qualname__}, which is not JSON data, so the search id could not "
        "tell it from the same code bound to another value (#47); pass the value as a "
        "parameter of a step class with to_dict(), or make it a module-level constant"
    )
