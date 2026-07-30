from __future__ import annotations

from collections import OrderedDict
from typing import Any


class _AutoValue:
    pass


def auto() -> _AutoValue:
    """Return a placeholder for the next generated enum value."""
    return _AutoValue()


class EnumDict(OrderedDict[str, Any]):
    """Namespace used while building enum classes."""

    def __init__(self) -> None:
        super().__init__()
        self.member_names: list[str] = []

    def __setitem__(self, key: str, value: Any) -> None:
        if key.startswith("_") or callable(value) or isinstance(value, (staticmethod, classmethod, property)):
            super().__setitem__(key, value)
            return

        if key in self.member_names:
            raise TypeError(f"attempted to reuse enum member name {key!r}")

        self.member_names.append(key)
        super().__setitem__(key, value)


def next_auto_value(last_values: list[Any]) -> int:
    if not last_values:
        return 1
    numeric_values = [value for value in last_values if isinstance(value, int)]
    if not numeric_values:
        return 1
    return max(numeric_values) + 1


def member_repr(member: Any) -> str:
    return f"<{member.__class__.__name__}.{member.name}: {member.value!r}>"


def member_str(member: Any) -> str:
    return f"{member.__class__.__name__}.{member.name}"
