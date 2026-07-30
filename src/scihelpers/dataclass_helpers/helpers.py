from __future__ import annotations

from collections.abc import Callable
from typing import Any


class _MissingType:
    def __repr__(self) -> str:
        return "MISSING"


MISSING = _MissingType()


class FrozenInstanceError(AttributeError):
    """Raised when assigning to a field on a frozen scihelpers dataclass."""


class Field:
    """Metadata describing a scihelpers dataclass field."""

    def __init__(
        self,
        *,
        default: Any = MISSING,
        default_factory: Callable[[], Any] | _MissingType = MISSING,
        init: bool = True,
        repr: bool = True,
        compare: bool = True,
        kw_only: bool = False,
    ) -> None:
        if default is not MISSING and default_factory is not MISSING:
            raise ValueError("cannot specify both default and default_factory")

        self.name = ""
        self.type: Any = MISSING
        self.default = default
        self.default_factory = default_factory
        self.init = init
        self.repr = repr
        self.compare = compare
        self.kw_only = kw_only

    @property
    def has_default(self) -> bool:
        return self.default is not MISSING or self.default_factory is not MISSING

    def default_value(self) -> Any:
        if self.default_factory is not MISSING:
            return self.default_factory()
        if self.default is not MISSING:
            return self.default
        raise TypeError(f"missing required argument: {self.name}")


def make_field(name: str, annotation: Any, value: Any, kw_only: bool) -> Field:
    if isinstance(value, Field):
        item = value
    elif value is MISSING:
        item = Field(kw_only=kw_only)
    else:
        item = Field(default=value, kw_only=kw_only)

    item.name = name
    item.type = annotation
    if kw_only:
        item.kw_only = True
    return item


def gen_init(fields: tuple[Field, ...], frozen: bool) -> Callable[..., None]:
    init_fields = tuple(item for item in fields if item.init)
    positional_fields = tuple(item for item in init_fields if not item.kw_only)

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        if len(args) > len(positional_fields):
            raise TypeError(f"expected at most {len(positional_fields)} positional arguments, got {len(args)}")

        values: dict[str, Any] = {}
        for item, value in zip(positional_fields, args):
            values[item.name] = value

        for item in init_fields:
            if item.name in values:
                if item.name in kwargs:
                    raise TypeError(f"got multiple values for argument '{item.name}'")
                continue

            if item.name in kwargs:
                values[item.name] = kwargs.pop(item.name)
            elif item.has_default:
                values[item.name] = item.default_value()
            else:
                raise TypeError(f"missing required argument: '{item.name}'")

        if kwargs:
            name = next(iter(kwargs))
            raise TypeError(f"got an unexpected keyword argument '{name}'")

        for item in fields:
            if item.init:
                value = values[item.name]
            elif item.has_default:
                value = item.default_value()
            else:
                continue

            if frozen:
                object.__setattr__(self, item.name, value)
            else:
                setattr(self, item.name, value)

        post_init = getattr(self, "__post_init__", None)
        if post_init is not None:
            post_init()

        if frozen:
            object.__setattr__(self, "__scihelpers_frozen_initialized", True)

    return __init__


def gen_repr(fields: tuple[Field, ...]) -> Callable[[Any], str]:
    repr_fields = tuple(item for item in fields if item.repr)

    def __repr__(self: Any) -> str:
        values = ", ".join(f"{item.name}={getattr(self, item.name)!r}" for item in repr_fields)
        return f"{self.__class__.__qualname__}({values})"

    return __repr__


def compare_values(self: Any, fields: tuple[Field, ...]) -> tuple[Any, ...]:
    return tuple(getattr(self, item.name) for item in fields if item.compare)


def gen_eq(fields: tuple[Field, ...]) -> Callable[[Any, Any], bool]:
    def __eq__(self: Any, other: Any) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return compare_values(self, fields) == compare_values(other, fields)

    return __eq__


def gen_order(name: str, fields: tuple[Field, ...]) -> Callable[[Any, Any], bool]:
    def method(self: Any, other: Any) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented

        left = compare_values(self, fields)
        right = compare_values(other, fields)
        if name == "__lt__":
            return left < right
        if name == "__le__":
            return left <= right
        if name == "__gt__":
            return left > right
        return left >= right

    return method


def gen_frozen_setattr(field_names: frozenset[str]) -> Callable[[Any, str, Any], None]:
    def __setattr__(self: Any, name: str, value: Any) -> None:
        if getattr(self, "__scihelpers_frozen_initialized", False) and name in field_names:
            raise FrozenInstanceError(f"cannot assign to field '{name}'")
        object.__setattr__(self, name, value)

    return __setattr__


def asdict_value(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, list):
        return [asdict_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(asdict_value(item) for item in value)
    if isinstance(value, dict):
        return {key: asdict_value(item) for key, item in value.items()}
    return value


def astuple_value(value: Any) -> Any:
    if is_dataclass(value):
        return astuple(value)
    if isinstance(value, list):
        return [astuple_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(astuple_value(item) for item in value)
    if isinstance(value, dict):
        return {key: astuple_value(item) for key, item in value.items()}
    return value


def is_dataclass(value: Any) -> bool:
    target = value if isinstance(value, type) else value.__class__
    return bool(getattr(target, "__scihelpers_dataclass__", False))


def fields(value: Any) -> tuple[Field, ...]:
    target = value if isinstance(value, type) else value.__class__
    result = getattr(target, "__scihelpers_fields__", None)
    if result is None:
        raise TypeError("must be called with a scihelpers dataclass or instance")
    return result


def asdict(value: Any) -> dict[str, Any]:
    return {item.name: asdict_value(getattr(value, item.name)) for item in fields(value)}


def astuple(value: Any) -> tuple[Any, ...]:
    return tuple(astuple_value(getattr(value, item.name)) for item in fields(value))


def replace(value: Any, **changes: Any) -> Any:
    cls = value.__class__
    init_values = {item.name: getattr(value, item.name) for item in fields(value) if item.init}
    init_values.update(changes)
    return cls(**init_values)
