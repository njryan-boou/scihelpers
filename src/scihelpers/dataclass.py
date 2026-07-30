from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, dataclass_transform, get_type_hints, overload

from .dataclass_helpers import (
    MISSING,
    Field,
    FrozenInstanceError,
    asdict,
    astuple,
    fields,
    gen_eq,
    gen_frozen_setattr,
    gen_init,
    gen_order,
    gen_repr,
    is_dataclass,
    make_field,
    replace,
)

__all__ = [
    "MISSING",
    "Field",
    "FrozenInstanceError",
    "asdict",
    "astuple",
    "dataclass",
    "field",
    "fields",
    "is_dataclass",
    "replace",
]

_T = TypeVar("_T")


def field(
    *,
    default: Any = MISSING,
    default_factory: Callable[[], Any] | Any = MISSING,
    init: bool = True,
    repr: bool = True,
    compare: bool = True,
    kw_only: bool = False,
) -> Field:
    """Create field metadata for :func:`dataclass`.

    This mirrors the most commonly used parts of ``dataclasses.field``:
    defaults, factories, generated ``__init__`` inclusion, repr inclusion,
    comparison inclusion, and keyword-only fields.
    """
    return Field(
        default=default,
        default_factory=default_factory,
        init=init,
        repr=repr,
        compare=compare,
        kw_only=kw_only,
    )


@overload
def dataclass(
    cls: type[_T],
    /,
    *,
    init: bool = True,
    repr: bool = True,
    eq: bool = True,
    order: bool = False,
    unsafe_hash: bool = False,
    frozen: bool = False,
    match_args: bool = True,
    kw_only: bool = False,
    slots: bool = False,
    weakref_slot: bool = False,
) -> type[_T]: ...


@overload
def dataclass(
    cls: None = None,
    /,
    *,
    init: bool = True,
    repr: bool = True,
    eq: bool = True,
    order: bool = False,
    unsafe_hash: bool = False,
    frozen: bool = False,
    match_args: bool = True,
    kw_only: bool = False,
    slots: bool = False,
    weakref_slot: bool = False,
) -> Callable[[type[_T]], type[_T]]: ...


@dataclass_transform(field_specifiers=(field,))
def dataclass(
    cls: type[_T] | None = None,
    /,
    *,
    init: bool = True,
    repr: bool = True,
    eq: bool = True,
    order: bool = False,
    unsafe_hash: bool = False,
    frozen: bool = False,
    match_args: bool = True,
    kw_only: bool = False,
    slots: bool = False,
    weakref_slot: bool = False,
) -> type[_T] | Callable[[type[_T]], type[_T]]:
    """Decorate a class with scihelpers dataclass behavior.

    The implementation intentionally follows the standard-library dataclass
    model for common scientific helper classes: generated ``__init__``,
    ``__repr__``, equality, ordering, frozen instances, keyword-only fields,
    slots, ``__post_init__``, ``asdict``, ``astuple``, ``fields``, and
    ``replace``.
    """
    if order and not eq:
        raise ValueError("eq must be true if order is true")

    def decorator(target: type[_T]) -> type[_T]:
        annotations = get_type_hints(target)
        field_items = []
        for name, annotation in annotations.items():
            value = getattr(target, name, MISSING)
            field_items.append(make_field(name, annotation, value, kw_only))

        dataclass_fields = tuple(field_items)
        decorated = target

        if slots:
            namespace = dict(target.__dict__)
            namespace.pop("__dict__", None)
            namespace.pop("__weakref__", None)
            for item in dataclass_fields:
                namespace.pop(item.name, None)
            slot_names = tuple(item.name for item in dataclass_fields)
            if frozen:
                slot_names = slot_names + ("__scihelpers_frozen_initialized",)
            if weakref_slot:
                slot_names = slot_names + ("__weakref__",)
            namespace["__slots__"] = slot_names
            decorated = type(target.__name__, target.__bases__, namespace)
            decorated.__module__ = target.__module__
            decorated.__qualname__ = target.__qualname__
        else:
            for item in dataclass_fields:
                if isinstance(getattr(decorated, item.name, None), Field):
                    if item.default is MISSING:
                        delattr(decorated, item.name)
                    else:
                        setattr(decorated, item.name, item.default)

        setattr(decorated, "__scihelpers_dataclass__", True)
        setattr(decorated, "__scihelpers_fields__", dataclass_fields)

        if init:
            setattr(decorated, "__init__", gen_init(dataclass_fields, frozen))
        if repr:
            setattr(decorated, "__repr__", gen_repr(dataclass_fields))
        if eq:
            setattr(decorated, "__eq__", gen_eq(dataclass_fields))
        if order:
            setattr(decorated, "__lt__", gen_order("__lt__", dataclass_fields))
            setattr(decorated, "__le__", gen_order("__le__", dataclass_fields))
            setattr(decorated, "__gt__", gen_order("__gt__", dataclass_fields))
            setattr(decorated, "__ge__", gen_order("__ge__", dataclass_fields))
        if unsafe_hash:
            setattr(decorated, "__hash__", lambda self: hash(tuple(getattr(self, item.name) for item in dataclass_fields if item.compare)))
        if frozen:
            setattr(decorated, "__setattr__", gen_frozen_setattr(frozenset(item.name for item in dataclass_fields)))
        if match_args:
            setattr(decorated, "__match_args__", tuple(item.name for item in dataclass_fields if item.init and not item.kw_only))

        return decorated

    if cls is None:
        return decorator
    return decorator(cls)

