from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, dataclass_transform, get_type_hints, overload

from .dataclass import dataclass, field
from .dataclass_helpers import fields
from .infer_type_helpers import (
    array_dtype,
    complex_dtype,
    float_dtype,
    int_dtype,
    scalar_dtype,
    scalar_dtypes,
    to_numpy_array,
    to_numpy_scalar,
    to_numpy_value,
    value_dtype,
)

__all__ = [
    "InferType",
    "array_dtype",
    "complex_dtype",
    "float_dtype",
    "infer_dataclass",
    "int_dtype",
    "scalar_dtype",
    "scalar_dtypes",
    "to_numpy_array",
    "to_numpy_scalar",
    "to_numpy_value",
    "value_dtype",
]

_T = TypeVar("_T")


def _convert_fields(instance: Any, preserve_numpy_dtype: bool) -> None:
    for item in fields(instance):
        if not hasattr(instance, item.name):
            continue
        value = getattr(instance, item.name)
        converted = to_numpy_value(value, preserve_numpy_dtype)
        object.__setattr__(instance, item.name, converted)


@overload
def infer_dataclass(
    cls: type[_T],
    /,
    *,
    preserve_numpy_dtype: bool = False,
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
def infer_dataclass(
    cls: None = None,
    /,
    *,
    preserve_numpy_dtype: bool = False,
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
def infer_dataclass(
    cls: type[_T] | None = None,
    /,
    *,
    preserve_numpy_dtype: bool = False,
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
    """Decorate a dataclass-like model that converts field values to NumPy types.

    The class definition looks like a scihelpers dataclass: annotated fields,
    defaults, default factories, repr/equality/order options, and optional
    slots/frozen behavior. After the generated initializer runs, every field is
    passed through :func:`to_numpy_value`, so scalar values become NumPy scalars
    and list/tuple/array values become NumPy arrays with inferred exact dtypes.

    Define ``__post_convert__(self)`` on the class to run custom logic after
    dtype conversion. A normal ``__post_init__`` still runs before conversion,
    matching the dataclass initialization phase.
    """

    def decorator(target: type[_T]) -> type[_T]:
        original_post_init = getattr(target, "__post_init__", None)

        def __post_init__(self: Any) -> None:
            if original_post_init is not None:
                original_post_init(self)
            _convert_fields(self, preserve_numpy_dtype)
            post_convert = getattr(self, "__post_convert__", None)
            if post_convert is not None:
                post_convert()

        setattr(target, "__post_init__", __post_init__)
        decorated = dataclass(
            target,
            init=init,
            repr=repr,
            eq=eq,
            order=order,
            unsafe_hash=unsafe_hash,
            frozen=frozen,
            match_args=match_args,
            kw_only=kw_only,
            slots=slots,
            weakref_slot=weakref_slot,
        )
        setattr(decorated, "__scihelpers_infer_type__", True)
        return decorated

    if cls is None:
        return decorator
    return decorator(cls)


class InferType:
    """Base class that converts dataclass-like annotated fields to NumPy types.

    Subclasses are automatically decorated with :func:`infer_dataclass`, so this
    style works without an explicit decorator::

        class Sample(InferType):
            count: int
            values: list[float]

        sample = Sample(3, [1.0, 2.0])

    Keyword options can be supplied in the class header, for example
    ``class Sample(InferType, frozen=True): ...``.
    """

    def __init_subclass__(
        cls,
        *,
        preserve_numpy_dtype: bool = False,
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
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        if slots:
            raise TypeError("InferType base-class style does not support slots=True; use @infer_dataclass(slots=True) instead")
        infer_dataclass(
            cls,
            preserve_numpy_dtype=preserve_numpy_dtype,
            init=init,
            repr=repr,
            eq=eq,
            order=order,
            unsafe_hash=unsafe_hash,
            frozen=frozen,
            match_args=match_args,
            kw_only=kw_only,
            slots=slots,
            weakref_slot=weakref_slot,
        )

