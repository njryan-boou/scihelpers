from __future__ import annotations

from typing import Any, Iterator, TypeVar, overload

from .enum_helpers import EnumDict, auto, member_repr, member_str, next_auto_value

__all__ = ["Enum", "IntEnum", "auto", "unique"]

_E = TypeVar("_E", bound="Enum")


class EnumMeta(type):
    """Metaclass that builds scihelpers enum classes."""

    @classmethod
    def __prepare__(metacls, name: str, bases: tuple[type[Any], ...]) -> EnumDict:
        return EnumDict()

    def __new__(
        metacls,
        cls_name: str,
        bases: tuple[type[Any], ...],
        namespace: EnumDict,
        **kwargs: Any,
    ) -> EnumMeta:
        member_names = list(getattr(namespace, "member_names", []))
        raw_members = {name: namespace[name] for name in member_names}
        for name in member_names:
            del namespace[name]

        enum_cls = super().__new__(metacls, cls_name, bases, dict(namespace), **kwargs)
        enum_cls._member_names_: list[str] = []
        enum_cls._member_map_: dict[str, Enum] = {}
        enum_cls._value2member_map_: dict[Any, Enum] = {}

        values: list[Any] = []
        for name in member_names:
            value = raw_members[name]
            if value.__class__.__name__ == "_AutoValue":
                value = next_auto_value(values)
            values.append(value)

            if value in enum_cls._value2member_map_:
                member = enum_cls._value2member_map_[value]
            else:
                member = enum_cls.__new__(enum_cls, value)
                member._name_ = name
                member._value_ = value
                enum_cls._value2member_map_[value] = member
                enum_cls._member_names_.append(name)

            enum_cls._member_map_[name] = member
            type.__setattr__(enum_cls, name, member)

        return enum_cls

    def __call__(cls: type[_E], value: Any) -> _E:
        try:
            return cls._value2member_map_[value]
        except KeyError:
            raise ValueError(f"{value!r} is not a valid {cls.__name__}") from None

    def __iter__(cls) -> Iterator[Enum]:
        for name in cls._member_names_:
            yield cls._member_map_[name]

    def __len__(cls) -> int:
        return len(cls._member_names_)

    def __contains__(cls, member: object) -> bool:
        return isinstance(member, cls)

    def __getitem__(cls: type[_E], name: str) -> _E:
        try:
            return cls._member_map_[name]
        except KeyError:
            raise KeyError(name) from None

    @property
    def __members__(cls) -> dict[str, Enum]:
        return dict(cls._member_map_)

    def __setattr__(cls, name: str, value: Any) -> None:
        if name in getattr(cls, "_member_map_", {}):
            raise AttributeError("cannot reassign enum member")
        super().__setattr__(name, value)


class Enum(metaclass=EnumMeta):
    """Base class for named constant groups.

    Members are defined by assigning names in the class body. Values may be
    looked up by calling the class, names may be looked up with subscription,
    and iterating over the class yields canonical members in definition order.
    Duplicate values become aliases, matching the built-in enum model.
    """

    _name_: str
    _value_: Any

    def __new__(cls, value: Any) -> Enum:
        obj = object.__new__(cls)
        return obj

    @property
    def name(self) -> str:
        return self._name_

    @property
    def value(self) -> Any:
        return self._value_

    def __repr__(self) -> str:
        return member_repr(self)

    def __str__(self) -> str:
        return member_str(self)

    def __reduce_ex__(self, proto: int) -> tuple[type[Enum], tuple[Any]]:
        return self.__class__, (self.value,)


class IntEnum(int, Enum):
    """Enum whose members are also integers."""

    def __new__(cls, value: Any) -> IntEnum:
        obj = int.__new__(cls, value)
        return obj


def unique(enum_cls: type[_E]) -> type[_E]:
    """Ensure an enum class has no aliases."""
    duplicates = []
    for name, member in enum_cls.__members__.items():
        if name != member.name:
            duplicates.append(f"{name} -> {member.name}")

    if duplicates:
        joined = ", ".join(duplicates)
        raise ValueError(f"duplicate values found in {enum_cls.__name__}: {joined}")
    return enum_cls
