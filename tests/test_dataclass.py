import pytest

from scihelpers import (
    FrozenInstanceError,
    asdict,
    astuple,
    dataclass,
    field,
    fields,
    is_dataclass,
    replace,
)


def test_dataclass_supports_positional_and_keyword_init():
    @dataclass
    class Point:
        x: int
        y: int = 0

    point = Point(1, y=2)

    assert point.x == 1
    assert point.y == 2
    assert repr(point) == "test_dataclass_supports_positional_and_keyword_init.<locals>.Point(x=1, y=2)"


def test_dataclass_supports_default_factory_and_helpers():
    @dataclass
    class Batch:
        name: str
        values: list[int] = field(default_factory=list)

    batch = Batch("run")
    batch.values.append(3)

    assert asdict(batch) == {"name": "run", "values": [3]}
    assert astuple(batch) == ("run", [3])
    assert [item.name for item in fields(batch)] == ["name", "values"]
    assert is_dataclass(batch)


def test_dataclass_supports_replace():
    @dataclass
    class Reading:
        sensor: str
        value: float

    reading = Reading("a", 1.5)

    assert replace(reading, value=2.5) == Reading("a", 2.5)


def test_dataclass_supports_ordering():
    @dataclass(order=True)
    class Sample:
        index: int
        value: float

    assert Sample(1, 3.0) < Sample(2, 1.0)


def test_dataclass_supports_frozen_instances():
    @dataclass(frozen=True)
    class FrozenPoint:
        x: int

    point = FrozenPoint(1)

    with pytest.raises(FrozenInstanceError):
        point.x = 2


def test_dataclass_supports_slots():
    @dataclass(slots=True)
    class SlottedPoint:
        x: int

    point = SlottedPoint(1)

    assert not hasattr(point, "__dict__")
    assert point.x == 1


def test_dataclass_supports_keyword_only_fields():
    @dataclass(kw_only=True)
    class Config:
        samples: int

    assert Config(samples=10).samples == 10

    with pytest.raises(TypeError):
        Config(10)


def test_dataclass_supports_post_init():
    @dataclass
    class Measurement:
        raw: int
        scaled: int = field(init=False)

        def __post_init__(self):
            self.scaled = self.raw * 10

    assert Measurement(2).scaled == 20


def test_dataclass_can_disable_repr_and_eq():
    @dataclass(repr=False, eq=False)
    class Plain:
        value: int

    first = Plain(1)
    second = Plain(1)

    assert first != second
    assert "Plain" in repr(first)
    assert "value=1" not in repr(first)


def test_dataclass_sets_match_args_for_positional_fields():
    @dataclass
    class Point:
        x: int
        y: int

    assert Point.__match_args__ == ("x", "y")


def test_fields_return_custom_field_metadata():
    @dataclass
    class Example:
        visible: int
        hidden: int = field(default=1, repr=False, compare=False)

    visible, hidden = fields(Example)

    assert visible.name == "visible"
    assert hidden.name == "hidden"
    assert hidden.default == 1
    assert not hidden.repr
    assert not hidden.compare
