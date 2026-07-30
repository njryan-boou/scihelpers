import pytest

from scihelpers import Enum, IntEnum, auto, unique


def test_enum_members_have_names_and_values():
    class Color(Enum):
        RED = 1
        GREEN = 2

    assert Color.RED.name == "RED"
    assert Color.RED.value == 1
    assert repr(Color.RED) == "<Color.RED: 1>"
    assert str(Color.RED) == "Color.RED"


def test_enum_supports_value_and_name_lookup():
    class Color(Enum):
        RED = 1
        GREEN = 2

    assert Color(1) is Color.RED
    assert Color["GREEN"] is Color.GREEN

    with pytest.raises(ValueError):
        Color(3)

    with pytest.raises(KeyError):
        Color["BLUE"]


def test_enum_iteration_and_members_skip_aliases():
    class Status(Enum):
        OK = 1
        SUCCESS = 1
        FAILED = 2

    assert list(Status) == [Status.OK, Status.FAILED]
    assert Status.SUCCESS is Status.OK
    assert Status.__members__ == {
        "OK": Status.OK,
        "SUCCESS": Status.OK,
        "FAILED": Status.FAILED,
    }


def test_enum_auto_assigns_incrementing_values():
    class Axis(Enum):
        X = auto()
        Y = auto()
        Z = auto()

    assert [member.value for member in Axis] == [1, 2, 3]


def test_int_enum_members_behave_like_ints():
    class Level(IntEnum):
        LOW = 1
        HIGH = 2

    assert Level.LOW == 1
    assert Level(2) is Level.HIGH
    assert int(Level.HIGH) == 2


def test_unique_rejects_aliases():
    with pytest.raises(ValueError, match="duplicate values"):
        @unique
        class Status(Enum):
            OK = 1
            SUCCESS = 1


def test_enum_members_cannot_be_reassigned():
    class Color(Enum):
        RED = 1

    with pytest.raises(AttributeError):
        Color.RED = 2
