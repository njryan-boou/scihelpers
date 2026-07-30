from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scihelpers import Enum, IntEnum, auto, unique


class Axis(Enum):
    X = auto()
    Y = auto()
    Z = auto()


class Quality(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3


@unique
class Unit(Enum):
    METER = "m"
    SECOND = "s"
    KELVIN = "K"


def main():
    print("Axes:", list(Axis))
    print("Axis by name:", Axis["X"])
    print("Axis by value:", Axis(2))
    print("Quality behaves like int:", Quality.HIGH, int(Quality.HIGH), Quality.HIGH > Quality.LOW)
    print("Units:", Unit.__members__)


if __name__ == "__main__":
    main()
