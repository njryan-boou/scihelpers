from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scihelpers import asdict, dataclass, field, replace


@dataclass(order=True)
class Particle:
    charge: int
    mass: float
    name: str = "unknown"
    notes: list[str] = field(default_factory=list, compare=False, repr=False)


def main():
    electron = Particle(-1, 9.109e-31, "electron")
    proton = Particle(1, 1.673e-27, "proton")
    updated = replace(electron, name="calibrated electron")

    electron.notes.append("measured in SI units")

    print(electron)
    print("asdict:", asdict(electron))
    print("updated:", updated)
    print("electron < proton:", electron < proton)


if __name__ == "__main__":
    main()
