from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scihelpers import InferType


class ExperimentRun(InferType, order=True):
    run_id: int
    temperatures: list[float]
    pressures: list[int]

    def __post_convert__(self):
        self.temperature_mean = float(self.temperatures.mean())
        self.pressure_max = int(self.pressures.max())


def main():
    first = ExperimentRun(1, [20.0, 21.5, 20.5], [100, 101, 99])
    second = ExperimentRun(2, [19.5, 20.0], [98, 100])

    print(first)
    print("temperature dtype:", first.temperatures.dtype)
    print("pressure dtype:", first.pressures.dtype)
    print("mean temperature:", first.temperature_mean)
    print("max pressure:", first.pressure_max)
    print("first < second:", first < second)


if __name__ == "__main__":
    main()
