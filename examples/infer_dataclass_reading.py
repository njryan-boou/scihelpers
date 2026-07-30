from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scihelpers import infer_dataclass


@infer_dataclass
class SensorReading:
    sensor_id: int
    samples: list[float]
    label: str = "calibration"

    def __post_convert__(self):
        self.mean = float(self.samples.mean())
        self.peak = float(self.samples.max())


def main():
    reading = SensorReading(256, [1.5, 2.5, 3.5])

    print(reading)
    print("sensor_id:", reading.sensor_id, type(reading.sensor_id).__name__)
    print("samples:", reading.samples)
    print("samples dtype:", reading.samples.dtype)
    print("mean:", reading.mean)
    print("peak:", reading.peak)


if __name__ == "__main__":
    main()
