from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scihelpers import array_dtype, scalar_dtype, to_numpy_value, value_dtype


def show(value, *, preserve_numpy_dtype=False):
    dtype = value_dtype(value, preserve_numpy_dtype=preserve_numpy_dtype)
    converted = to_numpy_value(value, preserve_numpy_dtype=preserve_numpy_dtype)
    print(f"{value!r}")
    print(f"  inferred dtype: {np.dtype(dtype).name}")
    print(f"  converted:      {converted!r}")
    if hasattr(converted, "dtype"):
        print(f"  array dtype:    {converted.dtype}")
    else:
        print(f"  scalar type:    {type(converted).__name__}")
    print()


def main():
    print("Scalar inference")
    show(255)
    show(256)
    show(-129)
    show(1.5)
    show(1.1)
    show(float("inf"))
    show(1 + 2j)

    print("Collection inference")
    show([1, 2, 255])
    show([-1, 128])
    show([1, 2.5])
    show([1, 1.1])
    show([1, 2.5, 3 + 4j])
    show([[1, 2], [3, 4]])

    print("Preserving an existing NumPy dtype")
    values = np.array([1.0, 2.0], dtype=np.float64)
    show(values)
    show(values, preserve_numpy_dtype=True)

    print("Direct dtype-only calls")
    print("scalar_dtype(1.5):", scalar_dtype(1.5))
    print("array_dtype([1, 256]):", array_dtype([1, 256]))


if __name__ == "__main__":
    main()
