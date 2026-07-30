from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np

from .ranges import integer_range_dtype
from .scalar import _fits_float_precision, complex_dtype, scalar_dtype
from .types import ArrayValue, COLLECTION_TYPES, COMPLEX_DTYPES, DTypeClass, FLOAT_DTYPES, ScalarValue


def _array_values(value: ArrayValue) -> list[ScalarValue]:
    if not isinstance(value, COLLECTION_TYPES):
        raise TypeError(f"{type(value).__name__} is not a valid array input type")

    array = np.asarray(value, dtype=object)
    if array.size == 0:
        raise ValueError("cannot infer dtype from an empty array input")

    return cast(list[ScalarValue], list(array.flat))


def _array_float_dtype(values: Sequence[ScalarValue]) -> DTypeClass:
    for dtype in FLOAT_DTYPES:
        if all(_fits_float_precision(value, dtype) for value in values):
            return dtype
    raise OverflowError("array values are outside the supported floating dtype range")


def _highest_complex_dtype(dtypes: Sequence[DTypeClass]) -> DTypeClass:
    for dtype in reversed(COMPLEX_DTYPES):
        if dtype in dtypes:
            return dtype
    return np.complex64


def array_dtype(value: ArrayValue, preserve_numpy_dtype: bool = False) -> DTypeClass:
    """Return the smallest NumPy dtype that can represent every array value exactly.

    Lists, tuples, nested rectangular collections, and NumPy arrays are flattened
    for inference. The selected dtype must be able to represent every element.
    Integer-only inputs use the smallest signed or unsigned integer dtype that
    covers the full value range. Inputs containing floats are promoted to the
    smallest floating dtype that preserves all values exactly. Inputs containing
    complex values are promoted to the smallest complex dtype required by all
    real and imaginary components.
    """
    try:
        if preserve_numpy_dtype and isinstance(value, np.ndarray):
            return cast(DTypeClass, value.dtype.type)

        values = _array_values(value)
        dtypes = [scalar_dtype(item) for item in values]

        if all(dtype is np.bool_ for dtype in dtypes):
            return np.bool_

        if any(issubclass(dtype, np.complexfloating) for dtype in dtypes):
            complex_dtypes = [complex_dtype(complex(item)) for item in values]
            return _highest_complex_dtype(complex_dtypes)

        if any(issubclass(dtype, np.floating) for dtype in dtypes):
            return _array_float_dtype(values)

        int_values = [int(item) for item in values]
        return integer_range_dtype(min(int_values), max(int_values))
    except OverflowError as error:
        raise OverflowError(str(error)) from None
    except TypeError as error:
        raise TypeError(str(error)) from None
