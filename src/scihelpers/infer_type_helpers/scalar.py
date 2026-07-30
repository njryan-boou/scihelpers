from __future__ import annotations

from typing import Any

import numpy as np

from .ranges import max_range, min_range
from .types import (
    COMPLEX_DTYPE_BY_FLOAT,
    DTypeClass,
    FLOAT_DTYPES,
    SIGNED_INT_DTYPES,
    ScalarValue,
    UNSIGNED_INT_DTYPES,
)


def _is_float_nonfinite(value: ScalarValue) -> bool:
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value) or np.isinf(value))


def _fits_float_precision(value: ScalarValue, dtype: DTypeClass) -> bool:
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    if _is_float_nonfinite(value):
        return True
    if not (min_range(dtype) <= value <= max_range(dtype)):
        return False

    with np.errstate(over="ignore", invalid="ignore"):
        converted = dtype(value)
    return bool(converted == value)


def float_dtype(value: float | np.floating[Any]) -> DTypeClass:
    for dtype in FLOAT_DTYPES:
        if _fits_float_precision(value, dtype):
            return dtype
    raise OverflowError(f"{value} is outside the supported floating dtype range")


def complex_dtype(value: complex | np.complexfloating[Any, Any]) -> DTypeClass:
    real_dtype = float_dtype(value.real)
    imag_dtype = float_dtype(value.imag)
    real_complex_dtype = COMPLEX_DTYPE_BY_FLOAT[real_dtype]
    imag_complex_dtype = COMPLEX_DTYPE_BY_FLOAT[imag_dtype]
    if real_complex_dtype is np.clongdouble or imag_complex_dtype is np.clongdouble:
        return np.clongdouble
    if real_complex_dtype is np.complex128 or imag_complex_dtype is np.complex128:
        return np.complex128
    return np.complex64


def int_dtype(value: int | np.integer[Any]) -> DTypeClass:
    if value >= 0:
        for dtype in UNSIGNED_INT_DTYPES:
            if value <= max_range(dtype):
                return dtype

    if value < 0:
        for dtype in SIGNED_INT_DTYPES:
            if value >= min_range(dtype):
                return dtype

    raise OverflowError(f"{value} is outside the supported integer dtype range")


def _scalar_dtype(value: ScalarValue, preserve_numpy_dtype: bool = False) -> DTypeClass:
    if preserve_numpy_dtype and isinstance(value, np.generic):
        return type(value)
    if isinstance(value, (bool, np.bool_)):
        return np.bool_
    if isinstance(value, (int, np.integer)):
        return int_dtype(value)
    if isinstance(value, (float, np.floating)):
        return float_dtype(value)
    if isinstance(value, (complex, np.complexfloating)):
        return complex_dtype(value)
    raise TypeError(f"{type(value).__name__} is not a valid scalar input type")


def scalar_dtype(value: ScalarValue, preserve_numpy_dtype: bool = False) -> DTypeClass:
    """Return the smallest NumPy scalar dtype that can represent ``value`` exactly.

    The converter checks Python scalar values and NumPy scalar values in a
    deterministic order. Integers are assigned the smallest signed or unsigned
    integer dtype that can hold the value. Floating-point values must fit both
    the numeric range and the precision of the dtype; for example, ``1.5`` can
    use ``np.float16``, while a Python ``1.1`` generally requires
    ``np.float64``. Complex values are inferred from the dtype needed by their
    real and imaginary components.
    """
    try:
        return _scalar_dtype(value, preserve_numpy_dtype)
    except OverflowError as error:
        raise OverflowError(str(error)) from None
    except TypeError as error:
        raise TypeError(str(error)) from None
