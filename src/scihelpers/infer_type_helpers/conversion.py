from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt

from .array import array_dtype
from .scalar import scalar_dtype
from .types import ArrayValue, COLLECTION_TYPES, ScalarValue, Value


def to_numpy_scalar(value: ScalarValue, preserve_numpy_dtype: bool = False) -> np.generic:
    """Convert ``value`` to the smallest NumPy scalar type that preserves it exactly."""
    dtype = scalar_dtype(value, preserve_numpy_dtype)
    return cast(np.generic, dtype(value))


def to_numpy_array(value: ArrayValue, preserve_numpy_dtype: bool = False) -> npt.NDArray[Any]:
    """Convert a list, tuple, or NumPy array using the inferred exact dtype."""
    dtype = array_dtype(value, preserve_numpy_dtype)
    return np.asarray(value, dtype=dtype)


def value_dtype(value: Value, preserve_numpy_dtype: bool = False) -> type[Any]:
    """Return the inferred NumPy dtype for a scalar, list, tuple, or array."""
    if isinstance(value, COLLECTION_TYPES):
        return array_dtype(value, preserve_numpy_dtype)
    return scalar_dtype(cast(ScalarValue, value), preserve_numpy_dtype)


def to_numpy_value(value: Value, preserve_numpy_dtype: bool = False) -> np.generic | npt.NDArray[Any]:
    """Convert a scalar, list, tuple, or array using the inferred exact dtype."""
    if isinstance(value, COLLECTION_TYPES):
        return to_numpy_array(value, preserve_numpy_dtype)
    return to_numpy_scalar(cast(ScalarValue, value), preserve_numpy_dtype)


def scalar_dtypes(value: Value, preserve_numpy_dtype: bool = False) -> np.generic | npt.NDArray[Any]:
    return to_numpy_value(value, preserve_numpy_dtype)
