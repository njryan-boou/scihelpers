from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

DTypeClass: TypeAlias = type[Any]
ScalarValue: TypeAlias = bool | int | float | complex | np.generic
ArrayValue: TypeAlias = Sequence[Any] | npt.NDArray[Any]
Value: TypeAlias = ScalarValue | ArrayValue

COLLECTION_TYPES: tuple[type[Any], ...] = (list, tuple, np.ndarray)
UNSIGNED_INT_DTYPES: tuple[DTypeClass, ...] = (np.uint8, np.uint16, np.uint32, np.uint64)
SIGNED_INT_DTYPES: tuple[DTypeClass, ...] = (np.int8, np.int16, np.int32, np.int64)
FLOAT_DTYPES: tuple[DTypeClass, ...] = (np.float16, np.float32, np.float64, np.longdouble)
COMPLEX_DTYPE_BY_FLOAT: dict[DTypeClass, DTypeClass] = {
    np.float16: np.complex64,
    np.float32: np.complex64,
    np.float64: np.complex128,
    np.longdouble: np.clongdouble,
}
COMPLEX_DTYPES: tuple[DTypeClass, ...] = (np.complex64, np.complex128, np.clongdouble)
