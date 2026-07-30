from __future__ import annotations

import numpy as np

from .types import DTypeClass, SIGNED_INT_DTYPES, UNSIGNED_INT_DTYPES


def max_range(dtype: DTypeClass) -> int | float:
    if issubclass(dtype, np.integer):
        integer_info = np.iinfo(dtype)
        return int(integer_info.max)
    if issubclass(dtype, np.floating):
        floating_info = np.finfo(dtype)
        return float(floating_info.max)
    raise TypeError(f"{dtype.__name__} is not a valid ranged dtype")


def min_range(dtype: DTypeClass) -> int | float:
    if issubclass(dtype, np.integer):
        integer_info = np.iinfo(dtype)
        return int(integer_info.min)
    if issubclass(dtype, np.floating):
        floating_info = np.finfo(dtype)
        return float(floating_info.min)
    raise TypeError(f"{dtype.__name__} is not a valid ranged dtype")


def integer_range_dtype(min_value: int, max_value: int) -> DTypeClass:
    if min_value >= 0:
        for dtype in UNSIGNED_INT_DTYPES:
            if max_value <= max_range(dtype):
                return dtype

    for dtype in SIGNED_INT_DTYPES:
        if min_value >= min_range(dtype) and max_value <= max_range(dtype):
            return dtype

    raise OverflowError(f"{min_value} to {max_value} is outside the supported integer dtype range")
