import numpy as np
import pytest

import scihelpers.infer_type as infer_type
from scihelpers import (
    InferType,
    array_dtype,
    infer_dataclass,
    scalar_dtype,
    to_numpy_array,
    to_numpy_scalar,
    to_numpy_value,
    value_dtype,
)


def test_integer_dtype_uses_smallest_unsigned_dtype_for_non_negative_values():
    assert scalar_dtype(0) is np.uint8
    assert scalar_dtype(255) is np.uint8
    assert scalar_dtype(256) is np.uint16
    assert scalar_dtype(max(0, np.iinfo(np.uint16).max) + 1) is np.uint32


def test_integer_dtype_uses_smallest_signed_dtype_for_negative_values():
    assert scalar_dtype(-1) is np.int8
    assert scalar_dtype(np.iinfo(np.int8).min) is np.int8
    assert scalar_dtype(np.iinfo(np.int8).min - 1) is np.int16


def test_integer_dtype_raises_overflow_for_values_outside_int64_and_uint64():
    with pytest.raises(OverflowError, match="outside the supported integer dtype range"):
        scalar_dtype(np.iinfo(np.uint64).max + 1)

    with pytest.raises(OverflowError, match="outside the supported integer dtype range"):
        scalar_dtype(np.iinfo(np.int64).min - 1)


def test_float_dtype_uses_smallest_floating_dtype_that_preserves_precision():
    assert scalar_dtype(1.5) is np.float16
    assert scalar_dtype(np.float32(1.1)) is np.float32
    assert scalar_dtype(1.1) is np.float64
    assert scalar_dtype(float(np.finfo(np.float16).max) + 1.0) is np.float32


def test_float_dtype_handles_nan_and_inf():
    assert scalar_dtype(float("nan")) is np.float16
    assert scalar_dtype(float("inf")) is np.float16
    assert scalar_dtype(float("-inf")) is np.float16


def test_complex_dtype_uses_smallest_complex_dtype():
    assert scalar_dtype(1 + 2j) is np.complex64
    value = complex(float(np.finfo(np.float32).max) * 2.0, 1.0)
    assert scalar_dtype(value) is np.complex128


def test_complex_dtype_handles_nan_and_inf_parts():
    assert scalar_dtype(complex(float("nan"), 1.0)) is np.complex64
    assert scalar_dtype(complex(1.0, float("inf"))) is np.complex64


def test_numpy_scalars_are_supported_and_can_preserve_dtype():
    value = np.float64(1.5)

    assert scalar_dtype(value) is np.float16
    assert scalar_dtype(value, preserve_numpy_dtype=True) is np.float64
    assert type(to_numpy_scalar(value, preserve_numpy_dtype=True)) is np.float64


def test_bool_values_use_numpy_bool_dtype():
    assert scalar_dtype(True) is np.bool_
    assert scalar_dtype(np.bool_(False)) is np.bool_
    assert type(to_numpy_scalar(True)) is np.bool_


def test_invalid_input_type_raises_type_error():
    with pytest.raises(TypeError, match="not a valid scalar input type"):
        scalar_dtype("1")


def test_list_dtype_uses_smallest_integer_dtype_for_all_values():
    assert array_dtype([1, 2, 255]) is np.uint8
    assert array_dtype([1, 256]) is np.uint16
    assert array_dtype([-1, 127]) is np.int8
    assert array_dtype([-1, 128]) is np.int16


def test_list_dtype_promotes_to_float_when_any_value_is_float():
    assert array_dtype([1, 2.5]) is np.float16
    assert array_dtype([1, np.float32(1.1)]) is np.float32
    assert array_dtype([1, 1.1]) is np.float64
    assert array_dtype([1, float(np.finfo(np.float16).max) + 1.0]) is np.float32


def test_list_dtype_promotes_to_complex_when_any_value_is_complex():
    assert array_dtype([1, 2.5, 3 + 4j]) is np.complex64
    value = complex(float(np.finfo(np.float32).max) * 2.0, 1.0)
    assert array_dtype([1 + 2j, value]) is np.complex128


def test_list_dtype_handles_nested_lists():
    assert array_dtype([[1, 2], [3, 4]]) is np.uint8
    result = to_numpy_array([[1, 2], [3, 4]])

    assert result.dtype.type is np.uint8
    assert result.shape == (2, 2)


def test_tuple_dtype_is_supported():
    assert array_dtype((1, 256)) is np.uint16
    assert to_numpy_array((1, 256)).dtype.type is np.uint16


def test_numpy_array_dtype_can_preserve_existing_dtype():
    value = np.array([1.0, 2.0], dtype=np.float64)

    assert array_dtype(value) is np.float16
    assert array_dtype(value, preserve_numpy_dtype=True) is np.float64
    assert to_numpy_array(value, preserve_numpy_dtype=True).dtype.type is np.float64


def test_array_dtype_handles_bool_values():
    assert array_dtype([True, False]) is np.bool_
    assert to_numpy_array([True, False]).dtype.type is np.bool_


def test_array_dtype_raises_for_empty_inputs():
    with pytest.raises(ValueError, match="empty array input"):
        array_dtype([])

    with pytest.raises(ValueError, match="empty array input"):
        array_dtype(np.array([]))


def test_array_dtype_raises_for_invalid_elements():
    with pytest.raises(TypeError, match="not a valid scalar input type"):
        array_dtype([1, "2"])


def test_value_dtype_dispatches_scalars_and_arrays():
    assert value_dtype(1) is np.uint8
    assert value_dtype([1, 256]) is np.uint16
    assert value_dtype((1, 256)) is np.uint16
    assert value_dtype(np.array([1.0, 2.0], dtype=np.float64)) is np.float16


def test_to_numpy_value_dispatches_scalars_and_arrays():
    scalar = to_numpy_value(1)
    array = to_numpy_value([1, 256])
    tuple_array = to_numpy_value((1, 256))

    assert type(scalar) is np.uint8
    assert array.dtype.type is np.uint16
    assert tuple_array.dtype.type is np.uint16


def test_value_dtype_preserves_numpy_scalar_and_array_dtype():
    scalar = np.float64(1.5)
    array = np.array([1.0, 2.0], dtype=np.float64)

    assert value_dtype(scalar, preserve_numpy_dtype=True) is np.float64
    assert value_dtype(array, preserve_numpy_dtype=True) is np.float64


def test_infer_type_all_exports_public_api():
    assert set(infer_type.__all__) == {
        "InferType",
        "array_dtype",
        "complex_dtype",
        "float_dtype",
        "infer_dataclass",
        "int_dtype",
        "scalar_dtype",
        "scalar_dtypes",
        "to_numpy_array",
        "to_numpy_scalar",
        "to_numpy_value",
        "value_dtype",
    }



def test_infer_dataclass_converts_fields_after_init():
    @infer_dataclass
    class Sample:
        count: int
        values: list[float]

    sample = Sample(3, [1.5, 2.5])

    assert type(sample.count) is np.uint8
    assert sample.values.dtype.type is np.float16


def test_infer_dataclass_supports_post_convert_hook():
    @infer_dataclass
    class Sample:
        values: list[int]
        total: int = 0

        def __post_convert__(self):
            self.total = int(self.values.sum())

    assert Sample([1, 2, 3]).total == 6


def test_infer_type_base_class_converts_fields():
    class Sample(InferType):
        count: int
        values: list[int]

    sample = Sample(256, [1, 256])

    assert type(sample.count) is np.uint16
    assert sample.values.dtype.type is np.uint16

