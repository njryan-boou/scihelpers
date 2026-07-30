# scihelpers examples

Each example inserts the repository `src/` directory into `sys.path`, so the files can be run from a fresh checkout without installing the package first.

Run one with:

```powershell
python examples\dtype_inference.py
```

## Files

- `dtype_inference.py` shows scalar, list, tuple, nested-list, and NumPy array dtype inference and conversion.
- `infer_dataclass_reading.py` shows `@infer_dataclass`, where fields look like a dataclass but are converted to NumPy-backed values after initialization.
- `infer_type_base_class.py` shows the parent-class style with `InferType`.
- `custom_dataclass.py` shows the custom dataclass implementation with defaults, factories, ordering, `asdict`, and `replace`.
- `custom_enum.py` shows the custom `Enum`, `IntEnum`, `auto`, and `unique` helpers.
