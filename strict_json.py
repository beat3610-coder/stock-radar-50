"""Strict JSON serialization for the live snapshot and signal ledger."""
import json
import math
from numbers import Integral, Real


def _null_nonfinite(value):
    # Keep ordinary values and the existing default=str behavior. Treat
    # missing non-finite floats as null; never turn missing data into zero.
    if isinstance(value, Real) and not isinstance(value, Integral):
        if not math.isfinite(value):
            return None
    if isinstance(value, dict):
        return {key: _null_nonfinite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_null_nonfinite(item) for item in value]
    return value


def dumps(value):
    return json.dumps(_null_nonfinite(value), ensure_ascii=False, indent=1,
                      default=str, allow_nan=False)
