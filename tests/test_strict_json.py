import json
from datetime import date
from pathlib import Path

import numpy as np
import strict_json


def reject(value):
    raise AssertionError(f"Non-standard constant: {value}")


def test_nested_nonfinite_becomes_null_without_mutation():
    original = {"missing": [float("nan"), (float("inf"), -float("inf"))],
                "numpy": np.float32("nan"),
                "normal": [0, 10**20, 1.25, True, None, "NaN", date(2026, 12, 23)]}
    parsed = json.loads(strict_json.dumps(original), parse_constant=reject)
    assert parsed == {
        "missing": [None, [None, None]], "numpy": None,
        "normal": [0, 10**20, 1.25, True, None, "NaN", "2026-12-23"],
    }
    assert np.isnan(original["missing"][0])


def test_published_json_is_strict():
    data_dir = Path(__file__).resolve().parents[1] / "data"
    for name in ("live-candidates-latest.json", "live-signal-ledger.json"):
        json.loads((data_dir / name).read_text(encoding="utf-8"), parse_constant=reject)
