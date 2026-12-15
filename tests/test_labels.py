import math

import pandas as pd

from snowcast.labels import add_labels, snow_label


def test_trace_counts_as_snow():
    assert snow_label(0, "T,,W,2400") == 1.0


def test_measurable_snow():
    assert snow_label(25, ",,W,2400") == 1.0


def test_zero_is_no_snow():
    assert snow_label(0, ",,W,2400") == 0.0


def test_missing_is_not_zero():
    assert math.isnan(snow_label(None, ""))
    assert math.isnan(snow_label(float("nan"), ",,W,"))


def test_failed_quality_check_is_unusable():
    assert math.isnan(snow_label(30, ",I,W,2400"))


def test_add_labels_frame():
    df = pd.DataFrame({
        "DATE": ["2025-12-24", "2025-12-25", "2025-12-26"],
        "SNOW": [0, 0, 51],
        "SNOW_ATTRIBUTES": [",,W,2400", "T,,W,2400", ",,W,2400"],
    })
    assert add_labels(df)["snow"].tolist() == [0.0, 1.0, 1.0]
