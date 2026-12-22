# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as pd
import pytest

from chronos.df_utils import (
    convert_df_input_to_list_of_dicts_input,
    get_series_lengths,
    infer_freq_from_df,
    make_future_df,
    normalize_df,
    validate_and_normalize_df,
    validate_df,
)
from test.util import create_df, create_future_df, get_forecast_start_times

# Tests for infer_freq_from_df


@pytest.mark.parametrize("freq", ["s", "min", "30min", "h", "D", "W", "ME", "QE", "YE"])
def test_infer_freq_from_df_recovers_the_data_frequency(freq):
    df = normalize_df(create_df(series_ids=["A", "B"], n_points=[10, 15], freq=freq))
    # pandas may report an anchored alias (e.g. "W" -> "W-SUN"); compare the base offset.
    assert pd.tseries.frequencies.to_offset(infer_freq_from_df(df)) == pd.tseries.frequencies.to_offset(freq)


def test_infer_freq_from_df_ignores_series_with_fewer_than_three_points():
    # Series B has only 2 points; the frequency is pinned down by series A.
    df = normalize_df(create_df(series_ids=["A", "B"], n_points=[10, 2], freq="h"))
    assert pd.tseries.frequencies.to_offset(infer_freq_from_df(df)) == pd.tseries.frequencies.to_offset("h")


def test_infer_freq_from_df_raises_when_no_series_has_three_points():
    df = normalize_df(create_df(series_ids=["A", "B"], n_points=[2, 2], freq="h"))
    with pytest.raises(ValueError, match="no time series has at least 3"):
        infer_freq_from_df(df)


def test_infer_freq_from_df_raises_for_irregular_series():
    df = pd.DataFrame(
        {
            "item_id": ["A"] * 4,
            "timestamp": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-04", "2023-01-05"]),
            "target": [1.0, 2.0, 3.0, 4.0],
        }
    )
    with pytest.raises(ValueError, match="Could not infer frequency for series A"):
        infer_freq_from_df(df)


def test_infer_freq_from_df_raises_when_series_disagree():
    df = pd.DataFrame(
        {
            "item_id": ["A"] * 3 + ["B"] * 3,
            "timestamp": list(pd.date_range("2023-01-01", periods=3, freq="h"))
            + list(pd.date_range("2023-01-01", periods=3, freq="D")),
            "target": [1.0] * 6,
        }
    )
    with pytest.raises(ValueError, match="same frequency"):
        infer_freq_from_df(df)


# Tests for make_future_df


@pytest.mark.parametrize("freq", ["s", "min", "30min", "h", "D", "W", "ME", "QE", "YE"])
def test_make_future_df_generates_correct_timestamps(freq):
    df = normalize_df(create_df(series_ids=["A", "B", "C"], n_points=[10, 15, 12], freq=freq))
    prediction_length = 5

    future = make_future_df(df, prediction_length=prediction_length, freq=freq)

    assert list(future.columns) == ["item_id", "timestamp"]
    assert len(future) == 3 * prediction_length
    for series_id in ["A", "B", "C"]:
        series_future = future[future["item_id"] == series_id]["timestamp"]
        assert len(series_future) == prediction_length
        # Future timestamps must start strictly after the last observed timestamp ...
        last_context_time = df[df["item_id"] == series_id]["timestamp"].max()
        assert series_future.iloc[0] > last_context_time
        # ... and be evenly spaced at the requested frequency.
        assert pd.tseries.frequencies.to_offset(pd.infer_freq(series_future)) == pd.tseries.frequencies.to_offset(freq)


def test_make_future_df_preserves_first_appearance_item_order():
    df = normalize_df(create_df(series_ids=["B", "A"], n_points=[5, 7], freq="h"))
    future = make_future_df(df, prediction_length=3, freq="h")
    # normalize_df keeps first-appearance order (B before A); make_future_df must match it.
    assert future["item_id"].drop_duplicates().tolist() == ["B", "A"]


def test_make_future_df_infers_freq_when_not_provided():
    df = normalize_df(create_df(series_ids=["A", "B"], n_points=[10, 12], freq="D"))
    future = make_future_df(df, prediction_length=4)
    for series_id in ["A", "B"]:
        series_future = future[future["item_id"] == series_id]["timestamp"]
        assert pd.tseries.frequencies.to_offset(pd.infer_freq(series_future)) == pd.tseries.frequencies.to_offset("D")


@pytest.mark.parametrize("freq", ["D", "2D", "24h"])
def test_make_future_df_generates_timezone_aware_timestamps_across_dst(freq):
    timezone = "America/New_York"
    cutoffs = pd.DatetimeIndex(["2026-03-07", "2026-10-31"], tz=timezone)
    df = pd.DataFrame({"item_id": ["spring", "fall"], "timestamp": cutoffs})

    future = make_future_df(df, prediction_length=3, freq=freq)

    expected = pd.date_range(cutoffs[0], periods=4, freq=freq)[1:].append(
        pd.date_range(cutoffs[1], periods=4, freq=freq)[1:]
    )
    assert future["item_id"].tolist() == ["spring"] * 3 + ["fall"] * 3
    pd.testing.assert_index_equal(pd.DatetimeIndex(future["timestamp"]), expected.rename("timestamp"))


@pytest.mark.parametrize(
    "timezone, last_ts, freq, expected",
    [
        # midnight skipped when DST starts: shift forward to the first valid time
        ("America/Santiago", "2026-09-05", "D", ["2026-09-06 01:00-03:00", "2026-09-07 00:00-03:00"]),
        ("America/Santiago", "2026-08-30", "W-SUN", ["2026-09-06 01:00-03:00", "2026-09-13 00:00-03:00"]),
        ("Atlantic/Azores", "2026-03-22", "W-SUN", ["2026-03-29 01:00+00:00", "2026-04-05 00:00+00:00"]),
        # midnight repeated when DST ends: resolve to standard time
        ("Atlantic/Azores", "2026-10-24", "D", ["2026-10-25 00:00-01:00", "2026-10-26 00:00-01:00"]),
        ("Atlantic/Azores", "2026-10-18", "W-SUN", ["2026-10-25 00:00-01:00", "2026-11-01 00:00-01:00"]),
        ("America/New_York", "2026-03-07 02:30", "D", ["2026-03-08 03:00-04:00", "2026-03-09 02:30-04:00"]),
        ("America/New_York", "2026-10-31 01:30", "D", ["2026-11-01 01:30-05:00", "2026-11-02 01:30-05:00"]),
        # month starts keep local midnight across the DST change
        ("America/Santiago", "2026-08-01", "MS", ["2026-09-01 00:00-04:00", "2026-10-01 00:00-03:00"]),
    ],
)
def test_make_future_df_resolves_nonexistent_and_ambiguous_calendar_timestamps(timezone, last_ts, freq, expected):
    df = pd.DataFrame({"item_id": ["A"], "timestamp": pd.DatetimeIndex([last_ts], tz=timezone)})

    future = make_future_df(df, prediction_length=2, freq=freq)

    expected_index = pd.DatetimeIndex([pd.Timestamp(ts).tz_convert(timezone) for ts in expected], name="timestamp")
    pd.testing.assert_index_equal(pd.DatetimeIndex(future["timestamp"]), expected_index)


# Tests for get_series_lengths and categorical item ids


def _create_df_with_different_end_times():
    """B is shorter and ends later than A, and comes first in the rows."""
    return pd.concat(
        [
            pd.DataFrame(
                {"item_id": "B", "timestamp": pd.date_range(end="2001-10-01", periods=10, freq="h"), "target": 1.0}
            ),
            pd.DataFrame(
                {"item_id": "A", "timestamp": pd.date_range(end="2001-09-01", periods=15, freq="h"), "target": 2.0}
            ),
        ],
        ignore_index=True,
    )


@pytest.mark.parametrize(
    "to_ids",
    [
        lambda ids: pd.Categorical(ids),
        lambda ids: pd.Categorical(ids, categories=["Z", "B", "A"]),
        lambda ids: ids.astype("string[python]"),
    ],
    ids=["categorical", "categorical-with-unused-category", "string-python"],
)
def test_get_series_lengths_follows_row_order(to_ids):
    # value_counts(sort=False) does not follow the row order for every id dtype: for a categorical
    # column it follows the category order and counts unused categories, and pandas 2.2 sorts
    # string[python] ids (#440).
    df = normalize_df(_create_df_with_different_end_times())
    df["item_id"] = to_ids(df["item_id"])
    assert get_series_lengths(df) == [10, 15]


@pytest.mark.parametrize("dtype", [object, "string[python]", "string[pyarrow]", "category"])
def test_get_series_lengths_counts_ids_of_an_ungrouped_df(dtype):
    df = pd.DataFrame({"item_id": pd.Series(["B", "A", "A", "B", "C", "B"], dtype=dtype)})
    assert get_series_lengths(df) == [3, 2, 1]


def test_infer_freq_and_make_future_df_handle_categorical_ids():
    df = normalize_df(_create_df_with_different_end_times())
    expected = make_future_df(df, prediction_length=3)

    df["item_id"] = pd.Categorical(df["item_id"], categories=["Z", "A", "B"])
    assert pd.tseries.frequencies.to_offset(infer_freq_from_df(df)) == pd.tseries.frequencies.to_offset("h")
    result = make_future_df(df, prediction_length=3)
    assert result["item_id"].astype(str).tolist() == expected["item_id"].tolist()
    assert result["timestamp"].tolist() == expected["timestamp"].tolist()


# Tests for normalize_df


def test_normalize_df_groups_by_id_and_sorts_by_timestamp():
    df = pd.DataFrame(
        {
            "item_id": ["B", "A", "B", "A"],
            "timestamp": pd.to_datetime(["2023-01-02", "2023-01-01", "2023-01-01", "2023-01-02"]),
            "target": [1.0, 2.0, 3.0, 4.0],
        }
    )

    out = normalize_df(df)

    # Grouped in first-appearance order (B then A), sorted by timestamp within each group.
    assert out["item_id"].tolist() == ["B", "B", "A", "A"]
    for series_id in ["A", "B"]:
        series = out[out["item_id"] == series_id]["timestamp"]
        assert series.is_monotonic_increasing


def test_normalize_df_coerces_string_timestamps_to_datetime():
    df = pd.DataFrame({"item_id": ["A", "A"], "timestamp": ["2023-01-01", "2023-01-02"], "target": [1.0, 2.0]})
    out = normalize_df(df)
    assert pd.api.types.is_datetime64_any_dtype(out["timestamp"])


def test_normalize_df_handles_tz_aware_timestamps():
    df = pd.DataFrame(
        {
            "item_id": ["B", "A", "B", "A"],
            "timestamp": pd.to_datetime(["2023-01-02", "2023-01-01", "2023-01-01", "2023-01-02"]).tz_localize("UTC"),
            "target": [1.0, 2.0, 3.0, 4.0],
        }
    )

    out = normalize_df(df)

    assert out["item_id"].tolist() == ["B", "B", "A", "A"]
    assert out["target"].tolist() == [3.0, 1.0, 2.0, 4.0]
    assert str(out["timestamp"].dt.tz) == "UTC"


def test_normalize_df_respects_explicit_order():
    df = pd.DataFrame(
        {
            "item_id": ["B", "A", "B", "A"],
            "timestamp": pd.to_datetime(["2023-01-02", "2023-01-01", "2023-01-01", "2023-01-02"]),
            "target": [1.0, 2.0, 3.0, 4.0],
        }
    )
    out = normalize_df(df, order=np.array(["A", "B"]))
    assert out["item_id"].tolist() == ["A", "A", "B", "B"]


def test_normalize_df_raises_for_ids_absent_from_order():
    df = pd.DataFrame(
        {
            "item_id": ["A", "B"],
            "timestamp": pd.to_datetime(["2023-01-01", "2023-01-01"]),
            "target": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="ids not present in df"):
        normalize_df(df, order=np.array(["A"]))


def test_normalize_df_does_not_mutate_caller_dataframe():
    df = create_df(series_ids=["B", "A"], n_points=[5, 5], freq="h")
    df["timestamp"] = df["timestamp"].astype(str)  # force non-datetime input
    df_copy = df.copy()

    normalize_df(df)

    pd.testing.assert_frame_equal(df, df_copy)


# Tests for validate_df


def test_validate_df_accepts_valid_inputs():
    df = create_df(series_ids=["A", "B"], n_points=[10, 12], covariates=["cov1"], freq="h")
    future_df = create_future_df(
        get_forecast_start_times(df, "h"), series_ids=["A", "B"], n_points=[5, 5], covariates=["cov1"], freq="h"
    )
    # Should not raise.
    validate_df(
        df, future_df, ["target"], ["cov1"], prediction_length=5, id_column="item_id", timestamp_column="timestamp"
    )


def test_validate_df_raises_for_missing_required_columns():
    df = pd.DataFrame({"item_id": ["A"], "target": [1.0]})  # no timestamp
    with pytest.raises(ValueError, match="df does not contain all expected columns"):
        validate_df(df, None, ["target"], None, prediction_length=5, id_column="item_id", timestamp_column="timestamp")


def test_validate_df_raises_for_non_numeric_target():
    df = create_df(series_ids=["A"], n_points=[10], freq="h")
    df["target"] = df["target"].astype(str)
    with pytest.raises(ValueError, match="must be numeric"):
        validate_df(df, None, ["target"], None, prediction_length=5, id_column="item_id", timestamp_column="timestamp")


def test_validate_df_raises_for_unknown_known_covariates_names():
    df = create_df(series_ids=["A", "B"], n_points=[10, 12], covariates=["cov1"], freq="h")
    with pytest.raises(ValueError, match="known_covariates_names contains columns not present"):
        validate_df(
            df,
            None,
            ["target"],
            ["does_not_exist"],
            prediction_length=5,
            id_column="item_id",
            timestamp_column="timestamp",
        )


@pytest.mark.parametrize(
    "future_data, error_match",
    [
        # Missing timestamp column
        ({"item_id": ["A"], "cov1": [1.0]}, "future_df does not contain all"),
        # target column present in future_df
        (
            {"item_id": ["A"], "timestamp": ["2023-01-01"], "cov1": [1.0], "target": [1.0]},
            "future_df cannot contain target",
        ),
        # column absent from df
        (
            {"item_id": ["A"], "timestamp": ["2023-01-01"], "cov1": [1.0], "cov2": [1.0]},
            "future_df cannot contain columns not present",
        ),
    ],
)
def test_validate_df_raises_for_malformed_future_df(future_data, error_match):
    df = create_df(series_ids=["A", "B"], n_points=[10, 12], covariates=["cov1"], freq="h")
    future_df = pd.DataFrame(future_data)
    with pytest.raises(ValueError, match=error_match):
        validate_df(
            df, future_df, ["target"], ["cov1"], prediction_length=5, id_column="item_id", timestamp_column="timestamp"
        )


def test_validate_df_raises_when_future_df_has_mismatched_series_ids():
    df = create_df(series_ids=["A", "B"], n_points=[10, 15], covariates=["cov1"], freq="h")
    future_df = create_future_df(
        [get_forecast_start_times(df, "h")[0]], series_ids=["A"], n_points=[5], covariates=["cov1"], freq="h"
    )
    with pytest.raises(ValueError, match="future_df must have the same time series IDs as df"):
        validate_df(
            df, future_df, ["target"], ["cov1"], prediction_length=5, id_column="item_id", timestamp_column="timestamp"
        )


def test_validate_df_raises_when_future_df_has_incorrect_lengths():
    df = create_df(series_ids=["A", "B"], n_points=[10, 13], covariates=["cov1"], freq="h")
    future_df = create_future_df(
        get_forecast_start_times(df, "h"), series_ids=["A", "B"], n_points=[3, 7], covariates=["cov1"], freq="h"
    )
    with pytest.raises(ValueError, match="future_df must contain prediction_length=5 rows per item"):
        validate_df(
            df, future_df, ["target"], ["cov1"], prediction_length=5, id_column="item_id", timestamp_column="timestamp"
        )


# Tests for validate_and_normalize_df (validate then normalize, the entry point for predict_df)


def test_validate_and_normalize_df_handles_mixed_type_ids():
    df = pd.DataFrame(
        {
            "item_id": [1, 1, "A", "A"],
            "timestamp": pd.to_datetime(["2026-01-01", "2026-01-02"] * 2),
            "target": [1.0, 2.0, 3.0, 4.0],
        }
    )
    future_df = pd.DataFrame({"item_id": ["A", 1], "timestamp": pd.to_datetime(["2026-01-03"] * 2)})

    normalized, future = validate_and_normalize_df(df, future_df, ["target"], prediction_length=1)

    pd.testing.assert_frame_equal(normalized, df)
    assert future["item_id"].tolist() == [1, "A"]
    assert future["timestamp"].tolist() == future_df["timestamp"].tolist()


@pytest.mark.parametrize("future_ids", [["A", 2], ["A"], ["A", 1, 2]])
def test_validate_and_normalize_df_rejects_mismatched_mixed_type_ids(future_ids):
    df = pd.DataFrame(
        {
            "item_id": [1, 1, "A", "A"],
            "timestamp": pd.to_datetime(["2026-01-01", "2026-01-02"] * 2),
            "target": [1.0, 2.0, 3.0, 4.0],
        }
    )
    future_df = pd.DataFrame({"item_id": future_ids, "timestamp": pd.to_datetime(["2026-01-03"] * len(future_ids))})

    with pytest.raises(ValueError, match="same time series IDs"):
        validate_and_normalize_df(df, future_df, ["target"], prediction_length=1)


def test_validate_and_normalize_df_returns_normalized_frames():
    df = create_df(series_ids=["B", "A"], n_points=[10, 15], covariates=["cov1"], freq="h")
    future_df = create_future_df(
        get_forecast_start_times(df, "h"), series_ids=["B", "A"], n_points=[5, 5], covariates=["cov1"], freq="h"
    )

    out_df, out_future_df = validate_and_normalize_df(
        df=df, future_df=future_df, target_columns=["target"], prediction_length=5
    )

    # First-appearance order (B before A) preserved in both frames.
    assert out_df["item_id"].drop_duplicates().tolist() == ["B", "A"]
    assert out_future_df["item_id"].drop_duplicates().tolist() == ["B", "A"]
    for series_id in ["A", "B"]:
        assert out_df[out_df["item_id"] == series_id]["timestamp"].is_monotonic_increasing


def test_validate_and_normalize_df_aligns_future_df_order_to_df():
    df = normalize_df(create_df(series_ids=["B", "A"], n_points=[10, 12], covariates=["cov1"], freq="h"))
    forecast_start_times = get_forecast_start_times(df.sort_values("item_id"), "h")
    # future_df arrives in a different item order (A before B) than df (B before A).
    future_df = create_future_df(
        sorted(forecast_start_times), series_ids=["A", "B"], n_points=[5, 5], covariates=["cov1"], freq="h"
    )

    _, out_future_df = validate_and_normalize_df(
        df=df, future_df=future_df, target_columns=["target"], prediction_length=5
    )

    # future_df must be re-ordered to match df's item order.
    assert out_future_df["item_id"].drop_duplicates().tolist() == ["B", "A"]


def test_validate_and_normalize_df_handles_missing_future_df():
    df = create_df(series_ids=["A", "B"], n_points=[10, 12], freq="h")
    out_df, out_future_df = validate_and_normalize_df(
        df=df, future_df=None, target_columns=["target"], prediction_length=5
    )
    assert out_future_df is None
    assert len(out_df) == len(df)


# Tests for the deprecated convert_df_input_to_list_of_dicts_input (kept for AutoGluon compatibility)


def test_convert_df_input_to_list_of_dicts_input_produces_expected_output():
    """Lock down the legacy output contract: structure, item ordering, value preservation, and
    prediction timestamps (multi-target, with past-only + known-future covariates)."""
    freq = "h"
    prediction_length = 4
    target_columns = ["sales", "revenue"]

    df = create_df(
        series_ids=["B", "A", "C"],  # deliberately unsorted to exercise first-appearance ordering
        n_points=[12, 20, 15],
        target_cols=target_columns,
        covariates=["temp", "promo"],  # temp: past + future; promo: past-only
        freq=freq,
    )
    future_df = create_future_df(
        get_forecast_start_times(df, freq),
        series_ids=["B", "A", "C"],
        n_points=[prediction_length] * 3,
        covariates=["temp"],
        freq=freq,
    )

    with pytest.warns(FutureWarning, match="from_data_frame"):
        inputs, original_order, prediction_timestamps = convert_df_input_to_list_of_dicts_input(
            df=df,
            future_df=future_df,
            target_columns=target_columns,
            prediction_length=prediction_length,
        )

    # One dict per series, returned in first-appearance order.
    assert len(inputs) == 3
    assert list(original_order) == ["B", "A", "C"]
    assert list(prediction_timestamps.keys()) == ["B", "A", "C"]

    n_points = {"B": 12, "A": 20, "C": 15}
    for i, series_id in enumerate(["B", "A", "C"]):
        series = df[df["item_id"] == series_id].sort_values("timestamp")
        task = inputs[i]

        # Targets: shape (n_targets, history_length) with values preserved in column order.
        assert task["target"].shape == (2, n_points[series_id])
        for t_idx, col in enumerate(target_columns):
            np.testing.assert_array_almost_equal(task["target"][t_idx], series[col].to_numpy())

        # Past covariates: both temp and promo, full history length.
        assert set(task["past_covariates"].keys()) == {"temp", "promo"}
        np.testing.assert_array_almost_equal(task["past_covariates"]["temp"], series["temp"].to_numpy())

        # Future covariates: only temp (the known-future one), of length prediction_length.
        assert set(task["future_covariates"].keys()) == {"temp"}
        assert task["future_covariates"]["temp"].shape == (prediction_length,)

        # Prediction timestamps: prediction_length steps following the last observed timestamp.
        ts = prediction_timestamps[series_id]
        assert len(ts) == prediction_length
        assert ts[0] == series["timestamp"].max() + pd.tseries.frequencies.to_offset(freq)


def test_convert_df_input_to_list_of_dicts_input_no_warning_when_validation_disabled():
    """The AutoGluon path uses validate_inputs=False and must not emit the deprecation warning."""
    df = normalize_df(create_df(series_ids=["A", "B"], n_points=[10, 12], target_cols=["target"], freq="h"))

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning would fail the test
        inputs, original_order, prediction_timestamps = convert_df_input_to_list_of_dicts_input(
            df=df,
            future_df=None,
            target_columns=["target"],
            prediction_length=5,
            validate_inputs=False,
        )

    assert len(inputs) == 2
    assert list(original_order) == ["A", "B"]
    assert all(len(prediction_timestamps[sid]) == 5 for sid in ["A", "B"])
