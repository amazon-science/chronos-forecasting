# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy
from pathlib import Path

import datasets
import fev
import numpy as np
import pandas as pd
import pytest
import torch

from chronos import BaseChronosPipeline, Chronos2Model, Chronos2Pipeline
from chronos.chronos2.config import Chronos2CoreConfig
from chronos.chronos2.dataset import MAX_REJECTED_SAMPLES, Chronos2Dataset, DatasetMode
from chronos.chronos2.layers import MHA
from chronos.chronos2.model import Chronos2Encoder
from chronos.chronos2.preprocess import from_data_frame
from chronos.chronos2.trainer import Chronos2Trainer
from chronos.df_utils import make_future_df, normalize_df
from test.util import create_df, create_future_df, get_forecast_start_times, validate_tensor, timeout_callback

DUMMY_MODEL_PATH = Path(__file__).parent / "dummy-chronos2-model"

with open(DUMMY_MODEL_PATH / "config.json") as fp:
    config = json.load(fp)
    DEFAULT_MODEL_NUM_QUANTILES = len(config["chronos_config"]["quantiles"])


@pytest.fixture
def pipeline() -> Chronos2Pipeline:
    return BaseChronosPipeline.from_pretrained(DUMMY_MODEL_PATH, device_map="cpu")


def test_chronos2_encoder_accepts_config_without_is_decoder():
    config = Chronos2CoreConfig(d_model=32, d_kv=8, d_ff=32, num_layers=2, num_heads=4)

    if hasattr(config, "is_decoder"):
        del config.is_decoder

    encoder = Chronos2Encoder(config)

    assert len(encoder.block) == config.num_layers


def test_when_chronos2_model_uses_bfloat16_then_unscaled_predictions_use_float32(pipeline):
    pipeline.model.to(torch.bfloat16)

    output = pipeline.model(context=torch.rand(1, 16), num_output_patches=1)

    assert output.quantile_preds.dtype == torch.float32


def test_base_chronos2_pipeline_loads_from_s3():
    BaseChronosPipeline.from_pretrained("s3://autogluon/chronos-2", device_map="cpu")


def test_base_chronos2_pipeline_loads_from_hf():
    BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")


def test_chronos2_lora_pipeline_loads_from_disk():
    Chronos2Pipeline.from_pretrained(Path(__file__).parent / "dummy-chronos2-lora", device_map="cpu")


@pytest.mark.parametrize(
    "inputs, prediction_length, expected_output_shapes",
    [
        # Homogenous univariate task
        (torch.rand(4, 1, 16), 7, [(1, DEFAULT_MODEL_NUM_QUANTILES, 7)] * 4),
        # Homogenous multivariate task
        (torch.rand(4, 3, 37), 27, [(3, DEFAULT_MODEL_NUM_QUANTILES, 27)] * 4),
        # Heterogenous tasks with different history lengths
        (
            [torch.rand(100), torch.rand(2, 150), torch.rand(120)],
            68,
            [
                (1, DEFAULT_MODEL_NUM_QUANTILES, 68),
                (2, DEFAULT_MODEL_NUM_QUANTILES, 68),
                (1, DEFAULT_MODEL_NUM_QUANTILES, 68),
            ],
        ),
        # Homogenous univariate list of dicts with target only
        (
            [{"target": torch.rand(10)}, {"target": torch.rand(110)}, {"target": torch.rand(17)}],
            5,
            [(1, DEFAULT_MODEL_NUM_QUANTILES, 5)] * 3,
        ),
        # Homogenous multivariate list of dicts with target only
        (
            [{"target": torch.rand(2, 10)}, {"target": torch.rand(2, 110)}, {"target": torch.rand(2, 17)}],
            16,
            [(2, DEFAULT_MODEL_NUM_QUANTILES, 16)] * 3,
        ),
        # Homogenous list of dicts with target and past-only covariates
        (
            [
                {"target": torch.rand(10), "past_covariates": {"feat_1": torch.rand(10)}},
                {"target": torch.rand(110), "past_covariates": {"feat_1": torch.rand(110)}},
                {"target": torch.rand(17), "past_covariates": {"feat_1": torch.rand(17)}},
            ],
            10,
            [(1, DEFAULT_MODEL_NUM_QUANTILES, 10)] * 3,
        ),
        # Homogenous list of dicts with target, past-only and known future covariates
        (
            [
                {
                    "target": torch.rand(10),
                    "past_covariates": {"feat_1": torch.rand(10), "feat_2": torch.rand(10)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(99),
                    "past_covariates": {"feat_1": torch.rand(99), "feat_2": torch.rand(99)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(17),
                    "past_covariates": {"feat_1": torch.rand(17), "feat_2": torch.rand(17)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
            ],
            15,
            [(1, DEFAULT_MODEL_NUM_QUANTILES, 15)] * 3,
        ),
        # Homogenous list of dicts with categorical covariates and known-future values
        (
            [
                {
                    "target": np.random.rand(150),
                    "past_covariates": {
                        "numeric_covariate_1": np.random.rand(150),
                        "numeric_covariate_2": np.random.rand(150),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=150),
                    },
                    "future_covariates": {
                        "numeric_covariate_1": np.random.rand(200),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=200),
                    },
                },
                {
                    "target": np.random.rand(150),
                    "past_covariates": {
                        "numeric_covariate_1": np.random.rand(150),
                        "numeric_covariate_2": np.random.rand(150),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=150),
                    },
                    "future_covariates": {
                        "numeric_covariate_1": np.random.rand(200),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=200),
                    },
                },
            ],
            200,
            [(1, DEFAULT_MODEL_NUM_QUANTILES, 200)] * 2,
        ),
    ],
)
def test_when_input_is_valid_then_pipeline_can_predict(pipeline, inputs, prediction_length, expected_output_shapes):
    outputs = pipeline.predict(inputs, prediction_length=prediction_length)

    assert isinstance(outputs, list) and len(outputs) == len(expected_output_shapes)
    for out, expected_shape in zip(outputs, expected_output_shapes):
        validate_tensor(out, expected_shape, dtype=torch.float32)


@pytest.mark.parametrize(
    "inputs, prediction_length, quantile_levels, expected_output_shapes",
    [
        # Homogenous univariate task
        (torch.rand(4, 1, 16), 7, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], [(1, 7, 9)] * 4),
        # Homogenous multivariate task
        (torch.rand(4, 3, 37), 27, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [(3, 27, 8)] * 4),
        # Heterogenous tasks with different history lengths
        (
            [torch.rand(100), torch.rand(2, 150), torch.rand(120)],
            68,
            [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            [(1, 68, 10), (2, 68, 10), (1, 68, 10)],
        ),
        # Homogenous univariate list of dicts with target only
        (
            [{"target": torch.rand(10)}, {"target": torch.rand(110)}, {"target": torch.rand(17)}],
            5,
            [0.1, 0.5, 0.9],
            [(1, 5, 3)] * 3,
        ),
        # Homogenous multivariate list of dicts with target only
        (
            [{"target": torch.rand(2, 10)}, {"target": torch.rand(2, 110)}, {"target": torch.rand(2, 17)}],
            16,
            [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99],
            [(2, 16, 11)] * 3,
        ),
        # Homogenous list of dicts with target and past-only covariates
        (
            [
                {"target": torch.rand(10), "past_covariates": {"feat_1": torch.rand(10)}},
                {"target": torch.rand(110), "past_covariates": {"feat_1": torch.rand(110)}},
                {"target": torch.rand(17), "past_covariates": {"feat_1": torch.rand(17)}},
            ],
            10,
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            [(1, 10, 9)] * 3,
        ),
        # Homogenous list of dicts with target, past-only and known future covariates
        (
            [
                {
                    "target": torch.rand(10),
                    "past_covariates": {"feat_1": torch.rand(10), "feat_2": torch.rand(10)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(99),
                    "past_covariates": {"feat_1": torch.rand(99), "feat_2": torch.rand(99)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(17),
                    "past_covariates": {"feat_1": torch.rand(17), "feat_2": torch.rand(17)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
            ],
            15,
            [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
            [(1, 15, 13)] * 3,
        ),
        # Homogenous list of dicts with categorical covariates and known-future values
        (
            [
                {
                    "target": np.random.rand(150),
                    "past_covariates": {
                        "numeric_covariate_1": np.random.rand(150),
                        "numeric_covariate_2": np.random.rand(150),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=150),
                    },
                    "future_covariates": {
                        "numeric_covariate_1": np.random.rand(200),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=200),
                    },
                },
                {
                    "target": np.random.rand(150),
                    "past_covariates": {
                        "numeric_covariate_1": np.random.rand(150),
                        "numeric_covariate_2": np.random.rand(150),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=150),
                    },
                    "future_covariates": {
                        "numeric_covariate_1": np.random.rand(200),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=200),
                    },
                },
            ],
            200,
            [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99],
            [(1, 200, 11)] * 2,
        ),
    ],
)
def test_when_input_is_valid_then_pipeline_can_predict_quantiles(
    pipeline, inputs, prediction_length, quantile_levels, expected_output_shapes
):
    quantiles, mean = pipeline.predict_quantiles(
        inputs, prediction_length=prediction_length, quantile_levels=quantile_levels
    )

    assert isinstance(quantiles, list) and len(quantiles) == len(expected_output_shapes)
    assert isinstance(mean, list) and len(mean) == len(expected_output_shapes)
    for out_q, out_m, expected_shape in zip(quantiles, mean, expected_output_shapes):
        validate_tensor(out_q, expected_shape, dtype=torch.float32)
        validate_tensor(out_m, expected_shape[:-1], dtype=torch.float32)
        # quantiles must not cross
        assert (out_q[..., 1:] >= out_q[..., :-1]).all()


@pytest.mark.parametrize(
    "inputs, error_match_string",
    [
        (torch.rand(16), "Expected 3-d tensor with shape"),
        (torch.rand(4, 3), "Expected 3-d tensor with shape"),
        ([torch.rand(1, 2, 100), torch.rand(120)], "Each element should be 1-d"),
        ([{"target": torch.rand(10)}, {"target": torch.rand(1, 2, 17), "extra_key": []}], "Found invalid keys"),
        ([{"target": torch.rand(10)}, {"target": torch.rand(1, 2, 17)}], "Target must be 1-d or 2-d"),
        ([{"target": torch.rand(10), "past_covariates": torch.rand(10)}], "Found invalid type for `past_covariates`"),
        (
            [
                {"target": torch.rand(10), "past_covariates": {"feat_1": torch.rand(10)}},
                {"target": torch.rand(17), "past_covariates": {"feat_1": torch.rand(10)}},
            ],
            "`past_covariates` must be 1-d with length",
        ),
        (
            [
                {
                    "target": torch.rand(10),
                    "past_covariates": {"feat": torch.rand(10)},
                    "future_covariates": torch.rand(10),
                }
            ],
            "Found invalid type for `future_covariates`",
        ),
        (
            [
                {
                    "target": torch.rand(10),
                    "past_covariates": {"feat": torch.rand(10)},
                    "future_covariates": {"feat": torch.rand(10), "extra": torch.rand(10)},
                }
            ],
            "Expected keys in `future_covariates`",
        ),
        (
            [
                {
                    "target": torch.rand(10),
                    "past_covariates": {"feat": torch.rand(10)},
                    "future_covariates": {"feat": torch.rand(17)},
                }
            ],
            "`future_covariates` must be 1-d with length",
        ),
    ],
)
def test_when_input_is_invalid_then_predict_raises_value_error(pipeline, inputs, error_match_string):
    with pytest.raises(ValueError, match=error_match_string):
        _ = pipeline.predict(inputs, prediction_length=10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16, torch.int64])
def test_pipeline_predict_can_handle_different_model_and_input_dtypes(dtype: torch.dtype, input_dtype: torch.dtype):
    pipeline = BaseChronosPipeline.from_pretrained(
        Path(__file__).parent / "dummy-chronos2-model", device_map="cpu", dtype=dtype
    )
    context = 10 * torch.rand(size=(4, 3, 16)) + 10
    context = context.to(dtype=input_dtype)
    expected_num_quantiles = len(pipeline.quantiles)

    # input: tensor of shape (batch_size, n_variates, context_length)

    quantiles = pipeline.predict(context, prediction_length=7)
    for quantiles_item in quantiles:
        validate_tensor(quantiles_item, (3, expected_num_quantiles, 7), dtype=torch.float32)


@pytest.mark.parametrize(
    "inputs, expected_output_shapes",
    [
        # NOTE: d_model for the dummy model is 6
        # Homogenous univariate task
        (torch.rand(4, 1, 16), [(1, 3, 6)] * 4),
        # Homogenous multivariate task
        (torch.rand(4, 3, 37), [(3, 5, 6)] * 4),
        # Heterogenous tasks with different history lengths
        (
            [torch.rand(100), torch.rand(2, 150), torch.rand(120)],
            [(1, 12, 6), (2, 12, 6), (1, 12, 6)],
        ),
    ],
)
def test_when_input_is_valid_then_pipeline_can_embed(pipeline, inputs, expected_output_shapes):
    embeds, loc_scales = pipeline.embed(inputs)

    assert (
        isinstance(embeds, list)
        and len(embeds) == len(expected_output_shapes)
        and len(loc_scales) == len(expected_output_shapes)
    )
    for embed, loc_scale, expected_shape in zip(embeds, loc_scales, expected_output_shapes):
        validate_tensor(embed, expected_shape, dtype=torch.float32)
        validate_tensor(loc_scale[0], (expected_shape[0], 1), dtype=torch.float32)
        validate_tensor(loc_scale[1], (expected_shape[0], 1), dtype=torch.float32)


@pytest.mark.parametrize(
    "task_kwargs",
    [
        {"dataset_path": "autogluon/chronos_datasets", "dataset_config": "monash_m1_yearly", "horizon": 8},
        {
            "dataset_path": "autogluon/chronos_datasets",
            "dataset_config": "monash_m1_yearly",
            "horizon": 8,
            "eval_metric": "WQL",
            "quantile_levels": [0.1, 0.2],
        },
        {
            "dataset_path": "autogluon/fev_datasets",
            "dataset_config": "ETT_1H",
            "horizon": 27,
            "target": ["HULL", "HUFL", "OT"],
        },
        {
            "dataset_path": "autogluon/fev_datasets",
            "dataset_config": "ETT_1H",
            "horizon": 34,
            "target": "OT",
            "past_dynamic_columns": ["HULL", "HUFL"],
        },
        {
            "dataset_path": "autogluon/fev_datasets",
            "dataset_config": "ETT_1H",
            "horizon": 34,
            "target": "OT",
            "past_dynamic_columns": ["HULL", "HUFL"],
            "known_dynamic_columns": ["LULL"],
        },
    ],
)
def test_pipeline_can_evaluate_on_dummy_fev_task(pipeline, task_kwargs):
    task = fev.Task(**task_kwargs)
    predictions_per_window, inference_time_s = pipeline.predict_fev(task)

    assert isinstance(inference_time_s, float)
    assert isinstance(predictions_per_window, list) and all(
        isinstance(pred, datasets.DatasetDict) for pred in predictions_per_window
    )

    eval_summary = task.evaluation_summary(predictions_per_window, model_name="chronos-2")
    assert isinstance(eval_summary["test_error"], float)


@pytest.mark.parametrize(
    "context_setup, future_setup",
    [
        # Targets only
        ({}, None),
        # Multiple targets with different context lengths
        ({"target_cols": ["sales", "revenue", "profit"], "n_points": [10, 17]}, None),
        # With past covariates
        ({"covariates": ["cov1"]}, None),
        # With future covariates
        ({"covariates": ["cov1"]}, {"covariates": ["cov1"]}),
        # With past-only and future covariates
        ({"covariates": ["cov1", "cov2"]}, {"covariates": ["cov1"]}),
        # With past-only and future covariates and different series order
        (
            {"series_ids": ["B", "C", "A", "Z"], "n_points": [10, 20, 100, 256], "covariates": ["cov1", "cov2"]},
            {"series_ids": ["B", "C", "A", "Z"], "covariates": ["cov1"]},
        ),
    ],
)
@pytest.mark.parametrize("freq", ["s", "min", "30min", "h", "D", "W", "ME", "QE", "YE"])
@pytest.mark.parametrize("prediction_length", [1, 4])
@pytest.mark.parametrize("validate_inputs", [True, False])
def test_predict_df_works_for_valid_inputs(
    pipeline, context_setup, future_setup, freq, validate_inputs, prediction_length
):
    df = create_df(**context_setup, freq=freq)
    forecast_start_times = get_forecast_start_times(df, freq)
    if future_setup:
        series_ids = future_setup.get("series_ids", ["A", "B"])
        future_setup_with_n_points = {**future_setup, "n_points": [prediction_length] * len(series_ids)}
        future_df = create_future_df(forecast_start_times, **future_setup_with_n_points, freq=freq)
    else:
        future_df = None

    series_ids = context_setup.get("series_ids", ["A", "B"])
    target_columns = context_setup.get("target_cols", ["target"])
    n_series = len(series_ids)
    n_targets = len(target_columns)
    result = pipeline.predict_df(
        df,
        future_df=future_df,
        target=target_columns,
        prediction_length=prediction_length,
        validate_inputs=validate_inputs,
    )

    expected_rows = n_series * n_targets * prediction_length
    assert len(result) == expected_rows
    assert "item_id" in result.columns and np.all(
        result["item_id"].to_numpy() == np.array(series_ids).repeat(n_targets * prediction_length)
    )
    assert "target_name" in result.columns and np.all(
        result["target_name"].to_numpy() == np.tile(np.array(target_columns).repeat(prediction_length), n_series)
    )
    assert "timestamp" in result.columns and np.all(
        result.groupby("item_id")["timestamp"].min().to_numpy() == pd.to_datetime(forecast_start_times).to_numpy()
    )
    assert "predictions" in result.columns
    assert all(str(q) in result.columns for q in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


@pytest.mark.parametrize(
    "context_data, error_match",
    [
        # Missing timestamp column
        ({"item_id": ["A"], "target": [1.0]}, "df does not contain all"),
        # Too few points to infer a frequency, and no explicit freq provided
        ({"item_id": ["A"], "timestamp": ["2023-01-01"], "target": [1.0]}, "Could not infer frequency"),
    ],
)
def test_predict_df_df_validation_errors(pipeline, context_data, error_match):
    df = pd.DataFrame(context_data)

    with pytest.raises(ValueError, match=error_match):
        pipeline.predict_df(df)


def test_predict_df_accepts_short_series_with_explicit_freq(pipeline):
    """Series with fewer than 3 points are allowed as long as the frequency can be determined."""
    df = pd.DataFrame(
        {
            "item_id": ["A", "A", "B"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-01"],
            "target": [1.0, 2.0, 3.0],
        }
    )

    result = pipeline.predict_df(df, prediction_length=2, freq="D", validate_inputs=False)

    assert set(result["item_id"]) == {"A", "B"}
    assert len(result) == 2 * 2  # two items, prediction_length=2


@pytest.mark.parametrize(
    "future_data, error_match",
    [
        # Missing timestamp column
        ({"item_id": ["A"], "cov1": [1.0]}, "future_df does not contain all"),
        # target in future_df
        (
            {"item_id": ["A"], "timestamp": ["2023-01-01"], "cov1": [1.0], "target": [1.0]},
            "future_df cannot contain target",
        ),
        # Extra columns in future_df
        (
            {"item_id": ["A"], "timestamp": ["2023-01-01"], "cov1": [1.0], "cov2": [1.0]},
            "future_df cannot contain columns not present",
        ),
    ],
)
def test_predict_df_future_df_validation_errors(pipeline, future_data, error_match):
    df = create_df(series_ids=["A", "B"], covariates=["cov1"], freq="h")
    future_df = pd.DataFrame(future_data)
    with pytest.raises(ValueError, match=error_match):
        pipeline.predict_df(df, future_df=future_df)


@pytest.mark.parametrize("categories", [None, ["Z", "A", "B"]])
@pytest.mark.parametrize("freq", [None, "h"])
def test_predict_df_with_categorical_item_ids_matches_object_ids(pipeline, categories, freq):
    # B comes first in the rows and is shorter. With a categorical id column the series boundaries
    # used to follow the category order: frequency inference failed, and with an explicit freq the
    # series were silently mixed up.
    df = create_df(series_ids=["B", "A"], n_points=[10, 15], freq="h")
    expected = pipeline.predict_df(df, prediction_length=3, freq=freq)

    df["item_id"] = pd.Categorical(df["item_id"], categories=categories)
    result = pipeline.predict_df(df, prediction_length=3, freq=freq)
    pd.testing.assert_frame_equal(result.astype({"item_id": str}), expected.astype({"item_id": str}))


@pytest.mark.parametrize("tz", ["UTC", "Europe/Berlin"])
def test_predict_df_with_tz_aware_timestamps_matches_naive_timestamps(pipeline, tz):
    df = create_df(series_ids=["B", "A"], n_points=[10, 15], covariates=["cov"], freq="h")
    future_df = create_future_df(
        get_forecast_start_times(df, freq="h"), series_ids=["A", "B"], n_points=[3, 3], covariates=["cov"], freq="h"
    )
    expected = pipeline.predict_df(df, future_df=future_df, prediction_length=3)

    df["timestamp"] = df["timestamp"].dt.tz_localize(tz)
    future_df["timestamp"] = future_df["timestamp"].dt.tz_localize(tz)
    result = pipeline.predict_df(df, future_df=future_df, prediction_length=3)

    expected["timestamp"] = expected["timestamp"].dt.tz_localize(tz)
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("validate_inputs", [True, False])
def test_predict_df_with_non_uniform_timestamps_raises_error(pipeline, validate_inputs):
    df = create_df()
    # Make timestamps non-uniform for series A (first series)
    df.loc[df["item_id"] == "A", "timestamp"] = [
        "2023-01-01",
        "2023-01-02",
        "2023-01-04",
        "2023-01-05",
        "2023-01-06",
        "2023-01-07",
        "2023-01-08",
        "2023-01-09",
        "2023-01-10",
        "2023-01-11",
    ]

    with pytest.raises((ValueError, AssertionError), match="not infer frequency"):
        pipeline.predict_df(df, validate_inputs=validate_inputs)


def test_predict_df_with_inconsistent_frequencies_raises_error(pipeline):
    df = pd.DataFrame(
        {
            "item_id": ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"],
            "timestamp": [
                "2023-01-01",
                "2023-01-02",
                "2023-01-03",
                "2023-01-04",
                "2023-01-05",
                "2023-01-01",
                "2023-02-01",
                "2023-03-01",
                "2023-04-01",
                "2023-05-01",
            ],
            "target": [1.0] * 10,
        }
    )

    with pytest.raises(ValueError, match="same frequency"):
        pipeline.predict_df(df)


def test_predict_df_with_future_df_missing_series_raises_error(pipeline):
    df = create_df(series_ids=["A", "B"], covariates=["cov1"])
    future_df = create_future_df(
        get_forecast_start_times(df), series_ids=["A"], covariates=["cov1"]
    )  # Missing Bs=["cov1"])  # Missing B

    with pytest.raises(ValueError, match="same time series IDs"):
        pipeline.predict_df(df, future_df=future_df)


def test_predict_df_with_future_df_with_different_freq_raises_error(pipeline):
    df = create_df(series_ids=["A", "B"], covariates=["cov1"], freq="h")
    future_df = create_future_df(
        get_forecast_start_times(df), series_ids=["A", "B"], n_points=[3, 3], covariates=["cov1"], freq="D"
    )

    with pytest.raises(ValueError, match="future_df timestamps do not match"):
        pipeline.predict_df(df, future_df=future_df, prediction_length=3)


def test_predict_df_with_future_df_with_different_lengths_raises_error(pipeline):
    df = create_df(series_ids=["A", "B"], covariates=["cov1"])
    future_df = create_future_df(
        get_forecast_start_times(df), series_ids=["A", "B"], n_points=[3, 7], covariates=["cov1"]
    )

    with pytest.raises(ValueError, match="future_df must contain prediction"):
        pipeline.predict_df(df, future_df=future_df, prediction_length=3)


def test_predict_df_matches_manual_preprocess_path(pipeline):
    """predict_df must produce the same output as manually preprocessing the df with
    from_data_frame + make_future_df and assembling the result (multi-target, numeric +
    categorical covariates)."""
    freq = "h"
    prediction_length = 4
    quantile_levels = [0.1, 0.5, 0.9]
    target_columns = ["sales", "revenue"]

    df = create_df(
        series_ids=["B", "A", "C"],
        n_points=[12, 20, 15],
        target_cols=target_columns,
        covariates=["temp", "promo"],  # temp: past+future numeric; promo: past-only
        freq=freq,
    )
    # Make `promo` categorical (numpy str), exercising the categorical encoding path.
    rng = np.random.RandomState(0)
    df["promo"] = rng.choice(["lo", "hi"], size=len(df))

    forecast_start_times = get_forecast_start_times(df, freq)
    future_df = create_future_df(
        forecast_start_times,
        series_ids=["B", "A", "C"],
        n_points=[prediction_length] * 3,
        covariates=["temp"],
        freq=freq,
    )

    result = pipeline.predict_df(
        df,
        future_df=future_df,
        target=target_columns,
        prediction_length=prediction_length,
        quantile_levels=quantile_levels,
    )

    # Reconstruct the expected output manually via the public preprocessing helpers.
    inputs = from_data_frame(
        df=df,
        future_df=future_df,
        target_columns=target_columns,
        prediction_length=prediction_length,
    )
    quantiles, mean = pipeline.predict_quantiles(
        inputs=inputs,
        prediction_length=prediction_length,
        quantile_levels=quantile_levels,
        limit_prediction_length=False,
    )
    quantiles_np = torch.stack(quantiles).numpy()
    mean_np = torch.stack(mean).numpy()

    n_inputs = len(inputs)
    n_variates = len(target_columns)
    # Both from_data_frame and make_future_df work on the normalized (first-appearance order) df.
    future = make_future_df(normalize_df(df), prediction_length, freq=freq)
    # `future` has prediction_length rows per item; repeat each item's block once per target column.
    item_rows = np.arange(len(future)).reshape(n_inputs, prediction_length)
    expected = future.iloc[np.repeat(item_rows, n_variates, axis=0).ravel()].reset_index(drop=True)
    expected["target_name"] = np.tile(np.repeat(target_columns, prediction_length), n_inputs)
    expected["predictions"] = mean_np.ravel()
    quantiles_flat = quantiles_np.reshape(-1, len(quantile_levels))
    for q_idx, q_level in enumerate(quantile_levels):
        expected[str(q_level)] = quantiles_flat[:, q_idx]

    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "context_setup, future_setup",
    [
        # Targets only
        ({}, None),
        # Multiple targets with different context lengths
        ({"target_cols": ["sales", "revenue", "profit"], "n_points": [10, 17]}, None),
        # With past covariates
        ({"covariates": ["cov1"]}, None),
        # With future covariates
        ({"covariates": ["cov1"]}, {"covariates": ["cov1"]}),
        # With past-only and future covariates
        ({"covariates": ["cov1", "cov2"]}, {"covariates": ["cov1"]}),
        # With past-only and future covariates and different series order
        (
            {"series_ids": ["B", "C", "A", "Z"], "n_points": [10, 20, 100, 256], "covariates": ["cov1", "cov2"]},
            {"series_ids": ["B", "C", "A", "Z"], "covariates": ["cov1"]},
        ),
    ],
)
@pytest.mark.parametrize("prediction_length", [1, 4])
def test_predict_df_outputs_different_results_with_cross_learning_enabled(
    pipeline, context_setup, future_setup, prediction_length
):
    freq = "h"
    df = create_df(**context_setup, freq=freq)
    forecast_start_times = get_forecast_start_times(df, freq)
    if future_setup:
        series_ids = future_setup.get("series_ids", ["A", "B"])
        future_setup_with_n_points = {**future_setup, "n_points": [prediction_length] * len(series_ids)}
        future_df = create_future_df(forecast_start_times, **future_setup_with_n_points, freq=freq)
    else:
        future_df = None

    series_ids = context_setup.get("series_ids", ["A", "B"])
    target_columns = context_setup.get("target_cols", ["target"])
    result_with_cross_learning = pipeline.predict_df(
        df,
        future_df=future_df,
        target=target_columns,
        prediction_length=prediction_length,
        cross_learning=True,
    )
    result_without_cross_learning = pipeline.predict_df(
        df,
        future_df=future_df,
        target=target_columns,
        prediction_length=prediction_length,
        cross_learning=False,
    )

    assert not np.array_equal(result_with_cross_learning["predictions"], result_without_cross_learning["predictions"])


@pytest.mark.parametrize(
    "inputs, prediction_length, expected_output_shapes",
    [
        # Homogenous univariate task
        (torch.rand(4, 1, 16), 7, [(1, DEFAULT_MODEL_NUM_QUANTILES, 7)] * 4),
        # Homogenous multivariate task
        (torch.rand(4, 3, 37), 27, [(3, DEFAULT_MODEL_NUM_QUANTILES, 27)] * 4),
        # Heterogenous tasks with different history lengths
        (
            [torch.rand(100), torch.rand(2, 150), torch.rand(120)],
            68,
            [
                (1, DEFAULT_MODEL_NUM_QUANTILES, 68),
                (2, DEFAULT_MODEL_NUM_QUANTILES, 68),
                (1, DEFAULT_MODEL_NUM_QUANTILES, 68),
            ],
        ),
        # Homogenous list of dicts with target, past-only and known future covariates
        (
            [
                {
                    "target": torch.rand(10),
                    "past_covariates": {"feat_1": torch.rand(10), "feat_2": torch.rand(10)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(99),
                    "past_covariates": {"feat_1": torch.rand(99), "feat_2": torch.rand(99)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(17),
                    "past_covariates": {"feat_1": torch.rand(17), "feat_2": torch.rand(17)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
            ],
            15,
            [(1, DEFAULT_MODEL_NUM_QUANTILES, 15)] * 3,
        ),
        # Homogenous list of dicts with categorical covariates and known-future values
        (
            [
                {
                    "target": np.random.rand(400),
                    "past_covariates": {
                        "numeric_covariate_1": np.random.rand(400),
                        "numeric_covariate_2": np.random.rand(400),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=400),
                    },
                    "future_covariates": {
                        "numeric_covariate_1": np.random.rand(200),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=200),
                    },
                },
                {
                    "target": np.random.rand(400),
                    "past_covariates": {
                        "numeric_covariate_1": np.random.rand(400),
                        "numeric_covariate_2": np.random.rand(400),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=400),
                    },
                    "future_covariates": {
                        "numeric_covariate_1": np.random.rand(200),
                        "cat_covariate": np.random.choice(["A", "B", "C", "D", "E"], size=200),
                    },
                },
            ],
            200,
            [(1, DEFAULT_MODEL_NUM_QUANTILES, 200)] * 2,
        ),
    ],
)
@pytest.mark.parametrize("finetune_mode", ["full", "lora"])
def test_when_input_is_valid_then_pipeline_can_be_finetuned(
    pipeline, inputs, prediction_length, expected_output_shapes, finetune_mode
):
    # Get outputs before fine-tuning
    orig_outputs_before = pipeline.predict(inputs, prediction_length=prediction_length)
    ft_pipeline = pipeline.fit(
        inputs,
        prediction_length=prediction_length,
        num_steps=5,
        min_past=1,
        batch_size=32,
        finetune_mode=finetune_mode,
        # LoRA starts as a no-op, so the default 1e-6 moves the outputs by less than allclose can see
        learning_rate=1e-3,
    )
    # Get outputs from fine-tuned pipeline
    ft_outputs = ft_pipeline.predict(inputs, prediction_length=prediction_length)
    # Get outputs from original pipeline after fine-tuning
    orig_outputs_after = pipeline.predict(inputs, prediction_length=prediction_length)

    # Check output shapes are correct and output is different from the pretrained model outputs
    assert isinstance(ft_outputs, list) and len(ft_outputs) == len(expected_output_shapes)
    for orig_out_before, finetuned_out, orig_out_after, expected_shape in zip(
        orig_outputs_before, ft_outputs, orig_outputs_after, expected_output_shapes
    ):
        validate_tensor(finetuned_out, expected_shape, dtype=torch.float32)
        assert torch.allclose(orig_out_before, orig_out_after)
        assert not torch.allclose(orig_out_before, finetuned_out)
        assert not torch.isnan(finetuned_out).any()


@pytest.mark.parametrize(
    "inputs, prediction_length, expected_output_shapes",
    [
        # Homogenous list of dicts with target, past-only and known future covariates
        (
            [
                {
                    "target": torch.rand(10),
                    "past_covariates": {"feat_1": torch.rand(10), "feat_2": torch.rand(10)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(99),
                    "past_covariates": {"feat_1": torch.rand(99), "feat_2": torch.rand(99)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(17),
                    "past_covariates": {"feat_1": torch.rand(17), "feat_2": torch.rand(17)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
            ],
            15,
            [(1, DEFAULT_MODEL_NUM_QUANTILES, 15)] * 3,
        )
    ],
)
def test_pipeline_can_be_finetuned_with_validation(pipeline, inputs, prediction_length, expected_output_shapes):
    # Get outputs before fine-tuning
    orig_outputs_before = pipeline.predict(inputs, prediction_length=prediction_length)
    ft_pipeline = pipeline.fit(
        inputs,
        prediction_length=prediction_length,
        validation_inputs=inputs,
        num_steps=20,
        min_past=1,
        eval_steps=10,
        logging_steps=10,
        batch_size=32,
    )
    # Get outputs from fine-tuned pipeline
    ft_outputs = ft_pipeline.predict(inputs, prediction_length=prediction_length)
    # Get outputs from original pipeline after fine-tuning
    orig_outputs_after = pipeline.predict(inputs, prediction_length=prediction_length)

    # Check output shapes are correct and output is different from the pretrained model outputs
    assert isinstance(ft_outputs, list) and len(ft_outputs) == len(expected_output_shapes)
    for orig_out_before, finetuned_out, orig_out_after, expected_shape in zip(
        orig_outputs_before, ft_outputs, orig_outputs_after, expected_output_shapes
    ):
        validate_tensor(finetuned_out, expected_shape, dtype=torch.float32)
        assert torch.allclose(orig_out_before, orig_out_after)
        assert not torch.allclose(orig_out_before, finetuned_out)
        assert not torch.isnan(finetuned_out).any()


@pytest.mark.parametrize(
    "inputs, prediction_length, expected_output_shapes",
    [
        # Homogenous list of dicts with target, past-only and known future covariates
        (
            [
                {
                    "target": torch.rand(10),
                    "past_covariates": {"feat_1": torch.rand(10), "feat_2": torch.rand(10)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(99),
                    "past_covariates": {"feat_1": torch.rand(99), "feat_2": torch.rand(99)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(17),
                    "past_covariates": {"feat_1": torch.rand(17), "feat_2": torch.rand(17)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
            ],
            15,
            [(1, DEFAULT_MODEL_NUM_QUANTILES, 15)] * 3,
        )
    ],
)
@pytest.mark.parametrize("ft_future_values", [None, np.array([]), torch.zeros(0)])
def test_pipeline_can_be_finetuned_with_empty_future_covariates(
    pipeline, inputs, prediction_length, expected_output_shapes, ft_future_values
):
    # Get outputs before fine-tuning
    orig_outputs_before = pipeline.predict(inputs, prediction_length=prediction_length)
    # Replace future covariates with ft_future_values
    ft_inputs = deepcopy(inputs)
    for idx, task in enumerate(inputs):
        for key in task["future_covariates"]:
            ft_inputs[idx]["future_covariates"][key] = ft_future_values

    ft_pipeline = pipeline.fit(
        ft_inputs,
        prediction_length=prediction_length,
        validation_inputs=ft_inputs,
        num_steps=20,
        min_past=1,
        eval_steps=10,
        logging_steps=10,
        batch_size=32,
    )
    # Get outputs from fine-tuned pipeline
    ft_outputs = ft_pipeline.predict(inputs, prediction_length=prediction_length)
    # Get outputs from original pipeline after fine-tuning
    orig_outputs_after = pipeline.predict(inputs, prediction_length=prediction_length)

    # Check output shapes are correct and output is different from the pretrained model outputs
    assert isinstance(ft_outputs, list) and len(ft_outputs) == len(expected_output_shapes)
    for orig_out_before, finetuned_out, orig_out_after, expected_shape in zip(
        orig_outputs_before, ft_outputs, orig_outputs_after, expected_output_shapes
    ):
        validate_tensor(finetuned_out, expected_shape, dtype=torch.float32)
        assert torch.allclose(orig_out_before, orig_out_after)
        assert not torch.allclose(orig_out_before, finetuned_out)
        assert not torch.isnan(finetuned_out).any()


@pytest.mark.parametrize(
    "inputs, prediction_length",
    [
        # Homogenous univariate task
        (torch.rand(4, 1, 16), 10),
        # Homogenous multivariate task
        (torch.rand(4, 3, 37), 27),
        # Homogenous list of dicts with target, past-only and known future covariates
        (
            [
                {
                    "target": torch.rand(10),
                    "past_covariates": {"feat_1": torch.rand(10), "feat_2": torch.rand(10)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(29),
                    "past_covariates": {"feat_1": torch.rand(29), "feat_2": torch.rand(29)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
                {
                    "target": torch.rand(17),
                    "past_covariates": {"feat_1": torch.rand(17), "feat_2": torch.rand(17)},
                    "future_covariates": {"feat_1": torch.rand(15)},
                },
            ],
            15,
        ),
    ],
)
def test_when_input_time_series_are_too_short_then_finetuning_raises_error(pipeline, inputs, prediction_length):
    with pytest.raises(ValueError, match="The dataset is empty after filtering"):
        pipeline.fit(
            inputs, prediction_length=prediction_length, num_steps=5, min_past=prediction_length, batch_size=32
        )


@pytest.mark.parametrize(
    "context_setup, future_setup",
    [
        # Targets only
        ({}, None),
        # Multiple targets with different context lengths
        ({"target_cols": ["sales", "revenue", "profit"], "n_points": [10, 17]}, None),
        # With past covariates
        ({"covariates": ["cov1"]}, None),
        # With future covariates
        ({"covariates": ["cov1"]}, {"covariates": ["cov1"]}),
        # With past-only and future covariates
        ({"covariates": ["cov1", "cov2"]}, {"covariates": ["cov1"]}),
        # With past-only and future covariates and different series order
        (
            {"series_ids": ["B", "C", "A", "Z"], "n_points": [10, 20, 100, 256], "covariates": ["cov1", "cov2"]},
            {"series_ids": ["B", "C", "A", "Z"], "covariates": ["cov1"]},
        ),
    ],
)
@pytest.mark.parametrize("freq", ["h", "D", "ME"])
def test_two_step_finetuning_with_df_input_works(pipeline, context_setup, future_setup, freq):
    prediction_length = 3
    df = create_df(**context_setup, freq=freq)
    forecast_start_times = get_forecast_start_times(df, freq)
    if future_setup:
        series_ids = future_setup.get("series_ids", ["A", "B"])
        future_setup_with_n_points = {**future_setup, "n_points": [prediction_length] * len(series_ids)}
        future_df = create_future_df(forecast_start_times, **future_setup_with_n_points, freq=freq)
    else:
        future_df = None

    series_ids = context_setup.get("series_ids", ["A", "B"])
    target_columns = context_setup.get("target_cols", ["target"])
    n_series = len(series_ids)
    n_targets = len(target_columns)

    # Get predictions from the pretrained model
    orig_result_before = pipeline.predict_df(
        df, future_df=future_df, target=target_columns, prediction_length=prediction_length
    )

    # Convert df inputs to the preprocessed inputs expected by finetune
    inputs = from_data_frame(
        df,
        future_df=future_df,
        id_column="item_id",
        timestamp_column="timestamp",
        target_columns=target_columns,
        prediction_length=prediction_length,
    )
    # Finetune the model
    ft_pipeline = pipeline.fit(inputs, prediction_length=prediction_length, num_steps=5, min_past=1, batch_size=32)
    # Predict with fine-tuned model
    result = ft_pipeline.predict_df(
        df, future_df=future_df, target=target_columns, prediction_length=prediction_length
    )
    # Get predictions from the original pipeline again
    orig_result_after = pipeline.predict_df(
        df, future_df=future_df, target=target_columns, prediction_length=prediction_length
    )

    # Check predictions from the fine-tuned model are valid
    expected_rows = n_series * n_targets * prediction_length
    assert len(result) == expected_rows
    assert "item_id" in result.columns and np.all(
        result["item_id"].to_numpy() == np.array(series_ids).repeat(n_targets * prediction_length)
    )
    assert "target_name" in result.columns and np.all(
        result["target_name"].to_numpy() == np.tile(np.array(target_columns).repeat(prediction_length), n_series)
    )
    assert "timestamp" in result.columns and np.all(
        result.groupby("item_id")["timestamp"].min().to_numpy() == pd.to_datetime(forecast_start_times).to_numpy()
    )
    assert "predictions" in result.columns
    assert all(str(q) in result.columns for q in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

    # Check predictions from the original pipeline are the same before and after fine-tuning
    assert np.allclose(orig_result_before["predictions"].to_numpy(), orig_result_after["predictions"].to_numpy())

    # Check predictions from the fine-tuned model are different from the original predictions
    assert not np.allclose(orig_result_before["predictions"].to_numpy(), result["predictions"].to_numpy())


def test_when_predict_df_called_with_timeout_callback_then_timeout_error_is_raised(pipeline):
    num_series = 1000
    large_df = create_df(series_ids=[j for j in range(num_series)], n_points=[2048] * num_series)
    with pytest.raises(TimeoutError, match="time limit exceeded"):
        pipeline.predict_df(
            large_df,
            prediction_length=48,
            after_batch=timeout_callback(0.1),
        )


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_pipeline_works_with_different_attention_implementations(attn_implementation):
    """Test that the pipeline works with different attention implementations."""
    # Load the dummy model
    model_path = Path(__file__).parent / "dummy-chronos2-model"

    # Load with specified attention implementation
    pipeline = BaseChronosPipeline.from_pretrained(
        model_path, device_map="cpu", attn_implementation=attn_implementation
    )

    # Verify the config has the correct attention implementation
    assert pipeline.model.config._attn_implementation == attn_implementation

    # Test prediction with simple input
    inputs = torch.rand(2, 1, 16)
    prediction_length = 7

    outputs = pipeline.predict(inputs, prediction_length=prediction_length)

    # Check outputs are valid
    assert isinstance(outputs, list) and len(outputs) == 2
    for out in outputs:
        validate_tensor(out, (1, DEFAULT_MODEL_NUM_QUANTILES, 7), dtype=torch.float32)


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("output_attentions", [False, True])
def test_attention_implementations_with_output_attentions(attn_implementation, output_attentions):
    """Test that attention implementations handle output_attentions correctly."""
    # Create config with specified attention implementation
    config = Chronos2CoreConfig(
        d_model=128,
        d_kv=32,
        num_heads=4,
        dropout_rate=0.1,
        attn_implementation=attn_implementation,
    )

    # Create MHA layer
    mha = MHA(config, use_rope=True)
    mha.eval()

    # Create dummy inputs
    batch_size = 2
    seq_len = 10
    hidden_states = torch.randn(batch_size, seq_len, config.d_model)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    mask = torch.zeros(batch_size, config.num_heads, seq_len, seq_len)

    # Test forward pass
    output = mha(
        hidden_states=hidden_states,
        mask=mask,
        position_ids=position_ids,
        output_attentions=output_attentions,
    )

    # Check output shape
    assert output.hidden_states.shape == (batch_size, seq_len, config.d_model)

    # Check attention weights - should only be returned when output_attentions=True
    if output_attentions:
        assert output.attn_weights is not None
        assert output.attn_weights.shape == (batch_size, config.num_heads, seq_len, seq_len)
    else:
        # SDPA doesn't return weights
        if attn_implementation == "sdpa":
            assert output.attn_weights is None


def test_eager_and_sdpa_produce_identical_outputs(pipeline):
    """Test that eager and SDPA implementations produce identical outputs on full pipeline."""
    # Reload pipeline with SDPA
    model_path = Path(__file__).parent / "dummy-chronos2-model"
    pipeline_sdpa = BaseChronosPipeline.from_pretrained(
        model_path, device_map="cpu", attn_implementation="sdpa", dtype=torch.float32
    )

    # Note: the original pipeline fixture uses default attn_implementation which should be sdpa
    # Force eager for comparison
    pipeline_eager = BaseChronosPipeline.from_pretrained(
        model_path, device_map="cpu", attn_implementation="eager", dtype=torch.float32
    )

    # Test 1: Simple univariate input
    inputs_simple = torch.rand(2, 1, 16)
    prediction_length = 7

    with torch.no_grad():
        outputs_eager = pipeline_eager.predict(inputs_simple, prediction_length=prediction_length)
        outputs_sdpa = pipeline_sdpa.predict(inputs_simple, prediction_length=prediction_length)

    # Verify outputs match exactly
    assert len(outputs_eager) == len(outputs_sdpa)
    for out_eager, out_sdpa in zip(outputs_eager, outputs_sdpa):
        # Should match exactly or very close (numerical precision)
        assert torch.allclose(out_eager, out_sdpa, atol=1e-5, rtol=1e-4)

    # Test 2: Multivariate inputs with covariates to test group attention
    inputs_grouped = [
        {
            "target": np.random.randn(2, 36),
            "past_covariates": {
                "temperature": np.random.randn(36),
                "weather_type": np.random.choice(["sunny", "cloudy", "rainy"], size=36),
            },
            "future_covariates": {
                "temperature": np.random.randn(prediction_length),
                "weather_type": np.random.choice(["sunny", "cloudy", "rainy"], size=prediction_length),
            },
        }
        for _ in range(5)
    ]

    with torch.no_grad():
        outputs_eager_grouped = pipeline_eager.predict(inputs_grouped, prediction_length=prediction_length)
        outputs_sdpa_grouped = pipeline_sdpa.predict(inputs_grouped, prediction_length=prediction_length)

    # Verify outputs match for grouped inputs
    assert len(outputs_eager_grouped) == len(outputs_sdpa_grouped)
    for out_eager, out_sdpa in zip(outputs_eager_grouped, outputs_sdpa_grouped):
        # Should match exactly or very close (numerical precision)
        assert torch.allclose(out_eager, out_sdpa, atol=1e-5, rtol=1e-4)


def test_pipeline_can_be_finetuned_with_preprocessed_hf_dataset(pipeline):
    """Test that fine-tuning works with preprocessed inputs from a HuggingFace Dataset."""
    from chronos.chronos2.preprocess import from_list_of_dicts

    prediction_length = 8
    raw_inputs = [{"target": torch.rand(20)}, {"target": torch.rand(25)}, {"target": torch.rand(30)}]

    # Preprocess and convert to HF Dataset (simulating Arrow-based lazy loading)
    prepared_tasks = from_list_of_dicts(raw_inputs, prediction_length=prediction_length)
    hf_dataset = datasets.Dataset.from_list(prepared_tasks).with_format("torch")

    # Fine-tune with preprocessed inputs (auto-detected from the PreparedInput schema)
    ft_pipeline = pipeline.fit(hf_dataset, prediction_length=prediction_length, num_steps=5, min_past=1, batch_size=32)

    # Verify fine-tuned model can predict
    ft_outputs = ft_pipeline.predict(raw_inputs, prediction_length=prediction_length)
    assert len(ft_outputs) == len(raw_inputs)
    for ft_out in ft_outputs:
        assert ft_out.shape == (1, DEFAULT_MODEL_NUM_QUANTILES, prediction_length)
        assert not torch.isnan(ft_out).any()


class _CountingSequence:
    def __init__(self, n_items: int, context_length: int) -> None:
        self._n_items = n_items
        self._context_length = context_length
        self.access_count = 0

    def __len__(self) -> int:
        return self._n_items

    def __getitem__(self, idx: int) -> dict:
        if not 0 <= idx < self._n_items:
            raise IndexError(idx)
        self.access_count += 1
        return {
            "context": torch.rand(1, self._context_length),
            "future_covariates": torch.zeros(1, 0),
            "n_targets": 1,
            "n_covariates": 0,
            "n_future_covariates": 0,
        }


def test_train_dataset_does_not_materialize_lazy_inputs():
    n_items, batch_size, num_steps = 10_000, 4, 5
    src = _CountingSequence(n_items, context_length=64)

    dataset = Chronos2Dataset(
        inputs=src,
        context_length=512,
        prediction_length=8,
        batch_size=batch_size,
        output_patch_size=16,
        mode=DatasetMode.TRAIN,
    )

    it = iter(dataset)
    for _ in range(num_steps):
        next(it)

    assert src.access_count <= 5 * num_steps * batch_size


def test_train_dataset_raises_when_all_lazy_inputs_too_short():
    prediction_length, min_past = 8, 4
    src = _CountingSequence(16, context_length=min_past + prediction_length - 1)

    dataset = Chronos2Dataset(
        inputs=src,
        context_length=512,
        prediction_length=prediction_length,
        batch_size=4,
        output_patch_size=16,
        min_past=min_past,
        mode=DatasetMode.TRAIN,
    )

    src.access_count = 0
    with pytest.raises(ValueError, match="at least"):
        next(iter(dataset))

    assert src.access_count == MAX_REJECTED_SAMPLES


def test_validation_dataset_filters_too_short_preprocessed_inputs():
    prediction_length, min_past = 8, 4
    inputs = [
        {
            "context": torch.rand(1, 64),
            "future_covariates": torch.zeros(1, 0),
            "n_targets": 1,
            "n_covariates": 0,
            "n_future_covariates": 0,
        },
        {
            "context": torch.rand(1, min_past + prediction_length - 1),
            "future_covariates": torch.zeros(1, 0),
            "n_targets": 1,
            "n_covariates": 0,
            "n_future_covariates": 0,
        },
        {
            "context": torch.rand(1, 64),
            "future_covariates": torch.zeros(1, 0),
            "n_targets": 1,
            "n_covariates": 0,
            "n_future_covariates": 0,
        },
    ]

    dataset = Chronos2Dataset(
        inputs=inputs,
        context_length=512,
        prediction_length=prediction_length,
        batch_size=1,
        output_patch_size=16,
        min_past=min_past,
        mode=DatasetMode.VALIDATION,
    )

    batches = list(dataset)
    assert len(batches) == 2
    for batch in batches:
        assert batch["future_target"].shape[-1] == prediction_length


def test_chronos2_trainer_get_eval_dataloader_respects_eval_dataset_argument(tmp_path):
    from transformers import TrainingArguments

    model = Chronos2Model(Chronos2CoreConfig.from_pretrained(DUMMY_MODEL_PATH))
    args = TrainingArguments(
        output_dir=str(tmp_path),
        per_device_eval_batch_size=2,
        prediction_loss_only=True,
        label_names=["future_target"],
        use_cpu=True,
        report_to="none",
    )
    default_eval = Chronos2Dataset(
        torch.randn(2, 1, 32),
        context_length=16,
        prediction_length=4,
        batch_size=2,
        output_patch_size=16,
        mode=DatasetMode.VALIDATION,
    )
    override_eval = Chronos2Dataset(
        torch.randn(3, 1, 32),
        context_length=16,
        prediction_length=4,
        batch_size=2,
        output_patch_size=16,
        mode=DatasetMode.VALIDATION,
    )

    # When trainer has no eval_dataset, passing eval_dataset directly should succeed
    trainer_no_default = Chronos2Trainer(model=model, args=args, train_dataset=None, eval_dataset=None)
    dl = trainer_no_default.get_eval_dataloader(override_eval)
    assert dl.dataset is override_eval
    assert len(list(dl)) == 2  # 3 series with batch_size=2 -> 2 batches

    # When trainer has an eval_dataset, passing another dataset should override self.eval_dataset
    trainer_with_default = Chronos2Trainer(model=model, args=args, train_dataset=None, eval_dataset=default_eval)
    dl_default = trainer_with_default.get_eval_dataloader()
    assert dl_default.dataset is default_eval
    dl_override = trainer_with_default.get_eval_dataloader(override_eval)
    assert dl_override.dataset is override_eval
    assert len(list(dl_override)) == 2

    # Named eval dataset lookup via dict eval_dataset (standard HF Trainer contract)
    trainer_dict = Chronos2Trainer(
        model=model, args=args, train_dataset=None, eval_dataset={"v1": default_eval, "v2": override_eval}
    )
    assert trainer_dict.get_eval_dataloader("v2").dataset is override_eval
    with pytest.raises(ValueError, match="Unknown eval dataset key"):
        trainer_dict.get_eval_dataloader("missing")

    # trainer.evaluate(eval_dataset=...) should evaluate on the passed dataset
    metrics = trainer_with_default.evaluate(eval_dataset=override_eval)
    assert "eval_loss" in metrics

    # Missing both argument and self.eval_dataset should still raise ValueError
    with pytest.raises(ValueError, match="eval_dataset"):
        trainer_no_default.get_eval_dataloader()
