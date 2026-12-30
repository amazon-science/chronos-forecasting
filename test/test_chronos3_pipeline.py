# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest
import torch

from chronos import BaseChronosPipeline, Chronos3Pipeline
from chronos.chronos3 import Chronos3Config, Chronos3Model, ForecastTexts, trend
from chronos.chronos3.pipeline import _is_daily_or_coarser

PATCH = 4
MAX_OUTPUT_PATCHES = 3
# the model's own forecast, without the default inference-time adjustments
RAW = dict(
    symmetric_averaging=False,
    context_upsampling=False,
    clip_nonnegative=False,
    snap_integers=False,
    nan_context_fallback=None,
)


def _config(**overrides) -> Chronos3Config:
    return Chronos3Config(
        d_model=32,
        d_kv=8,
        d_ff=48,
        num_layers=2,
        num_heads=4,
        chronos_config={
            "context_length": 32,
            "input_patch_size": PATCH,
            "input_patch_stride": PATCH,
            "output_patch_size": PATCH,
            "quantiles": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
            "max_output_patches": MAX_OUTPUT_PATCHES,
        },
        **overrides,
    )


@pytest.fixture(scope="module", params=["time_series", "text"])
def pipeline(request, tmp_path_factory) -> Chronos3Pipeline:
    torch.manual_seed(0)
    text_config = (
        {
            "embed_dim": 8,
            "embedding_model_id": "unused",
            "max_series_tokens": 4,
            "max_position_row_tokens": 2,
        }
        if request.param == "text"
        else None
    )
    path = tmp_path_factory.mktemp(request.param)
    Chronos3Model(_config(text_config=text_config, use_aggregation_head=True)).save_pretrained(path)
    loaded = BaseChronosPipeline.from_pretrained(path, device_map="cpu")
    assert isinstance(loaded, Chronos3Pipeline)
    return loaded


def test_predict_is_the_model_forecast(pipeline):
    inputs = [
        {
            "target": np.random.randn(2, 30),
            "past_covariates": {"x": np.random.randn(30)},
            "future_covariates": {"x": np.random.randn(6)},
        },
        {
            "target": np.random.randn(2, 18),
            "past_covariates": {"x": np.random.randn(18)},
            "future_covariates": {"x": np.random.randn(6)},
        },
    ]
    predictions = pipeline.predict(inputs, prediction_length=6, cross_learning=False, **RAW)
    assert [p.shape for p in predictions] == [(2, 11, 6), (2, 11, 6)]

    for item, prediction in zip(inputs, predictions):
        context = torch.tensor(np.vstack([item["target"], item["past_covariates"]["x"]]), dtype=torch.float32)
        future = torch.full((3, 2 * PATCH), torch.nan)
        future[2, :6] = torch.tensor(item["future_covariates"]["x"])
        with torch.no_grad():
            expected = pipeline.model(
                context, group_ids=torch.zeros(3, dtype=torch.long), future_covariates=future, num_output_patches=2
            ).quantile_preds[:2, :, :6]
        torch.testing.assert_close(prediction, expected)


@pytest.mark.parametrize("key", ["dtype", "torch_dtype"])
def test_from_pretrained_loads_the_requested_dtype(tmp_path, key):
    Chronos3Model(_config()).save_pretrained(tmp_path)
    pipeline = BaseChronosPipeline.from_pretrained(tmp_path, device_map="cpu", **{key: "bfloat16"})
    assert pipeline.model.encoder.block[0].layer[0].self_attention.q.weight.dtype == torch.bfloat16


def test_from_pretrained_defaults_to_float32_on_cpu(tmp_path):
    Chronos3Model(_config()).half().save_pretrained(tmp_path)
    pipeline = BaseChronosPipeline.from_pretrained(tmp_path, device_map="cpu")
    assert pipeline.model.encoder.block[0].layer[0].self_attention.q.weight.dtype == torch.float32


@pytest.fixture
def fresh_dynamo(monkeypatch):
    """Isolate a test that compiles: no compiled versions in or out, and the recompile limit restored."""
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", torch._dynamo.config.recompile_limit)
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("cross_learning", [True, False])  # False: the rows are their own groups
def test_compiled_forecast_is_the_eager_one(tmp_path, fresh_dynamo, cross_learning):
    torch.manual_seed(0)
    Chronos3Model(_config()).save_pretrained(tmp_path)
    pipeline = BaseChronosPipeline.from_pretrained(tmp_path, device_map="cpu")
    inputs = [np.random.randn(n) for n in (32, 20, 9, 1)]
    eager = pipeline.predict(inputs, prediction_length=6, cross_learning=cross_learning)
    compiled = pipeline.compile().predict(inputs, prediction_length=6, cross_learning=cross_learning)
    for a, b in zip(eager, compiled):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("cross_learning", [True, False])  # False: the graph of singleton groups
def test_compiled_pipeline_does_not_recompile(tmp_path, fresh_dynamo, cross_learning):
    # guards the duck-sizing patch and the eager 1-row batches against torch upgrades; recompiles are decided by
    # dynamo, before the backend, so the cheap eager backend suffices
    Chronos3Model(_config()).save_pretrained(tmp_path)
    pipeline = BaseChronosPipeline.from_pretrained(tmp_path, device_map="cpu")
    series = lambda n, length: [np.random.randn(length) for _ in range(n)]
    pipeline.compile(backend="eager")
    # as many rows as context patches: with duck sizing, this would bake in an equality of the two sizes
    pipeline.predict(series(4, 4 * PATCH), prediction_length=3 * PATCH, cross_learning=cross_learning)
    pipeline.embed(series(3, 4 * PATCH))
    with torch.compiler.set_stance("fail_on_recompile"):
        pipeline.predict(series(7, 4 * PATCH), prediction_length=3 * PATCH, cross_learning=cross_learning)
        pipeline.predict(series(5, 5 * PATCH + 1), prediction_length=5 * PATCH, cross_learning=cross_learning)
        pipeline.predict(series(1, 4 * PATCH), prediction_length=3 * PATCH, cross_learning=cross_learning)
        pipeline.embed(series(5, 6 * PATCH))
        pipeline.embed(series(1, 4 * PATCH))


def test_predict_beyond_the_model_horizon(pipeline):
    (prediction,) = pipeline.predict([torch.randn(25)], prediction_length=2 * MAX_OUTPUT_PATCHES * PATCH + 1)
    assert prediction.shape == (1, 11, 2 * MAX_OUTPUT_PATCHES * PATCH + 1)
    assert torch.isfinite(prediction).all()


def test_predict_df(pipeline):
    timestamps = pd.date_range("2026-01-01", periods=20, freq="D")
    df = pd.DataFrame(
        {
            "item_id": np.repeat(["a", "b"], 20),
            "timestamp": np.tile(timestamps, 2),
            "target": np.random.randn(40),
            "x": np.random.randn(40),
        }
    )
    future_df = pd.DataFrame(
        {
            "item_id": np.repeat(["a", "b"], 5),
            "timestamp": np.tile(pd.date_range("2026-01-21", periods=5, freq="D"), 2),
            "x": np.random.randn(10),
        }
    )
    pred = pipeline.predict_df(df, future_df=future_df, prediction_length=5, quantile_levels=[0.1, 0.5, 0.9])
    assert len(pred) == 10
    assert {"predictions", "0.1", "0.5", "0.9"} <= set(pred.columns)
    assert (pred["timestamp"].iloc[:5] == future_df["timestamp"].iloc[:5]).all()


@pytest.mark.parametrize("aggregation", ["sum", "max", "min"])
def test_aggregation_is_the_model_aggregate(pipeline, aggregation):
    item = {
        "target": np.random.randn(2, 30),
        "past_covariates": {"x": np.random.randn(30)},
        "future_covariates": {"x": np.random.randn(6)},
    }
    (prediction,) = pipeline.predict(
        [item], prediction_length=6, aggregation=aggregation, aggregation_indices=[1, 3, 4], **RAW
    )
    assert prediction.shape == (2, 11, 1)

    context = torch.tensor(np.vstack([item["target"], item["past_covariates"]["x"]]), dtype=torch.float32)
    future = torch.full((3, 2 * PATCH), torch.nan)
    future[2, :6] = torch.tensor(item["future_covariates"]["x"])
    mask = torch.zeros(3, 1, 6)
    mask[:, :, [1, 3, 4]] = 1
    with torch.no_grad():
        expected = pipeline.model(
            context,
            group_ids=torch.zeros(3, dtype=torch.long),
            future_covariates=future,
            num_output_patches=2,
            aggregation_mask=mask,
        ).aggregate_preds[:2, 0, ["sum", "max", "min"].index(aggregation), :, None]
    torch.testing.assert_close(prediction, expected)


@pytest.mark.parametrize(
    "indices", [range(5), np.arange(5, dtype=np.int16), np.arange(5, dtype=np.uint8), np.arange(5)[::-1]]
)
def test_aggregation_defaults_to_the_whole_horizon(pipeline, indices):
    inputs = [torch.randn(25)]
    torch.testing.assert_close(
        pipeline.predict(inputs, prediction_length=5, aggregation="sum")[0],
        pipeline.predict(inputs, prediction_length=5, aggregation="sum", aggregation_indices=indices)[0],
    )


def test_predict_df_with_aggregation(pipeline):
    df = pd.DataFrame(
        {
            "item_id": np.repeat(["a", "b"], 20),
            "timestamp": np.tile(pd.date_range("2026-01-01", periods=20, freq="D"), 2),
            "target": np.random.randn(40),
        }
    )
    pred = pipeline.predict_df(df, prediction_length=5, quantile_levels=[0.1, 0.5, 0.9], aggregation="max")
    assert list(pred["item_id"]) == ["a", "b"]
    assert (pred["timestamp"] == pd.Timestamp("2026-01-21")).all()
    assert (pred["0.1"] <= pred["0.9"]).all()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(aggregation="mean"), "aggregation must be"),
        (dict(aggregation_indices=[0, 1]), "requires aggregation"),
        (dict(aggregation="sum", aggregation_indices=[]), "non-empty"),
        (dict(aggregation="sum", aggregation_indices=[True, False]), "integer"),
        (dict(aggregation="sum", aggregation_indices=[1, 1]), "unique"),
        (dict(aggregation="sum", aggregation_indices=[5]), "unique"),
        (dict(aggregation="sum", prediction_length=MAX_OUTPUT_PATCHES * PATCH + 1), "at most"),
    ],
)
def test_aggregation_errors(pipeline, kwargs, match):
    kwargs = {"prediction_length": 5, **kwargs}
    with pytest.raises(ValueError, match=match):
        pipeline.predict([torch.randn(25)], **kwargs)


def test_postprocessing():
    pipeline = Chronos3Pipeline(Chronos3Model(_config()).eval())
    counts = torch.tensor([0.0, 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9])
    inputs = [counts, counts - 2.5, torch.full((16,), torch.nan)]
    raw = pipeline.predict(inputs, prediction_length=4, **RAW)
    clipped, shifted, missing = pipeline.predict(
        inputs, prediction_length=4, symmetric_averaging=False, context_upsampling=False
    )
    torch.testing.assert_close(clipped, raw[0].clamp(min=0).round())
    torch.testing.assert_close(shifted, raw[1])  # negative and non-integer context: untouched
    assert (missing == 0).all()


def test_symmetric_averaging_makes_the_forecast_antisymmetric():
    pipeline = Chronos3Pipeline(Chronos3Model(_config()).eval())
    series = torch.randn(20).cumsum(0) + 0.5
    forecast, negated = pipeline.predict(
        [series, -series], prediction_length=4, **{**RAW, "symmetric_averaging": True}
    )
    torch.testing.assert_close(forecast, -negated.flip(1))
    assert not torch.allclose(forecast, pipeline.predict([series], prediction_length=4, **RAW)[0])


def test_context_upsampling_forecasts_short_series_with_every_step_repeated():
    pipeline = Chronos3Pipeline(Chronos3Model(_config()).eval())
    short, long = torch.randn(8).cumsum(0), torch.randn(30).cumsum(0)
    raw = {**RAW, "prediction_length": 3, "cross_learning": False}
    kwargs = {**raw, "context_upsampling": True}
    upsampled = pipeline.predict([short.repeat_interleave(4)], **{**raw, "prediction_length": 12})[0]

    # the context of 32 fits 4 x 8 steps, not 4 x 30
    forecast = pipeline.predict([short, long], **kwargs)
    torch.testing.assert_close(forecast[0], upsampled.unflatten(-1, (3, 4)).mean(-1))
    torch.testing.assert_close(forecast[1], pipeline.predict([long], **raw)[0])
    pipeline.upsampling_max_history = 7
    torch.testing.assert_close(pipeline.predict([short], **kwargs)[0], pipeline.predict([short], **raw)[0])


def test_is_trending():
    t = torch.arange(30.0)
    noise = torch.randn(30, generator=torch.Generator().manual_seed(0))
    rows = torch.stack(
        [
            t + noise,  # close to a line
            noise,  # no trend
            torch.cat([t[:20], t[:10]]),  # a line that resets: R^2 < 0.7
            (noise > 0).float().cumsum(0),  # a running total
            torch.where(t < 23, torch.nan, t),  # a line, but only 7 observations
            torch.where(t % 2 == 0, t, torch.nan),  # a line observed every other step: no first differences
        ]
    )
    assert trend.is_trending(rows, min_r2=0.7, min_observations=8).tolist() == [True, False, False, True, False, False]


def test_cumulate_continues_from_the_last_observation():
    context = torch.tensor([[1.0, torch.nan, 5.0], [0.0, 0.0, 0.0]])
    steps = torch.tensor([-1.0, 0.0, 1.0])[None, :, None].expand(2, 3, 4)  # quantiles -1, 0, 1 at every step
    levels = trend.cumulate(steps + torch.tensor([[2.0], [0.0]])[:, :, None], context, median_index=1)
    root = torch.arange(1, 5.0).sqrt()
    torch.testing.assert_close(
        levels[0],
        torch.stack([7 + 2 * torch.arange(4) - root, 7 + 2 * torch.arange(4), 7 + 2 * torch.arange(4) + root]),
    )
    torch.testing.assert_close(levels[1], torch.stack([-root, torch.zeros(4), root]))


def test_trend_differencing_averages_with_the_cumulated_differences():
    pipeline = Chronos3Pipeline(Chronos3Model(_config()).eval())
    noise = torch.randn(3, 24, generator=torch.Generator().manual_seed(0))
    line, flat = 2 * torch.arange(24.0) + noise[0], noise[1]
    item = torch.stack([line, flat])  # a multivariate target, one variate trending
    (level, plain, multi) = pipeline.predict([line, flat, item], prediction_length=6)
    (diffed, diffed_item) = pipeline.predict(
        [
            torch.cat([torch.tensor([torch.nan]), line.diff()]),
            torch.cat([torch.full((2, 1), torch.nan), item.diff()], 1),
        ],
        prediction_length=6,
    )
    forecast, untouched, multi_forecast = pipeline.predict(
        [line, flat, item], prediction_length=6, trend_differencing=True
    )
    torch.testing.assert_close(
        forecast, (level + trend.cumulate(diffed, line[None], pipeline.quantiles.index(0.5))) / 2
    )
    torch.testing.assert_close(untouched, plain)
    # the item is forecast again with both variates differenced; only the trending one averages
    expected = (multi[0] + trend.cumulate(diffed_item, item, pipeline.quantiles.index(0.5))[0]) / 2
    torch.testing.assert_close(multi_forecast, torch.stack([expected, multi[1]]))


@pytest.mark.parametrize(
    "freq, expected",
    [("D", True), ("B", True), ("W", True), ("MS", True), ("QS", True), ("YS", True), ("h", False), ("30min", False)],
)
def test_is_daily_or_coarser(freq, expected):
    assert _is_daily_or_coarser(freq) == expected


@pytest.mark.parametrize("freq, differenced", [("D", True), ("h", False)])
def test_predict_df_differences_daily_series_by_default(freq, differenced):
    pipeline = Chronos3Pipeline(Chronos3Model(_config()).eval())
    df = pd.DataFrame(
        {"item_id": "a", "timestamp": pd.date_range("2026-01-01", periods=24, freq=freq), "target": np.arange(24.0)}
    )
    default = pipeline.predict_df(df, prediction_length=4)
    explicit = pipeline.predict_df(df, prediction_length=4, trend_differencing=differenced)
    pd.testing.assert_frame_equal(default, explicit)
    assert not np.allclose(
        default["predictions"],
        pipeline.predict_df(df, prediction_length=4, trend_differencing=not differenced)["predictions"],
    )


def test_embed(pipeline):
    embeds, loc_scales = pipeline.embed([torch.randn(2, 30), torch.randn(10)])
    num_patches = 30 // PATCH + 1
    assert [e.shape for e in embeds] == [(2, num_patches + 2, 32), (1, num_patches + 2, 32)]
    assert [ls[0].shape for ls in loc_scales] == [(2,), (1,)]


@pytest.mark.parametrize("value", [np.inf, -np.inf])
@pytest.mark.parametrize("where", ["target", "past_covariates", "future_covariates"])
def test_infinite_values_are_treated_as_missing(pipeline, value, where):
    def inputs(fill):
        rng = np.random.default_rng(0)
        items = [
            {
                "target": rng.normal(size=20),
                "past_covariates": {"x": rng.normal(size=20)},
                "future_covariates": {"x": rng.normal(size=4)},
            }
            for _ in range(2)
        ]
        series = items[0][where] if where == "target" else items[0][where]["x"]
        series[2] = fill
        return items

    with pytest.warns(UserWarning, match="infinite values"):
        predictions = pipeline.predict(inputs(value), prediction_length=4)
    expected = pipeline.predict(inputs(np.nan), prediction_length=4)
    for prediction, reference in zip(predictions, expected):
        assert torch.isfinite(prediction).all()
        assert torch.equal(prediction, reference)


@pytest.mark.parametrize("missing", [[1], [0, 1]], ids=["one variate", "all variates"])
@pytest.mark.parametrize("skip", [True, False], ids=["default", "off"])
def test_forecast_of_an_unobserved_row_and_batch_neighbours(pipeline, missing, skip, monkeypatch):
    if pipeline.model.text_config is None:
        pytest.skip("no text tokens without a text config")
    assert pipeline.model.text_config.anchor_skips_unobserved_rows  # the default
    monkeypatch.setattr(pipeline.model.text_config, "anchor_skips_unobserved_rows", skip)
    item = np.random.randn(2, 12)
    item[missing] = np.nan  # rows without an observation
    # without cross-learning each input is its own group, so a neighbour can move it only through the anchor
    kwargs = dict(prediction_length=4, cross_learning=False, **RAW)
    (alone,) = pipeline.predict([item], **kwargs)
    batched, _ = pipeline.predict([item, np.random.randn(30)], **kwargs)
    assert torch.allclose(batched, alone) == skip


def test_fit_is_not_supported(pipeline):
    with pytest.raises(NotImplementedError):
        pipeline.fit([torch.randn(30)], prediction_length=4)


def test_text_needs_a_text_checkpoint(pipeline):
    df = pd.DataFrame(
        {"item_id": ["a"] * 10, "timestamp": pd.date_range("2026-01-01", periods=10), "target": range(10)}
    )
    text = ForecastTexts(freq="D", prediction_length=4, text_version=1)
    if pipeline.model.text_config is not None:
        pytest.skip("a text checkpoint")
    with pytest.raises(ValueError, match="not trained with text"):
        pipeline.predict_df(df, prediction_length=4, text=text)
