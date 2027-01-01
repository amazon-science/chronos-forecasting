# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import threading

import numpy as np
import pandas as pd
import pytest
import torch
from botocore.exceptions import ClientError

from chronos import Chronos3Pipeline
from chronos.chronos3 import Chronos3Config, Chronos3Model
from chronos.chronos3.text import BedrockTranslator, Chronos3TextInputs, ForecastTexts, ItemTranslation, Statement
from chronos.chronos3.text import _prompt, _reply
from chronos.chronos3.text._position_rows import position_row
from chronos.chronos3.text.encoding import _build_item_text

CUTOFF = pd.Timestamp("2026-01-20")


def test_position_rows():
    jump = Statement("A jump at step 2.", type="jump", episodes=((2, 5),))
    span = Statement("Higher on steps -2 to 1.", type="level_shift", episodes=((-2, 1),))
    bound = Statement("The values stay below 100.", type="censor")
    temporary_bound = Statement("Capped from step 1 to 2.", type="censor", episodes=((1, 2),))
    unlocated = Statement("Sales rise.", type="mean_trend")
    assert position_row(jump, context_length=4, prediction_length=4).tolist() == [0, 0, 0, 0, 0, 0, 1, 0]
    assert position_row(span, context_length=4, prediction_length=4).tolist() == [0, 0, 1, 1, 1, 1, 0, 0]
    assert position_row(bound, context_length=4, prediction_length=4).tolist() == [1] * 8
    assert position_row(temporary_bound, context_length=4, prediction_length=4).tolist() == [0, 0, 0, 0, 0, 1, 1, 0]
    assert position_row(unlocated, context_length=4, prediction_length=4).tolist() == [0] * 8


def _df() -> tuple[pd.DataFrame, pd.DataFrame]:
    ts = pd.date_range(end=CUTOFF, periods=20, freq="D")
    df = pd.DataFrame(
        {
            "item_id": ["a"] * 20 + ["b"] * 20,
            "timestamp": list(ts) * 2,
            "sales": np.arange(40.0),
            "price": np.ones(40),
        }
    )
    future = pd.DataFrame(
        {"item_id": ["a"] * 4 + ["b"] * 4, "timestamp": list(pd.date_range(CUTOFF, periods=5)[1:]) * 2}
    )
    future["price"] = 1.0
    return df, future


def _translated() -> ForecastTexts:
    item = ItemTranslation(
        cutoff=CUTOFF,
        statements=(
            Statement("Sales jump to 50.0 at step 1.", type="jump", episodes=((1, 1),), value_hints=(50.0,)),
            Statement("Price is higher on step 2.", type="level_shift", variate="price", episodes=((2, 2),)),
            Statement("Sales stay below 5.0 on steps 1 to 2.", type="censor", episodes=((1, 2),), ceiling=5.0),
        ),
    )
    return ForecastTexts(freq="D", prediction_length=4, text_version=1, items={"a": item})


def test_item_text_layout():
    t = _build_item_text(
        _translated().items["a"], columns=["sales", "price"], n_targets=1, context_length=20, prediction_length=4
    )
    # its two series, then a marker row per statement, by the series it is about
    assert t.tags == [-1, -1, 1, 9, 2]
    assert t.texts == [
        "This is variate <variate_0>. Sales jump to 50.0 at step 1. Sales stay below 5.0 on steps 1 to 2.",
        "This is variate <variate_1>. Price is higher on step 2.",
        "This is <marker_0> of <variate_0>.",
        "This is <marker_1> of <variate_0>.",
        "This is <marker_2> of <variate_1>.",
    ]
    assert t.scale_hints == [(50.0,), (), (), (), ()]
    # the jump's row marks forecast step 1
    np.testing.assert_array_equal(t.position_rows[0], [0] * 21 + [1, 0, 0])
    assert t.position_rows.shape == (3, 24)
    np.testing.assert_array_equal(t.ceiling, [[np.inf, 5.0, 5.0, np.inf]])
    np.testing.assert_array_equal(t.floor, np.full((1, 4), -np.inf))


@pytest.mark.parametrize(
    "fields, match",
    [
        ({"type": "trend"}, "unknown statement type"),
        ({"type": "seasonality", "period_steps": -4}, "period_steps"),
        ({"type": "spike", "episodes": ((3, 1),)}, "first step"),
        ({"type": "censor", "floor": 5.0, "ceiling": 1.0}, "floor"),
    ],
)
def test_statement_checks_its_fields(fields, match):
    with pytest.raises(ValueError, match=match):
        Statement("s", **fields)


def test_item_text_raises_on_text_about_a_missing_column():
    item = ItemTranslation(cutoff=CUTOFF, statements=(Statement("Kpi rises.", type="mean_trend", variate="kpi"),))
    with pytest.raises(ValueError, match="kpi"):
        _build_item_text(item, columns=["sales"], n_targets=1, context_length=20, prediction_length=4)


def test_translated_text_round_trip_and_window(tmp_path):
    translated = _translated()
    translated.save(tmp_path / "text.json")
    assert ForecastTexts.load(tmp_path / "text.json") == translated
    ids, cutoffs = np.array(["a", "b"]), pd.DatetimeIndex([CUTOFF, pd.Timestamp("2026-01-21")]).to_numpy()
    translated.check_window(freq="1D", prediction_length=4, item_ids=ids, cutoffs=cutoffs)
    with pytest.raises(ValueError, match="not in the df"):
        translated.check_window(freq="D", prediction_length=4, item_ids=ids[1:], cutoffs=cutoffs[1:])
    with pytest.raises(ValueError, match="another timestamp"):
        translated.check_window(freq="D", prediction_length=4, item_ids=ids, cutoffs=cutoffs + np.timedelta64(1, "D"))
    with pytest.raises(ValueError, match="translate again"):
        translated.check_window(freq="D", prediction_length=8, item_ids=ids, cutoffs=cutoffs)


class _FakeEncoder:
    """Text embeddings from a hash of each text, in place of the embedding model."""

    def __call__(self, items):
        texts = [t for item in items for t in item.texts]
        embeds = torch.zeros(len(texts), 2, 8)
        for i, t in enumerate(texts):
            if t is not None:
                embeds[i] = torch.randn(2, 8, generator=torch.Generator().manual_seed(hash(t) % 2**31))
        mask = torch.tensor([[t is not None] * 2 for t in texts])
        tags = torch.tensor([tag for item in items for tag in item.tags])
        return Chronos3TextInputs(embeds, mask, row_tags=tags)


def test_predict_df_with_text():
    torch.manual_seed(0)
    config = Chronos3Config(
        d_model=32,
        d_kv=8,
        d_ff=48,
        num_layers=2,
        num_heads=4,
        chronos_config={
            "context_length": 32,
            "input_patch_size": 4,
            "input_patch_stride": 4,
            "output_patch_size": 4,
            "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            "max_output_patches": 2,
        },
        text_config={
            "embed_dim": 8,
            "num_row_tags": 11,
            "embedding_model_id": "unused",
            "max_series_tokens": 4,
            "max_position_row_tokens": 2,
        },
    )
    pipeline = Chronos3Pipeline(Chronos3Model(config).eval())
    pipeline.text_encoder = _FakeEncoder()  # type: ignore[assignment]
    df, future = _df()
    with_text = pipeline.predict_df(df, future, target="sales", prediction_length=4, text=_translated())
    # items without text get the no-text tokens; with text, no series is transformed
    without = pipeline.predict_df(
        df,
        future,
        target="sales",
        prediction_length=4,
        cross_learning=False,
        symmetric_averaging=False,
        trend_differencing=False,
    )
    assert len(with_text) == len(without) == 8
    a, b = with_text["item_id"] == "a", with_text["item_id"] == "b"
    assert not np.allclose(with_text.loc[a, "predictions"], without.loc[a, "predictions"])
    np.testing.assert_allclose(with_text.loc[b, "predictions"], without.loc[b, "predictions"], rtol=1e-5)
    with pytest.raises(ValueError, match="at most 4"):  # unrolled steps would not read the text
        text = dataclasses.replace(_translated(), prediction_length=8)
        pipeline.predict_df(df, target="sales", prediction_length=8, text=text, max_output_patches=1)
    # the bound clips forecast steps 1 and 2
    levels = [str(q) for q in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]
    clipped = with_text.loc[a, ["predictions", *levels]].to_numpy()
    assert (clipped[1:3] <= 5.0).all() and (clipped[[0, 3]] > 5.0).any()


class _StubBedrock:
    def __init__(self, reject_cache: str | None = None, in_flight: int = 1):
        self.requests: list[dict] = []
        self.reject_cache = reject_cache  # "cached": rejects requests with a cache point; "always": every request
        self.in_flight = threading.Barrier(in_flight)  # the first requests with a cache point arrive together

    def converse(self, **request):
        self.requests.append(request)
        cached = any("cachePoint" in block for block in request["system"])
        if cached and self.reject_cache == "cached":
            self.in_flight.wait(timeout=10)
        if self.reject_cache == "always" or (self.reject_cache == "cached" and cached):
            error = {"Code": "ValidationException", "Message": "This model doesn't support the cachePoint field."}
            raise ClientError({"Error": error}, "Converse")
        name = request["toolConfig"]["tools"][0]["toolSpec"]["name"]
        call = {"toolUse": {"toolUseId": "1", "name": name, "input": {"per_variate": []}}}
        return {"output": {"message": {"content": [call]}}, "stopReason": "tool_use"}


def test_bedrock_translator_request():
    client = _StubBedrock()
    translator = BedrockTranslator(
        "us.anthropic.claude-opus-5-5", client=client, request_fields={"thinking": None, "top_k": 5}
    )
    df, _ = _df()
    texts = translator.translate_df(df, {"a": "Sales jump tomorrow."}, prediction_length=4, target="sales")
    assert list(texts.items) == ["a"] and not texts.failures
    (request,) = client.requests
    assert request["additionalModelRequestFields"] == {"top_k": 5}
    assert all("text" in b or "cachePoint" in b for b in request["system"]) and request["system"][-1] == {
        "cachePoint": {"type": "default"}
    }
    assert "[text]\nSales jump tomorrow." in request["messages"][0]["content"][0]["text"]
    assert request["toolConfig"]["toolChoice"] == {"auto": {}}
    assert set(request["toolConfig"]["tools"][0]["toolSpec"]) == {"name", "description", "inputSchema"}


@pytest.mark.parametrize(
    "text, match",
    [
        ({"a": "Sales jump.", "b": {"scenario": "Sales jump."}}, "same fields"),
        ({"c": "Sales jump."}, "not in the df"),
    ],
)
def test_translate_df_rejects_text(text, match):
    df, _ = _df()
    with pytest.raises(ValueError, match=match):
        BedrockTranslator("us.anthropic.claude-opus-5-5", client=_StubBedrock()).translate_df(
            df, text, prediction_length=4, target="sales"
        )


class _TruncatingBedrock(_StubBedrock):
    def converse(self, **request):
        if "Sales fall" in request["messages"][0]["content"][0]["text"]:
            return {"output": {"message": {"content": []}}, "stopReason": "max_tokens"}
        return super().converse(**request)


def test_translate_df_warns_about_failed_items():
    translator = BedrockTranslator("us.anthropic.claude-opus-5-5", client=_TruncatingBedrock(), max_attempts=1)
    df, _ = _df()
    text = {"a": "Sales jump tomorrow.", "b": "Sales fall tomorrow."}
    with pytest.warns(UserWarning, match=r"1 of 2 items failed to translate.*'b': no complete tool call"):
        texts = translator.translate_df(df, text, prediction_length=4, target="sales")
    assert list(texts.items) == ["a"] and list(texts.failures) == ["b"]


def test_bedrock_translator_drops_a_rejected_cache_point():
    # both items' first requests carry the cache point and are rejected together
    client = _StubBedrock(reject_cache="cached", in_flight=2)
    translator = BedrockTranslator("openai.gpt-oss-120b-1:0", client=client, max_attempts=1, max_workers=2)
    df, _ = _df()
    text = {"a": "Sales jump tomorrow.", "b": "Sales fall tomorrow."}
    with pytest.warns(UserWarning, match="cache point"):
        texts = translator.translate_df(df, text, prediction_length=4, target="sales")
    assert sorted(texts.items) == ["a", "b"] and not texts.failures
    cached = [any("cachePoint" in block for block in r["system"]) for r in client.requests]
    assert sorted(cached) == [False, False, True, True]
    assert translator.cache_prompt is False


def test_bedrock_translator_raises_a_cache_error_without_a_cache_point():
    client = _StubBedrock(reject_cache="always")
    translator = BedrockTranslator("openai.gpt-oss-120b-1:0", client=client)
    df, _ = _df()
    with pytest.raises(ClientError), pytest.warns(UserWarning, match="cache point"):
        translator.translate_df(df, {"a": "Sales jump tomorrow."}, prediction_length=4, target="sales")
    assert len(client.requests) == 2


@pytest.mark.parametrize(
    "sentence, anchor, expected_episodes",
    [
        (
            "a ceiling caps the values, beginning 2 steps after the forecast start, "
            "released 5 steps after the forecast start, at the observed maximum.",
            {"kind": "span", "episodes": [{"start_step": 2, "end_step": 4, "start_date": None, "end_date": None}]},
            ((2, 4),),
        ),
        (
            "a ceiling caps the values, taking effect 2 steps into the horizon, "
            "expiring 5 steps past the cutoff, at the observed maximum.",
            {"kind": "span", "episodes": [{"start_step": 2, "end_step": 4, "start_date": None, "end_date": None}]},
            ((2, 4),),
        ),
        (
            "a recurring upper limit, for 2 steps every 5 steps, "
            "the next from 4 steps into the forecast window, at the observed maximum.",
            {
                "kind": "periodic",
                "period_steps": 5,
                "episodes": [{"start_step": 0, "end_step": 15, "start_date": None, "end_date": None}],
            },
            ((4, 5), (9, 10), (14, 15)),
        ),
    ],
)
def test_read_reply_preserves_temporary_and_recurring_bounds_at_observed_extreme(sentence, anchor, expected_episodes):
    timestamps = [t.to_pydatetime() for t in pd.date_range("2026-01-01", periods=16, freq="D")]
    request = _prompt._TranslationRequest(
        item_id="a",
        text={"text": "cap"},
        timestamps=timestamps,
        prediction_length=16,
        target=["sales"],
        context={"sales": np.arange(10.0)},
        future_covariates={},
    )
    reply = {
        "per_variate": [
            {
                "variate": "sales",
                "statements": [
                    {
                        "sentence": sentence,
                        "type": "censor",
                        "direction": "upper",
                        "source": "text",
                        "confidence": "high",
                        "anchor": anchor,
                    }
                ],
            }
        ]
    }
    statements = _reply.read_reply(reply, request, _prompt.load_prompts(1))
    assert len(statements) == 1
    assert statements[0].ceiling == 9.0
    assert statements[0].episodes == expected_episodes


def test_read_reply_still_drops_non_temporary_observed_extreme_bound():
    timestamps = [t.to_pydatetime() for t in pd.date_range("2026-01-01", periods=16, freq="D")]
    request = _prompt._TranslationRequest(
        item_id="a",
        text={"text": "cap"},
        timestamps=timestamps,
        prediction_length=8,
        target=["sales"],
        context={"sales": np.arange(10.0)},
        future_covariates={},
    )
    reply = {
        "per_variate": [
            {
                "variate": "sales",
                "statements": [
                    {
                        "sentence": "future values stay at or below the maximum observed in the context.",
                        "type": "censor",
                        "direction": "upper",
                        "source": "text",
                        "confidence": "high",
                        "anchor": {
                            "kind": "span",
                            "episodes": [{"start_step": 0, "end_step": 7, "start_date": None, "end_date": None}],
                        },
                    }
                ],
            }
        ]
    }
    statements = _reply.read_reply(reply, request, _prompt.load_prompts(1))
    assert len(statements) == 1
    assert statements[0].ceiling is None
