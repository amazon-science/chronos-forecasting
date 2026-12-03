# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from chronos.chronos3 import Chronos3Config, Chronos3Model, Chronos3TextInputs

PATCH = 4


def _model(use_aggregation_head: bool = True) -> Chronos3Model:
    torch.manual_seed(0)
    config = Chronos3Config(
        d_model=32,
        d_kv=8,
        d_ff=48,
        num_layers=2,
        num_heads=4,
        use_aggregation_head=use_aggregation_head,
        chronos_config={
            "context_length": 32,
            "input_patch_size": PATCH,
            "input_patch_stride": PATCH,
            "output_patch_size": PATCH,
            "quantiles": [0.1, 0.5, 0.9],
            "max_output_patches": 3,
        },
    )
    return Chronos3Model(config).eval()


def test_forecast_shapes_and_non_crossing_quantiles():
    model = _model()
    context = torch.randn(5, 20).cumsum(-1)
    context[0, :7] = torch.nan
    with torch.no_grad():
        out = model(
            context,
            group_ids=torch.tensor([0, 0, 1, 2, 2]),
            num_output_patches=3,
            aggregation_mask=torch.ones(5, 2, 12),
        )
    assert out.quantile_preds.shape == (5, 3, 12)
    assert out.aggregate_preds.shape == (5, 2, 3, 3)
    assert torch.isfinite(out.quantile_preds).all()
    assert (out.quantile_preds.diff(dim=1) >= 0).all()
    assert out.loss is None


def test_training_step_reduces_the_loss():
    model = _model().train()
    context, target = torch.randn(8, 32).cumsum(-1), torch.randn(8, 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(5):
        loss = model(context, num_output_patches=2, future_target=target).loss
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert losses[-1] < losses[0]


def test_saved_and_loaded(tmp_path):
    model = _model()
    model.save_pretrained(tmp_path)
    loaded = Chronos3Model.from_pretrained(tmp_path).eval()
    context = torch.randn(3, 24)
    with torch.no_grad():
        torch.testing.assert_close(loaded(context).quantile_preds, model(context).quantile_preds)


def test_aggregation_mask_needs_the_head():
    with pytest.raises(ValueError, match="use_aggregation_head"):
        _model(use_aggregation_head=False)(torch.randn(2, 16), aggregation_mask=torch.ones(2, 1, 4))


def test_future_target_longer_than_the_horizon_raises():
    with pytest.raises(ValueError, match="longer"):
        _model()(torch.randn(2, 16), num_output_patches=1, future_target=torch.randn(2, 5))


def test_num_output_patches_below_one_raises():
    with pytest.raises(ValueError, match="num_output_patches"):
        _model()(torch.randn(2, 16), num_output_patches=0)


def test_masked_steps_do_not_move_the_forecast():
    model, context = _model(), torch.randn(3, 20).cumsum(-1)
    mask = torch.ones_like(context)
    mask[:, :5] = 0
    with torch.no_grad():
        expected = model(torch.where(mask > 0, context, torch.nan)).quantile_preds
        actual = model(torch.where(mask > 0, context, 1e6), context_mask=mask).quantile_preds
    torch.testing.assert_close(actual, expected)


def test_integer_inputs_forecast_as_float_ones():
    model, context = _model(), torch.randint(0, 50, (3, 20))
    with torch.no_grad():
        torch.testing.assert_close(model(context).quantile_preds, model(context.float()).quantile_preds)


TEXT_DIM = 8


def _text_model() -> Chronos3Model:
    torch.manual_seed(0)
    config = _model().config.to_dict()
    config["text_config"] = {
        "embed_dim": TEXT_DIM,
        "scale_hint_distance": 10.0,
    }
    return Chronos3Model(Chronos3Config(**config)).eval()


def _text(**overrides) -> Chronos3TextInputs:
    fields = dict(
        embeds=torch.randn(4, 3, TEXT_DIM),
        mask=torch.tensor([[True, True, True], [True, True, False], [True, False, False], [False, False, False]]),
        scale_hints=torch.tensor([[50.0], [torch.nan], [torch.nan], [2.0]]),
    )
    return Chronos3TextInputs(**{**fields, **overrides})


def test_text_model_forecasts_with_and_without_text():
    model = _text_model()
    context, group_ids = torch.randn(4, 20).cumsum(-1), torch.tensor([0, 0, 1, 1])
    with torch.no_grad():
        plain = model(context, group_ids=group_ids, num_output_patches=2).quantile_preds
        with_text = model(context, group_ids=group_ids, num_output_patches=2, text=_text()).quantile_preds
        empty = model(context, group_ids=group_ids, num_output_patches=2, text=Chronos3TextInputs()).quantile_preds
    assert plain.shape == with_text.shape == (4, 3, 8)
    assert torch.isfinite(with_text).all()
    assert not torch.allclose(plain, with_text)
    torch.testing.assert_close(plain, empty, rtol=0, atol=0)  # no text: the no-text tokens


def test_text_model_training_step_reduces_the_loss():
    model = _text_model().train()
    context, target = torch.randn(4, 32).cumsum(-1), torch.randn(4, 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(5):
        loss = model(context, num_output_patches=2, future_target=target, text=_text()).loss
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert losses[-1] < losses[0]


def test_text_model_saved_and_loaded(tmp_path):
    model = _text_model()
    model.save_pretrained(tmp_path)
    loaded = Chronos3Model.from_pretrained(tmp_path).eval()
    assert loaded.config.text_config["scale_hint_distance"] == 10.0
    context, text = torch.randn(4, 24), _text()
    with torch.no_grad():
        torch.testing.assert_close(loaded(context, text=text).quantile_preds, model(context, text=text).quantile_preds)


def test_text_needs_a_text_model():
    with pytest.raises(ValueError, match="text_config"):
        _model()(torch.randn(4, 16), text=_text())


def test_text_model_aggregates_without_text_only():
    model, context, mask = _text_model(), torch.randn(4, 16), torch.ones(4, 1, 4)
    with torch.no_grad():
        assert model(context, aggregation_mask=mask).aggregate_preds.shape == (4, 1, 3, 3)
    with pytest.raises(ValueError, match="aggregation_mask"):
        model(context, aggregation_mask=mask, text=_text())


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(embeds=torch.randn(2, 2, TEXT_DIM), mask=None), "batch_size"),
        (dict(embeds=torch.randn(4, 2, TEXT_DIM + 1), mask=None), "embed_dim"),
        (dict(mask=torch.ones(4, 3)), "bool"),
        (dict(embeds=None), "needs"),
        (dict(scale_hints=torch.randn(4)), "scale_hints"),
        (dict(embeds=torch.randn(4, 0, TEXT_DIM), mask=None), "num_slots"),
        (dict(scale_hints=torch.randn(4, 0)), "num_hints"),
        (dict(scale_hints=torch.full((4, 1), torch.inf)), "finite"),
    ],
)
def test_text_inputs_are_checked(overrides, match):
    with pytest.raises(ValueError, match=match):
        _text_model()(torch.randn(4, 16), text=_text(**overrides))


def test_row_tags():
    torch.manual_seed(0)
    config = _text_model().config.to_dict()
    config["text_config"] = {**config["text_config"], "num_row_tags": 3}
    model = Chronos3Model(Chronos3Config(**config)).eval()
    context, groups = torch.randn(4, 24), torch.zeros(4, dtype=torch.long)
    context[3] = (torch.arange(24) % 6 == 0).float()  # a position row

    def forecast(tags):
        torch.manual_seed(1)
        text = _text(row_tags=None if tags is None else torch.tensor(tags))
        with torch.no_grad():
            return model(context, group_ids=groups, text=text).quantile_preds

    # an untyped position row (-2) has no tag token and is normalized: it reads as an untagged row
    torch.testing.assert_close(forecast([-1, -1, -1, -2]), forecast(None))
    assert not torch.allclose(forecast([-1, -1, -1, 2]), forecast(None))
    with pytest.raises(ValueError, match="num_row_tags"):
        forecast([-1, -1, -1, 3])
