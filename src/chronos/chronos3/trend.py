# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trend differencing in ``Chronos3Pipeline.predict``: a target whose context trends is also forecast from its first
differences, and the two forecasts are averaged."""

import torch


def is_trending(context: torch.Tensor, min_r2: float, min_observations: int) -> torch.Tensor:
    """Per row of ``context`` (rows, time), whether it trends: close to a line or a running total, with at least
    ``min_observations`` observations that directly follow another one (the differenced context keeps only those)."""
    enough = torch.isfinite(context.diff(dim=-1)).sum(-1) >= min_observations
    return enough & (_linear(context, min_r2) | _running_total(context))


def _linear(context: torch.Tensor, min_r2: float) -> torch.Tensor:
    """Rows whose least-squares line over the observed values explains at least ``min_r2`` of their variance."""
    weight = torch.isfinite(context).double()
    n = weight.sum(-1, keepdim=True)
    t = torch.arange(context.shape[-1], dtype=torch.float64)
    y = context.double().nan_to_num(nan=0.0)
    dt = (t - (weight * t).sum(-1, keepdim=True) / n.clamp(min=1)) * weight
    dy = (y - (weight * y).sum(-1, keepdim=True) / n.clamp(min=1)) * weight
    total = (dy * dy).sum(-1)
    explained = (dt * dy).sum(-1) ** 2 / (dt * dt).sum(-1).clamp(min=1e-12)
    return (total > 0) & (explained >= min_r2 * total)


def _running_total(context: torch.Tensor) -> torch.Tensor:
    """Rows whose steps all go one way, at least half of them nonzero (e.g. cumulative counts). Steps are taken over
    the forward-filled series, so a reset across a gap is a step back."""
    observed = torch.isfinite(context)
    index = torch.arange(context.shape[-1]).expand_as(context)
    latest = torch.where(observed, index, 0).cummax(dim=-1).values
    filled = torch.where(observed.cumsum(-1) > 0, context.gather(-1, latest), torch.nan)
    step = filled[:, 1:] - filled[:, :-1]
    valid = torch.isfinite(step) & observed[:, 1:]
    n = valid.sum(-1)
    up = ((step >= 0) | ~valid).all(-1)
    down = ((step <= 0) | ~valid).all(-1)
    return (up | down) & (((step != 0) & valid).sum(-1) * 2 >= n)


def difference(context: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``context`` (rows, time) with the first differences of ``rows`` (NaN at the first step)."""
    differenced = context.clone()
    differenced[rows] = torch.cat([torch.full_like(context[rows, :1], torch.nan), context[rows].diff(dim=-1)], dim=-1)
    return differenced


def cumulate(prediction: torch.Tensor, context: torch.Tensor, median_index: int) -> torch.Tensor:
    """Quantile forecasts (rows, quantiles, steps) of the levels from those of the first differences of ``context``
    (rows, time). The median path adds the median differences to the last observed value; each other quantile's
    offset from it is the root of the cumulated squared offsets of its differences (independent steps)."""
    observed = torch.isfinite(context)
    last = context.shape[-1] - 1 - observed.flip(-1).int().argmax(dim=-1)
    start = context.gather(-1, last[:, None]).nan_to_num(nan=0.0)[:, :, None]
    median = prediction[:, median_index : median_index + 1]
    offset = prediction - median
    spread = offset.sum(-1, keepdim=True).sign() * (offset**2).cumsum(-1).sqrt()
    return start + median.cumsum(-1) + spread
