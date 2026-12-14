# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model's text layers: ``Chronos3TextInputs`` into tokens in ``d_model`` in front of each row's series tokens."""

import math

import torch
from torch import nn

from .config import Chronos3Config, Chronos3TextConfig
from .layers import LocScale, ResidualBlock

#: windows of the context, as fractions of its observed length, whose spread the frame token reads
SCALE_FRACTIONS = (1.0, 0.5, 0.25, 0.125)
#: log(std / scale) of the windows except the whole one (the instance norm's own scale), log(IQR / scale) of all
NUM_SCALE_FEATURES = 2 * len(SCALE_FRACTIONS) - 1
#: the frame token's own features: asinh(loc / scale), sign(loc) log1p|loc|, log scale, degenerate scale
NUM_FRAME_FEATURES = 4
#: a rescaled row's farthest hint lies this many of its new scales from its level
SCALE_HINT_TARGET_DISTANCE = 3.0


def _visible(mask: torch.Tensor) -> torch.Tensor:
    """Empty slots are hidden; a row without any keeps its first (the no-text token) visible."""
    visible = mask.clone().to(torch.bool)
    visible[~visible.any(dim=1), 0] = True
    return visible


class TextPrefix(nn.Module):
    """Text embeddings into tokens, through one projector; empty slots are a learned no-text token."""

    def __init__(self, config: Chronos3Config, text_config: Chronos3TextConfig):
        super().__init__()
        self.embed_dim = text_config.embed_dim
        self.projector = ResidualBlock(text_config.embed_dim, config.d_ff, config.d_model, config.dropout_rate)
        self.sentinel = nn.Embedding(1, config.d_model)
        # a learned text embedding per statement type, through the projector: a position row's tag token
        self.tags = nn.Embedding(text_config.num_row_tags, text_config.embed_dim) if text_config.num_row_tags else None

    def forward(
        self,
        embeds: torch.Tensor | None,
        mask: torch.Tensor | None,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        row_tags: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The tokens (B, P, d_model) of ``embeds`` and their visibility (B, P). With ``row_tags``, a tagged row's tag
        is one more token after its text."""
        if row_tags is not None:
            assert self.tags is not None
            tagged = row_tags.to(device) >= 0
            tag = self.tags(row_tags.to(device).clamp(min=0)).unsqueeze(1)  # (B, 1, embed_dim)
            if embeds is None:
                embeds, mask = tag, tagged.unsqueeze(1)
            else:
                if mask is None:
                    mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=device)
                embeds = torch.cat([embeds, tag.to(embeds.dtype)], dim=1)
                mask = torch.cat([mask.to(device), tagged.unsqueeze(1)], dim=1)
        if embeds is None:
            embeds = torch.zeros(batch_size, 1, self.embed_dim, dtype=dtype, device=device)
            mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
        elif mask is None:
            mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=device)
        projected = self.projector(embeds.to(dtype))
        sentinel = self.sentinel.weight.to(projected.dtype).view(1, 1, -1)
        return torch.where(mask.unsqueeze(-1), projected, sentinel.expand_as(projected)), _visible(mask)


class FrameToken(nn.Module):
    """One variate token per row from its ``(loc, scale)`` and the spread of its context over its last windows, the
    units the text states sizes in."""

    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.mlp = ResidualBlock(
            NUM_FRAME_FEATURES + NUM_SCALE_FEATURES, config.d_ff, config.d_model, config.dropout_rate
        )

    def forward(self, loc_scale: LocScale, context: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """(B, 1, d_model); ``context`` (B, L): the context the model reads, NaN where missing."""
        batch_size = loc_scale.loc.shape[0]
        loc = loc_scale.loc.float().view(batch_size, 1)
        raw_scale = loc_scale.scale.float().view(batch_size, 1)
        degenerate = (raw_scale < 1e-3).to(raw_scale.dtype)
        scale = torch.clamp(raw_scale, min=1e-3)
        features = torch.cat(
            [
                torch.asinh(loc / scale),
                torch.sign(loc) * torch.log1p(loc.abs()),
                torch.log(scale),
                degenerate,
                context_scale_features(context, scale),
            ],
            dim=-1,
        ).to(dtype)
        frame = self.mlp(features)
        if loc_scale.skip is not None:  # a row in raw units has no statistics to state: a zero token
            frame = frame * (~loc_scale.skip).view(-1, 1).to(frame.dtype)
        return frame.unsqueeze(1)


def context_scale_features(context: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """(B, ``NUM_SCALE_FEATURES``): log of the std and IQR of the context's last windows (``SCALE_FRACTIONS`` of the
    steps from its first observed value), as ratios to ``scale`` (B, 1). Population std, linear-interpolated IQR, both
    0 with fewer than 2 values; ratios floored at 1e-3."""
    x = context.float()
    B, L = x.shape
    finite = torch.isfinite(x)
    first = torch.where(finite.any(-1), finite.int().argmax(-1), torch.full((B,), L, device=x.device))
    n = (L - first).float()  # exact: n < 2**24, and the fractions are powers of two (MPS has no float64)
    denom = scale.float().view(B, 1).clamp_min(1e-12)
    features = []
    for f in SCALE_FRACTIONS:
        k = torch.floor(n * f).long()
        width = min(L, math.ceil(f * L))  # every row's window lies in the last ceil(f L) steps
        xs, fs = x[:, L - width :], finite[:, L - width :]
        from_end = torch.arange(width - 1, -1, -1, device=x.device)
        in_window = (from_end.unsqueeze(0) < k.unsqueeze(1)) & fs
        count = in_window.sum(-1)
        c = count.clamp_min(1).to(x.dtype)
        mean = torch.where(in_window, xs, 0.0).sum(-1) / c
        var = torch.where(in_window, xs - mean.unsqueeze(1), 0.0).square().sum(-1) / c
        ok = count >= 2
        std = torch.where(ok, var.sqrt(), 0.0)
        ordered = torch.sort(torch.where(in_window, xs, torch.inf), dim=-1).values
        last = (count - 1).clamp_min(0)

        def quantile(p: float) -> torch.Tensor:
            pos = p * last.to(x.dtype)
            lo = pos.floor().long()
            hi = torch.minimum(lo + 1, last)
            v_lo, v_hi = ordered.gather(1, lo.unsqueeze(1)).squeeze(1), ordered.gather(1, hi.unsqueeze(1)).squeeze(1)
            return v_lo + (v_hi - v_lo) * (pos - lo.to(x.dtype))

        iqr = torch.where(ok, quantile(0.75) - quantile(0.25), 0.0)
        if f < 1.0:
            features.append(std)
        features.append(iqr)
    ratios = torch.stack(features, dim=-1) / denom
    return torch.log(ratios.clamp_min(1e-3))


class ScaleHints:
    """``Chronos3Model``'s ``scale_hints`` (B, K), raw values the text says a row reaches (NaN: none), as an
    ``InstanceNorm`` ``adjust_loc_scale``: a row whose farthest hint lies more than ``distance`` of its scales from its
    level gets the scale that puts that hint ``SCALE_HINT_TARGET_DISTANCE`` units away, so its forecast can reach it."""

    def __init__(self, hints: torch.Tensor, distance: float):
        self.hints, self.distance = hints, distance

    def __call__(self, loc_scale: LocScale) -> LocScale:
        loc, scale = loc_scale.loc, loc_scale.scale
        far = torch.nan_to_num((self.hints.float().to(loc.device) - loc).abs(), nan=0.0).amax(dim=-1, keepdim=True)
        scale = torch.where(far > self.distance * scale, far / SCALE_HINT_TARGET_DISTANCE, scale)
        return LocScale(loc, scale)
