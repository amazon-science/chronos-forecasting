# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The aggregation head: quantiles of the sum, max and min of the target over masks of forecast steps."""

import torch
from einops import rearrange, repeat
from torch import nn

from .config import Chronos3Config
from .layers import FeedForward, ResidualBlock, RMSNorm, TimeSelfAttention

AGGREGATIONS = ("sum", "max", "min")


def masked_aggregates(x: torch.Tensor, mask: torch.Tensor, use_arcsinh: bool) -> torch.Tensor:
    """The mean, max and min of ``x`` (B, C, H) over the steps of each mask (B, K, H): (B, K, 3, C), 0 for an empty
    mask.

    ``x`` is normalized like the model's inputs: ``arcsinh((v - loc) / scale)``. The max and min can be taken on ``x``
    directly. The mean cannot: a window's sum is forecast as its mean times its length, so it must be the mean of the
    values, not of their arcsinh. So the arcsinh is undone before averaging and redone after.
    """
    x = torch.nan_to_num(x)[:, None]  # (B, 1, C, H)
    on = mask[:, :, None] > 0  # (B, K, 1, H)
    some = on.any(-1)
    # padding and steps without a target can hold anything: the clamp keeps sinh finite
    values = torch.sinh(x.clamp(-80, 80)) if use_arcsinh else x
    mean = torch.where(on, values, 0.0).sum(-1) / on.sum(-1).clamp_min(1)
    mean = torch.arcsinh(mean) if use_arcsinh else mean
    largest = torch.where(some, torch.where(on, x, -torch.inf).amax(-1), 0.0)
    smallest = torch.where(some, torch.where(on, x, torch.inf).amin(-1), 0.0)
    return torch.stack([mean, largest, smallest], dim=-2)


def aggregate_loss(
    preds: torch.Tensor, targets: torch.Tensor, num_steps: torch.Tensor, quantiles: torch.Tensor
) -> torch.Tensor:
    """Quantile loss of ``preds`` (B, K, 3, Q) against ``targets`` (B, K, 3, 1): summed over levels, averaged over the
    aggregations and the non-empty masks."""
    loss = 2 * torch.abs((targets - preds) * ((targets <= preds).float() - quantiles.to(preds)))
    loss = loss.sum(-1).mean(-1)  # (B, K)
    aggregated = num_steps > 0
    return torch.where(aggregated, loss, 0.0).sum() / aggregated.sum().clamp_min(1)


class AggregationHead(nn.Module):
    """Starts from the aggregates of the per-step quantiles and adds a learned correction, scaled by 1 - 1/k for k
    masked steps: a one-step aggregate is the per-step forecast, and the max (min) is never below (above) the per-step
    quantiles' max (min). The corrections come from one learned query per aggregation, attending to the forecast
    tokens of the patches with masked steps."""

    def __init__(self, config: Chronos3Config, patch_size: int, num_quantiles: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        d_model, d_ff = config.d_model, config.d_ff
        self.token_block = ResidualBlock(in_dim=d_model + patch_size + 1, h_dim=d_ff, out_dim=d_model)
        self.queries = nn.ParameterList([nn.Parameter(torch.zeros(d_model)) for _ in AGGREGATIONS])
        self.layers = nn.ModuleList(
            [
                m
                for _ in range(config.aggregation_head_num_layers)
                for m in (TimeSelfAttention(config, logn=False), FeedForward(config))
            ]
        )
        self.final_layer_norm = RMSNorm(d_model, eps=config.layer_norm_epsilon)
        self.output_block = ResidualBlock(in_dim=d_model, h_dim=d_ff, out_dim=num_quantiles)

    def forward(
        self, forecast_embeds: torch.Tensor, mask: torch.Tensor, per_step_aggregates: torch.Tensor
    ) -> torch.Tensor:
        """Normalized quantiles of the mean, max and min over each mask, (B, K, 3, Q).

        forecast_embeds: the forecast tokens, (B, N, D).
        mask: (B, K, N * patch_size), the steps aggregated.
        per_step_aggregates: ``masked_aggregates`` of the per-step quantiles, (B, K, 3, Q).
        """
        correction = self._corrections(forecast_embeds, mask).float()  # (B, K, 3, Q)
        gate = (1 - 1 / mask.sum(-1).clamp_min(1))[..., None]
        mean, largest, smallest = per_step_aggregates.unbind(-2)
        softplus = nn.functional.softplus
        return torch.stack(
            [
                mean + gate * correction[..., 0, :],
                largest + gate * softplus(correction[..., 1, :]),
                smallest - gate * softplus(correction[..., 2, :]),
            ],
            dim=-2,
        )

    def _corrections(self, forecast_embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, num_patches, _ = forecast_embeds.shape
        num_masks = mask.shape[1]
        patched_mask = rearrange(mask, "b k (n p) -> b k n p", p=self.patch_size).to(forecast_embeds.dtype)
        log_steps = repeat(torch.log1p(patched_mask.sum((-2, -1))), "b k -> b k n 1", n=num_patches)
        embeds = repeat(forecast_embeds, "b n d -> b k n d", k=num_masks)
        tokens = self.token_block(torch.cat([embeds, patched_mask, log_steps], dim=-1))  # (B, K, N, D)

        num_queries = len(self.queries)
        queries = repeat(torch.stack(list(self.queries)).to(tokens.dtype), "o d -> b k o d", b=batch_size, k=num_masks)
        hidden = rearrange(torch.cat([queries, tokens], dim=-2), "b k n d -> (b k) n d")
        keep = torch.cat([patched_mask.new_ones(batch_size, num_masks, num_queries), patched_mask.sum(-1)], -1) > 0
        attention_mask = torch.where(rearrange(keep, "b k n -> (b k) 1 1 n"), 0.0, torch.finfo(hidden.dtype).min)
        # the queries share position 0
        position_ids = torch.arange(1 - num_queries, num_patches + 1, device=hidden.device).clamp_min(0)
        position_ids = position_ids.expand(hidden.shape[0], -1)
        for layer in self.layers:
            if isinstance(layer, TimeSelfAttention):
                hidden = layer(hidden, attention_mask=attention_mask.to(hidden.dtype), position_ids=position_ids)
            else:
                hidden = layer(hidden)
        out = self.output_block(self.final_layer_norm(hidden[:, :num_queries]))
        return rearrange(out, "(b k) o q -> b k o q", k=num_masks)
