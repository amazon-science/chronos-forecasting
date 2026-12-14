# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple, cast

import torch
from einops import rearrange, repeat
from torch import nn
from transformers import initialization as init
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import ModelOutput

from .aggregation import AggregationHead, aggregate_loss, masked_aggregates
from .config import Chronos3Config, Chronos3ForecastingConfig, Chronos3TextConfig
from .layers import (
    FeedForward,
    GroupSelfAttention,
    InstanceNorm,
    LocScale,
    Patch,
    ResidualBlock,
    RMSNorm,
    SeriesPhase,
    TimeRoPE,
    TimeSelfAttention,
    query_logn,
)
from .text.encoding import Chronos3TextInputs
from .text_layers import FrameToken, ScaleHints, TextPrefix


@dataclass
class Chronos3Output(ModelOutput):
    loss: torch.Tensor | None = None
    quantile_preds: torch.Tensor | None = None  # (B, num_quantiles, H)
    aggregate_preds: torch.Tensor | None = None  # (B, num_masks, 3, num_quantiles): sum, max, min, in this order


class Chronos3Embedding(NamedTuple):
    """The encoder input ``[context patches, [REG], future patches]``, and what the decoding reads back."""

    inputs_embeds: torch.Tensor  # (B, T, d_model)
    attention_mask: torch.Tensor  # (B, T)
    position_ids: torch.Tensor  # (B, T)
    patched_context_mask: torch.Tensor  # (B, num_context_patches) bool
    patched_future_covariates_mask: torch.Tensor  # (B, num_output_patches, patch_size)
    loc_scale: LocScale
    num_output_patches: int
    future_target: torch.Tensor | None
    future_target_mask: torch.Tensor | None


class Chronos3EncoderBlock(nn.Module):
    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.layer = nn.ModuleList([TimeSelfAttention(config), GroupSelfAttention(config), FeedForward(config)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        group_time_mask: torch.Tensor | None,
        time_query_logn: torch.Tensor,
        group_query_logn: torch.Tensor | None,
        context_mask: torch.Tensor,
        offset: int = 0,
        num_output_positions: int | None = None,
        angles_from_input: bool = False,
    ) -> torch.Tensor:
        """``context_mask`` (B, num_context_patches): the observed context patches, ``offset`` positions in (the prefix
        tokens), which the series phase reads: from the states after the time attention, or from the block's input with
        ``angles_from_input``. With ``num_output_positions``, the output holds only the last positions."""
        block_input = hidden_states
        time_attention, group_attention, feed_forward = self.layer
        hidden_states = time_attention(
            hidden_states, attention_mask, position_ids, time_query_logn, num_output_positions=num_output_positions
        )
        angles = None
        if group_time_mask is not None:  # None: every row is its own group (no angles, no group mask)
            source = block_input if angles_from_input or num_output_positions is not None else hidden_states
            angles = cast(GroupSelfAttention, group_attention).series_rope(source, context_mask, offset)
            if num_output_positions is not None:
                assert group_query_logn is not None
                group_time_mask = group_time_mask[-num_output_positions:]
                group_query_logn = group_query_logn[:, -num_output_positions:]
        hidden_states = group_attention(
            hidden_states,
            group_time_mask,
            group_query_logn,
            angles,
            unturned_positions=0 if num_output_positions is not None else offset,
        )
        return feed_forward(hidden_states)


class Chronos3Encoder(nn.Module):
    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.config = config
        self.block = nn.ModuleList([Chronos3EncoderBlock(config) for _ in range(config.num_layers)])
        self.final_layer_norm = RMSNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        group_ids: torch.Tensor,
        position_ids: torch.Tensor,
        context_mask: torch.Tensor,
        num_output_patches: int,
        offset: int = 0,
        num_output_positions: int | None = None,
        singleton_groups: bool = False,
    ) -> torch.Tensor:
        """The hidden states (B, T, d_model), or (B, num_output_positions, d_model): then the last block runs only
        there. ``num_output_patches``: the forecast tokens at the end of each row, which the time attention's length
        scale does not count. ``singleton_groups``: every row is its own group, so the group attention reads only the
        row's own value: the same output at every kept position, without the group mask, queries and keys (masked
        positions, which no kept position reads, then hold the row's own value instead of the batch average)."""
        dtype = inputs_embeds.dtype
        time_mask = ((1.0 - attention_mask.to(dtype)) * torch.finfo(dtype).min)[:, None, None, :]
        group_time_mask = None
        if not singleton_groups:
            same_group = (group_ids[:, None] == group_ids[None, :]).to(attention_mask.dtype)
            group_time_mask = torch.einsum("qb, bt -> tqb", same_group, attention_mask).contiguous()[:, None]
            mask_dtype = group_time_mask.dtype if torch.is_floating_point(group_time_mask) else dtype
            group_time_mask = (1.0 - group_time_mask) * torch.finfo(mask_dtype).min
        time_logn, group_logn = query_logn(
            group_ids, attention_mask, num_output_patches, self.config.logn_ref_time, self.config.logn_ref_group
        )

        hidden_states = self.dropout(inputs_embeds)
        for i, block in enumerate(self.block):
            last = i == len(self.block) - 1
            hidden_states = block(
                hidden_states,
                position_ids=position_ids,
                attention_mask=time_mask,
                group_time_mask=group_time_mask,
                time_query_logn=time_logn,
                group_query_logn=group_logn,
                context_mask=context_mask,
                offset=offset,
                num_output_positions=num_output_positions if last else None,
                angles_from_input=last,
            )
        return self.dropout(self.final_layer_norm(hidden_states))


class Chronos3Model(PreTrainedModel):
    config_class = Chronos3Config  # type: ignore[assignment]
    _no_split_modules = ["Chronos3EncoderBlock"]
    _supports_sdpa = True
    # float16 loads only: the residual stream stays in float32
    _keep_in_fp32_modules = ["shared", "input_patch_embedding", "output_patch_embedding", "final_layer_norm"]  # type: ignore[assignment]

    def __init__(self, config: Chronos3Config):
        super().__init__(config)
        self.config: Chronos3Config
        self.chronos_config = Chronos3ForecastingConfig(**config.chronos_config)
        config.chronos_config = vars(self.chronos_config).copy()
        cc = self.chronos_config

        self.shared = nn.Embedding(2 if cc.use_reg_token else 1, config.d_model)  # [PAD], [REG]
        self.input_patch_embedding = ResidualBlock(
            in_dim=3 * cc.input_patch_size,  # time encoding, values, observed mask
            h_dim=config.d_ff,
            out_dim=config.d_model,
            dropout_p=config.dropout_rate,
        )
        self.patch = Patch(cc.input_patch_size, cc.input_patch_stride)
        self.instance_norm = InstanceNorm(use_arcsinh=cc.use_arcsinh)
        self.encoder = Chronos3Encoder(config)

        self.num_quantiles = len(cc.quantiles)
        self.median_index = cc.quantiles.index(0.5)
        self.quantiles: torch.Tensor
        self.quantile_increment_scale: torch.Tensor
        for name, value in self.initial_buffers().items():
            self.register_buffer(name, value, persistent=False)
        self.output_patch_embedding = ResidualBlock(
            in_dim=config.d_model,
            h_dim=config.d_ff,
            out_dim=self.num_quantiles * cc.output_patch_size,
            dropout_p=config.dropout_rate,
        )
        self.aggregation_head = (
            AggregationHead(config, cc.output_patch_size, self.num_quantiles) if config.use_aggregation_head else None
        )

        # trained with text: text tokens (the no-text token without text) and a frame token in every forward
        tc = None if config.text_config is None else Chronos3TextConfig(**config.text_config)
        self.text_config = tc
        if tc is not None:
            config.text_config = vars(tc).copy()
        self.text = TextPrefix(config, tc) if tc is not None else None
        self.frame = FrameToken(config) if tc is not None else None
        self.post_init()

    def initial_buffers(self) -> dict[str, torch.Tensor]:
        quantiles = self.chronos_config.quantiles
        # non-crossing head: the median, and softplus increments scaled by the standard-normal quantile gaps / ln 2
        gaps = torch.special.ndtri(torch.tensor(quantiles, dtype=torch.float64)).diff() / math.log(2.0)
        m = self.median_index
        return {
            "quantiles": torch.tensor(quantiles, dtype=torch.float32),
            "quantile_increment_scale": torch.cat([gaps[:m], gaps.new_zeros(1), gaps[m:]]).to(torch.float32),
        }

    def _init_weights(self, module: nn.Module) -> None:
        std = 0.02
        if isinstance(module, nn.Linear):
            init.normal_(module.weight, 0.0, std)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, 0.0, std)
        elif isinstance(module, RMSNorm):
            init.ones_(module.weight)
        # non-persistent buffers are not in the checkpoint, and transformers v5 loads on the meta device
        if isinstance(module, (Chronos3Model, TimeRoPE, SeriesPhase)):
            for name, value in module.initial_buffers().items():
                init.copy_(getattr(module, name), value)

    def _validate_input(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor | None,
        group_ids: torch.Tensor | None,
        future_covariates: torch.Tensor | None,
        future_covariates_mask: torch.Tensor | None,
        num_output_patches: int,
        future_target: torch.Tensor | None,
        future_target_mask: torch.Tensor | None,
    ) -> None:
        if num_output_patches < 1:
            raise ValueError(f"num_output_patches must be >= 1, found {num_output_patches}")
        horizon = num_output_patches * self.chronos_config.output_patch_size
        batch_size = context.shape[0]
        if context.ndim != 2:
            raise ValueError(f"context must have shape (batch_size, context_length), found {tuple(context.shape)}")
        if context_mask is not None and context_mask.shape != context.shape:
            raise ValueError(f"context_mask must have shape {tuple(context.shape)}, found {tuple(context_mask.shape)}")
        if group_ids is not None and group_ids.shape != (batch_size,):
            raise ValueError(f"group_ids must have shape (batch_size,), found {tuple(group_ids.shape)}")
        for name, x, x_mask in (
            ("future_covariates", future_covariates, future_covariates_mask),
            ("future_target", future_target, future_target_mask),
        ):
            if x is None:
                if x_mask is not None:
                    raise ValueError(f"{name}_mask needs {name}")
                continue
            if x.ndim != 2 or x.shape[0] != batch_size:
                raise ValueError(f"{name} must have shape (batch_size={batch_size}, length), found {tuple(x.shape)}")
            if x.shape[-1] > horizon:
                raise ValueError(f"{name} is longer ({x.shape[-1]}) than num_output_patches x patch size ({horizon})")
            if x_mask is not None and x_mask.shape != x.shape:
                raise ValueError(f"{name}_mask must have shape {tuple(x.shape)}, found {tuple(x_mask.shape)}")
        if (
            future_covariates is not None
            and future_target is not None
            and future_target.shape != future_covariates.shape
        ):
            raise ValueError("future_target and future_covariates must have the same shape")

    def _time_encoding(self, start: int, length: int, batch_size: int, patch_size: int) -> torch.Tensor:
        """The steps ``start .. start + length - 1`` / ``time_encoding_scale``, as (B, length / patch_size, patch_size)."""
        steps = torch.arange(start, start + length, device=self.device, dtype=torch.float32)
        steps = repeat(steps, "(n p) -> b n p", b=batch_size, p=patch_size)
        scale = self.chronos_config.time_encoding_scale
        assert scale is not None  # set by the config
        return steps.div(scale).to(self.dtype)

    def _prepare_patched_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor | None,
        adjust_loc_scale: Callable[[LocScale], LocScale] | None = None,
        norm_skip: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, LocScale]:
        if context_mask is not None:  # masked steps must not move the instance norm
            context = torch.where(context_mask > 0, context, torch.nan)
        context_mask = (
            context_mask.to(context.dtype) if context_mask is not None else (~torch.isnan(context)).to(context.dtype)
        )
        length = self.chronos_config.context_length
        context, context_mask = context[..., -length:], context_mask[..., -length:]
        context, loc_scale = self.instance_norm(context, adjust_loc_scale=adjust_loc_scale, skip=norm_skip)
        context, context_mask = context.to(self.dtype), context_mask.to(self.dtype)

        patched_context = self.patch(context)
        patched_mask = torch.nan_to_num(self.patch(context_mask), nan=0.0)
        patched_context = torch.where(patched_mask > 0.0, patched_context, 0.0)
        attention_mask = patched_mask.sum(dim=-1) > 0  # a patch with at least one observed step
        batch_size, num_patches = attention_mask.shape
        patch_size = self.chronos_config.input_patch_size
        time = self._time_encoding(-num_patches * patch_size, num_patches * patch_size, batch_size, patch_size)
        return torch.cat([time, patched_context, patched_mask], dim=-1), attention_mask, loc_scale

    def _prepare_patched_future(
        self,
        future_covariates: torch.Tensor | None,
        future_covariates_mask: torch.Tensor | None,
        loc_scale: LocScale,
        num_output_patches: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        patch_size = self.chronos_config.output_patch_size
        horizon = num_output_patches * patch_size
        if future_covariates is not None:
            future_covariates = self.instance_norm(future_covariates, loc_scale)[0].to(self.dtype)
            check_nans = future_covariates_mask is not None  # only a caller's mask can leave NaNs unmasked
            if future_covariates_mask is None:
                future_covariates_mask = (~torch.isnan(future_covariates)).to(future_covariates.dtype)
            future_covariates = torch.where(future_covariates_mask > 0.0, future_covariates, 0.0)
            if check_nans and torch.isnan(future_covariates).any():
                raise ValueError("future_covariates holds NaNs that future_covariates_mask does not mask")
            pad = horizon - future_covariates.shape[-1]
            future_covariates = nn.functional.pad(future_covariates, (0, pad))
            future_covariates_mask = nn.functional.pad(future_covariates_mask.to(future_covariates.dtype), (0, pad))
            covariates = rearrange(future_covariates, "b (n p) -> b n p", p=patch_size)
            covariates_mask = rearrange(future_covariates_mask, "b (n p) -> b n p", p=patch_size)
        else:
            covariates = torch.zeros(batch_size, num_output_patches, patch_size, device=self.device, dtype=self.dtype)
            covariates_mask = torch.zeros_like(covariates)
        time = self._time_encoding(0, horizon, batch_size, patch_size)
        return torch.cat([time, covariates, covariates_mask], dim=-1), covariates_mask

    def _embed(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
        future_covariates: torch.Tensor | None = None,
        future_covariates_mask: torch.Tensor | None = None,
        num_output_patches: int = 1,
        future_target: torch.Tensor | None = None,
        future_target_mask: torch.Tensor | None = None,
        adjust_loc_scale: Callable[[LocScale], LocScale] | None = None,
        norm_skip: torch.Tensor | None = None,
    ) -> Chronos3Embedding:
        """The encoder input ``[context patches, [REG], future patches]``. ``adjust_loc_scale`` changes the computed
        ``(loc, scale)`` of the instance norm; rows in ``norm_skip`` ((B,) bool) are not normalized."""
        self._validate_input(
            context,
            context_mask,
            group_ids,
            future_covariates,
            future_covariates_mask,
            num_output_patches,
            future_target,
            future_target_mask,
        )
        batch_size = context.shape[0]
        patched_context, attention_mask, loc_scale = self._prepare_patched_context(
            context, context_mask, adjust_loc_scale, norm_skip
        )
        patched_context_mask = attention_mask
        inputs_embeds = self.input_patch_embedding(patched_context)
        attention_mask = attention_mask.to(self.dtype)
        if self.chronos_config.use_reg_token:
            reg_ids = torch.ones((batch_size, 1), dtype=torch.long, device=inputs_embeds.device)
            inputs_embeds = torch.cat([inputs_embeds, self.shared(reg_ids).to(inputs_embeds.dtype)], dim=-2)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(batch_size, 1)], dim=-1)

        patched_future, covariates_mask = self._prepare_patched_future(
            future_covariates, future_covariates_mask, loc_scale, num_output_patches, batch_size
        )
        inputs_embeds = torch.cat([inputs_embeds, self.input_patch_embedding(patched_future)], dim=-2)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones(batch_size, num_output_patches)], dim=-1)
        return Chronos3Embedding(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=torch.arange(inputs_embeds.shape[1], device=self.device).expand(batch_size, -1),
            patched_context_mask=patched_context_mask,
            patched_future_covariates_mask=covariates_mask,
            loc_scale=loc_scale,
            num_output_patches=num_output_patches,
            future_target=future_target,
            future_target_mask=future_target_mask,
        )

    @torch.compiler.disable
    def _monotone_quantiles(self, head_output: torch.Tensor) -> torch.Tensor:
        """(B, Q, H) head output -> quantiles non-decreasing along Q, float32: the median channel, plus (above) or
        minus (below) the cumulative sums of the scaled softplus increments."""
        m = self.median_index
        head_output = head_output.float()
        median = head_output[:, m : m + 1]
        increments = nn.functional.softplus(head_output) * self.quantile_increment_scale.float()[:, None]
        upper = median + increments[:, m + 1 :].cumsum(dim=1)
        lower = median - increments[:, :m].flip(1).cumsum(dim=1).flip(1)
        return torch.cat([lower, median, upper], dim=1)

    def _normalized_quantiles(self, forecast_embeds: torch.Tensor) -> torch.Tensor:
        """(B, Q, n * P) quantiles in normalized units, from the n forecast tokens (B, n, d_model)."""
        out = rearrange(
            self.output_patch_embedding(forecast_embeds),
            "b n (q p) -> b q (n p)",
            q=self.num_quantiles,
            p=self.chronos_config.output_patch_size,
        )
        return self._monotone_quantiles(out)

    def _quantile_loss(
        self, quantile_preds: torch.Tensor, embedding: Chronos3Embedding, covariates_mask: torch.Tensor
    ) -> torch.Tensor:
        """The quantile loss in normalized units, summed over levels and averaged over all steps of the horizon and the
        batch; steps with a known future covariate or a missing target add 0 (they still count in the average)."""
        future_target = embedding.future_target
        assert future_target is not None
        target = self.instance_norm(future_target, embedding.loc_scale)[0].unsqueeze(1).to(self.device)
        target_mask = (
            embedding.future_target_mask.unsqueeze(1).to(self.device)
            if embedding.future_target_mask is not None
            else ~torch.isnan(target)
        ).float()
        target = torch.where(target_mask > 0.0, target, 0.0)
        pad = quantile_preds.shape[-1] - target.shape[-1]
        target, target_mask = nn.functional.pad(target, (0, pad)), nn.functional.pad(target_mask, (0, pad))
        quantiles = self.quantiles.view(1, -1, 1)
        loss = 2 * torch.abs((target - quantile_preds) * ((target <= quantile_preds).float() - quantiles))
        loss_mask = target_mask.float() * (1 - rearrange(covariates_mask, "b n p -> b 1 (n p)"))
        return (loss * loss_mask).mean(dim=-1).sum(dim=-1).mean()

    def _aggregates(
        self,
        forecast_embeds: torch.Tensor,
        quantile_preds: torch.Tensor,
        embedding: Chronos3Embedding,
        aggregation_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The quantiles of the sum, max and min over each mask of ``aggregation_mask`` (B, K, T <= H), unscaled,
        (B, K, 3, Q), and their loss with a future target, from the normalized per-step ``quantile_preds`` (B, Q, H).
        Steps with a known future covariate or a missing target are left out of the masks."""
        if self.aggregation_head is None:
            raise ValueError("aggregation_mask needs a model with use_aggregation_head=True")
        batch_size, _, horizon = quantile_preds.shape
        if (
            aggregation_mask.ndim != 3
            or aggregation_mask.shape[0] != batch_size
            or aggregation_mask.shape[-1] > horizon
        ):
            raise ValueError(
                f"aggregation_mask must be (batch_size={batch_size}, num_masks, length <= {horizon}), "
                f"found {tuple(aggregation_mask.shape)}"
            )
        if not self.training and not (aggregation_mask > 0).any(-1).all():
            raise ValueError("aggregation_mask: every mask needs at least one step")
        mask = nn.functional.pad((aggregation_mask > 0).float(), (0, horizon - aggregation_mask.shape[-1]))
        mask = mask * (1 - rearrange(embedding.patched_future_covariates_mask, "b n p -> b 1 (n p)").float())
        target = None
        if embedding.future_target is not None:
            target = embedding.future_target.to(device=self.device, dtype=torch.float32)
            target = nn.functional.pad(target, (0, horizon - target.shape[-1]), value=torch.nan)
            if embedding.future_target_mask is not None:
                target_mask = embedding.future_target_mask.to(self.device) > 0
                target_mask = nn.functional.pad(target_mask, (0, horizon - target_mask.shape[-1]))
                target = torch.where(target_mask, target, torch.nan)
            mask = mask * ~torch.isnan(target)[:, None]
        num_steps = mask.sum(-1)  # (B, K)

        loc_scale = embedding.loc_scale
        per_step = masked_aggregates(quantile_preds.detach(), mask, self.instance_norm.use_arcsinh)
        preds = self.aggregation_head(forecast_embeds, mask, per_step_aggregates=per_step)  # (B, K, 3, Q)
        loss = None
        if target is not None:
            normalized_target = self.instance_norm(target, loc_scale)[0][:, None]
            targets = masked_aggregates(normalized_target, mask, self.instance_norm.use_arcsinh)
            loss = aggregate_loss(preds, targets, num_steps, self.quantiles)
            preds = preds.detach()
        if not self.training:  # min <= mean <= max
            mean, largest, smallest = preds.unbind(-2)
            preds = torch.stack([torch.minimum(torch.maximum(mean, smallest), largest), largest, smallest], dim=-2)
        unscaled = self.instance_norm.inverse(preds.flatten(1), loc_scale).view_as(preds)
        # the sum was forecast as the mean
        aggregates = torch.cat([unscaled[:, :, :1] * num_steps[..., None, None], unscaled[:, :, 1:]], dim=2)
        if not self.training:
            aggregates = aggregates.cummax(dim=-1).values
        return aggregates, loss

    def decode(
        self,
        hidden_states: torch.Tensor,
        embedding: Chronos3Embedding,
        aggregation_mask: torch.Tensor | None = None,
    ) -> Chronos3Output:
        """The forecast from the encoder's hidden states, whose last ``num_output_patches`` positions are the
        forecast tokens."""
        batch_size, num_output_patches = hidden_states.shape[0], embedding.num_output_patches
        forecast_embeds = hidden_states[:, -num_output_patches:]
        quantile_preds = self._normalized_quantiles(forecast_embeds)
        loss = None
        if embedding.future_target is not None:
            loss = self._quantile_loss(quantile_preds, embedding, embedding.patched_future_covariates_mask)
            quantile_preds = quantile_preds.detach()  # no gradient through the unscaling (sinh overflows)

        aggregate_preds = None
        if aggregation_mask is not None:
            aggregate_preds, aggregate_loss_ = self._aggregates(
                forecast_embeds, quantile_preds, embedding, aggregation_mask
            )
            if aggregate_loss_ is not None:
                assert loss is not None
                loss = loss + aggregate_loss_

        quantile_preds = self.instance_norm.inverse(quantile_preds.flatten(1), embedding.loc_scale)
        quantile_preds = quantile_preds.view(batch_size, self.num_quantiles, -1)
        if not self.training:  # exact monotonicity on any device
            quantile_preds = quantile_preds.cummax(dim=1).values
        return Chronos3Output(loss=loss, quantile_preds=quantile_preds, aggregate_preds=aggregate_preds)

    def forward(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
        future_covariates: torch.Tensor | None = None,
        future_covariates_mask: torch.Tensor | None = None,
        num_output_patches: int = 1,
        future_target: torch.Tensor | None = None,
        future_target_mask: torch.Tensor | None = None,
        aggregation_mask: torch.Tensor | None = None,
        text: Chronos3TextInputs | None = None,
    ) -> Chronos3Output:
        """Forecast quantiles for each row of ``context``, optionally conditioned on text.

        Parameters
        ----------
        context
            (batch_size, context_length) past values, NaN where missing.
        context_mask
            Same shape as ``context``: 1 where observed. Default: from the NaNs of ``context``.
        group_ids
            (batch_size,): rows with the same id form a group (a multivariate task: targets and covariates), whose
            series attend to each other. Default: every row on its own.
        future_covariates
            (batch_size, future_length) known future values, NaN where unknown (the rows to forecast).
        future_covariates_mask
            Same shape as ``future_covariates``: 1 where known. Default: from its NaNs.
        num_output_patches
            The horizon in output patches; it must cover ``future_covariates`` and ``future_target``.
        future_target
            (batch_size, future_length) targets: the output then holds the training loss.
        future_target_mask
            Same shape as ``future_target``: 1 where observed. Default: from its NaNs.
        aggregation_mask
            (batch_size, num_masks, future_length), the steps > 0 aggregated, with ``use_aggregation_head``: also
            forecast the quantiles of the sum, max and min of the target over each mask. Not with ``text``.
        text
            Experimental: the text the rows are conditioned on (``Chronos3TextInputs``), for a model with
            ``text_config``. A text model always adds the task and variate text tokens and a frame token per row;
            without ``text``, the text tokens are the learned no-text token.

        Returns
        -------
        Chronos3Output with ``quantile_preds`` (batch_size, num_quantiles, num_output_patches * output_patch_size),
        ``aggregate_preds`` (batch_size, num_masks, 3, num_quantiles), the sum, max and min in this order, with
        ``aggregation_mask``, and ``loss`` with ``future_target``.
        """
        hidden_states, embedding = self.encode(
            context,
            context_mask,
            group_ids,
            future_covariates,
            future_covariates_mask,
            num_output_patches,
            future_target,
            future_target_mask,
            aggregation_mask,
            text,
            num_output_positions=num_output_patches,
        )
        return self.decode(hidden_states, embedding, aggregation_mask)

    def encode(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
        future_covariates: torch.Tensor | None = None,
        future_covariates_mask: torch.Tensor | None = None,
        num_output_patches: int = 1,
        future_target: torch.Tensor | None = None,
        future_target_mask: torch.Tensor | None = None,
        aggregation_mask: torch.Tensor | None = None,
        text: Chronos3TextInputs | None = None,
        num_output_positions: int | None = None,
    ) -> tuple[torch.Tensor, Chronos3Embedding]:
        """The encoder's hidden states for ``forward``'s inputs, and the embedding they came from. With
        ``num_output_positions``, the last layer runs only at the last positions (``forward``: the
        ``num_output_patches`` forecast positions); None: all positions, text tokens first."""
        # integer inputs would be truncated after the norm
        context = context if context.is_floating_point() else context.float()
        if future_covariates is not None and not future_covariates.is_floating_point():
            future_covariates = future_covariates.float()
        if future_target is not None and not future_target.is_floating_point():
            future_target = future_target.float()
        batch_size = context.shape[0]
        # every row its own group, at inference (callers pass None for that, which needs no device sync); training
        # keeps the group attention, whose dropout and parameters the shortcut would leave out
        singleton_groups = group_ids is None and not self.training
        if group_ids is None:
            group_ids = torch.arange(batch_size, dtype=torch.long, device=self.device)
        adjust_loc_scale, norm_skip = None, None
        if text is not None:
            self._validate_text(text, batch_size, aggregation_mask)
            if text.scale_hints is not None:
                assert self.text_config is not None and self.text_config.scale_hint_distance is not None
                adjust_loc_scale = ScaleHints(text.scale_hints, self.text_config.scale_hint_distance)
            if text.row_tags is not None:  # position rows are 0/1 indicators, read in raw units
                norm_skip = text.row_tags.to(self.device) >= 0
        embedding = self._embed(
            context,
            context_mask,
            group_ids,
            future_covariates,
            future_covariates_mask,
            num_output_patches,
            future_target,
            future_target_mask,
            adjust_loc_scale=adjust_loc_scale,
            norm_skip=norm_skip,
        )
        inputs_embeds, attention_mask, position_ids = (
            embedding.inputs_embeds,
            embedding.attention_mask,
            embedding.position_ids,
        )
        num_text_tokens = 0
        if self.text_config is not None:
            inputs_embeds, attention_mask, position_ids, num_text_tokens = self._prepend_text_tokens(
                embedding, context, context_mask, group_ids, text
            )
        hidden_states = self.encoder(
            inputs_embeds,
            attention_mask=attention_mask,
            group_ids=group_ids,
            position_ids=position_ids,
            context_mask=embedding.patched_context_mask,
            num_output_patches=num_output_patches,
            offset=num_text_tokens,
            num_output_positions=num_output_positions,
            singleton_groups=singleton_groups,
        )
        return hidden_states, embedding

    def _validate_text(self, text: Chronos3TextInputs, batch_size: int, aggregation_mask: torch.Tensor | None) -> None:
        tc = self.text_config
        if tc is None:
            raise ValueError("text: this model has no text_config (a checkpoint trained without text)")
        if text.row_tags is not None:
            tags = text.row_tags
            if tc.num_row_tags is None:
                raise ValueError("text.row_tags: this model was not trained with position rows")
            if tags.shape != (batch_size,) or tags.is_floating_point() or (tags >= tc.num_row_tags).any():
                raise ValueError(
                    f"text.row_tags must be integers below num_row_tags={tc.num_row_tags} of shape ({batch_size},), "
                    f"found {tags.dtype} of shape {tuple(tags.shape)}"
                )
        if aggregation_mask is not None:
            raise ValueError(
                "aggregation_mask cannot be combined with text: the aggregation head does not support text"
            )
        embeds, mask = text.embeds, text.mask
        if embeds is None:
            if mask is not None:
                raise ValueError("text.mask needs text.embeds")
        else:
            if (
                embeds.ndim != 3
                or embeds.shape[0] != batch_size
                or embeds.shape[1] < 1
                or embeds.shape[-1] != tc.embed_dim
            ):
                raise ValueError(
                    f"text.embeds must have shape (batch_size={batch_size}, num_slots >= 1, "
                    f"embed_dim={tc.embed_dim}), found {tuple(embeds.shape)}"
                )
            if mask is not None and (mask.shape != embeds.shape[:2] or mask.dtype != torch.bool):
                raise ValueError(
                    f"text.mask must be bool of shape {tuple(embeds.shape[:2])}, "
                    f"found {mask.dtype} of shape {tuple(mask.shape)}"
                )
        if text.scale_hints is not None:
            if tc.scale_hint_distance is None:
                raise ValueError("text.scale_hints: this model was not trained with them")
            hints = text.scale_hints
            if hints.ndim != 2 or hints.shape[0] != batch_size or hints.shape[1] < 1:
                raise ValueError(
                    f"text.scale_hints must have shape ({batch_size}, num_hints >= 1), found {tuple(hints.shape)}"
                )
            if torch.isinf(hints).any():
                raise ValueError("text.scale_hints must be finite or NaN (no hint)")

    def _prepend_text_tokens(
        self,
        embedding: Chronos3Embedding,
        context: torch.Tensor,
        context_mask: torch.Tensor | None,
        group_ids: torch.Tensor,
        text: Chronos3TextInputs | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """``[task token | text | frame token | series tokens]``, their attention mask and positions, and the number of
        text tokens. The task token and the text slots without ``text`` are the no-text token. The text tokens sit one
        position before the first observed context patch of the row's group, so a forecast does not depend on how far a
        batch left-pads its row (also when a row of the group has no observed patch, unless
        ``Chronos3TextConfig.anchor_skips_unobserved_rows`` is off)."""
        assert self.text is not None and self.frame is not None
        text = text if text is not None else Chronos3TextInputs()
        batch_size = embedding.inputs_embeds.shape[0]
        dtype, device = self.dtype, self.device
        if context_mask is not None:
            context = torch.where(context_mask.bool(), context, torch.nan)
        frame = self.frame(embedding.loc_scale, context[..., -self.chronos_config.context_length :], dtype)
        parts = [
            self.text(None, None, batch_size, dtype, device),
            self.text(text.embeds, text.mask, batch_size, dtype, device, row_tags=text.row_tags),
            (frame, torch.ones(batch_size, 1, dtype=torch.bool, device=device)),
        ]

        text_tokens = torch.cat([t for t, _ in parts], dim=1)
        num_text_tokens = text_tokens.shape[1]
        inputs_embeds = torch.cat([text_tokens, embedding.inputs_embeds], dim=-2)
        text_mask = torch.cat([m for _, m in parts], dim=1).to(dtype)
        attention_mask = torch.cat([text_mask, embedding.attention_mask], dim=-1)

        skip = self.text_config is not None and self.text_config.anchor_skips_unobserved_rows
        anchor = _first_observed_position(embedding.patched_context_mask, embedding.position_ids, group_ids, skip) - 1
        position_ids = torch.cat(
            [anchor.unsqueeze(1).expand(batch_size, num_text_tokens), embedding.position_ids], dim=-1
        )
        return inputs_embeds, attention_mask, position_ids, num_text_tokens


def _first_observed_position(
    patched_context_mask: torch.Tensor,
    position_ids: torch.Tensor,
    group_ids: torch.Tensor,
    skip_unobserved: bool = False,
) -> torch.Tensor:
    """Per row, the position of the first observed context patch of its group (the earliest over the group's rows). A
    row without an observed patch counts as position 0 of the padded batch."""
    first = patched_context_mask.to(torch.uint8).argmax(dim=-1, keepdim=True)
    position = position_ids.gather(1, first).squeeze(1)
    none = torch.iinfo(position.dtype).max
    position = torch.where(patched_context_mask.any(dim=-1), position, none if skip_unobserved else position_ids[:, 0])
    inverse = (group_ids[:, None] == group_ids[None, :]).to(torch.uint8).argmax(dim=-1)  # the group's first row
    per_group = torch.full_like(position, none)
    per_group = per_group.scatter_reduce(0, inverse, position, reduce="amin", include_self=True)[inverse]
    if not skip_unobserved:
        return per_group
    return torch.where(per_group == none, position_ids[:, patched_context_mask.shape[1] - 1], per_group)
