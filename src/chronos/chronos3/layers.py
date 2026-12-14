# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
import warnings
from collections.abc import Callable
from typing import NamedTuple

import torch
from einops import rearrange
from packaging import version
from torch import nn

from .config import Chronos3Config


class LocScale(NamedTuple):
    loc: torch.Tensor  # (B, 1)
    scale: torch.Tensor  # (B, 1)
    #: (B, 1) bool: rows kept in raw units (loc 0, scale 1, no arcsinh); None: none
    skip: torch.Tensor | None = None


class Patch(nn.Module):
    def __init__(self, patch_size: int, patch_stride: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.patch_stride = patch_stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., T) -> (..., T / patch_size, patch_size), NaN-padded on the left."""
        remainder = x.shape[-1] % self.patch_size
        if remainder:
            padding = x.new_full((*x.shape[:-1], self.patch_size - remainder), torch.nan)
            x = torch.cat((padding, x), dim=-1)
        return x.unfold(dimension=-1, size=self.patch_size, step=self.patch_stride)


class InstanceNorm(nn.Module):
    """Standardization along the last dim, then arcsinh (``use_arcsinh``)."""

    def __init__(self, eps: float = 1e-5, use_arcsinh: bool = False) -> None:
        super().__init__()
        self.eps = eps
        self.use_arcsinh = use_arcsinh

    def forward(
        self,
        x: torch.Tensor,
        loc_scale: LocScale | None = None,
        adjust_loc_scale: Callable[[LocScale], LocScale] | None = None,
        skip: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, LocScale]:
        """``adjust_loc_scale`` changes the computed ``(loc, scale)``, then rows in ``skip`` ((B,) bool) keep their raw
        values; neither is used with a given ``loc_scale``."""
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        if loc_scale is None:
            loc = torch.nan_to_num(torch.nanmean(x, dim=-1, keepdim=True), nan=0.0)
            scale = torch.nan_to_num((x - loc).square().nanmean(dim=-1, keepdim=True).sqrt(), nan=1.0)
            # constant rows normalize to exactly 0 (their float32 mean can be a few ulps off)
            observed = ~torch.isnan(x)
            hi = torch.where(observed, x, -torch.inf).amax(dim=-1, keepdim=True)
            constant = hi == torch.where(observed, x, torch.inf).amin(dim=-1, keepdim=True)
            loc = torch.where(constant, hi, loc)
            scale = torch.where(constant | (scale == 0), self.eps, scale)
            loc_scale = LocScale(loc, scale)
            if adjust_loc_scale is not None:
                loc_scale = adjust_loc_scale(loc_scale)
            if skip is not None:
                skip = skip.to(device=x.device, dtype=torch.bool).view(-1, 1)
                loc, scale = loc_scale.loc, loc_scale.scale
                loc_scale = LocScale(torch.where(skip, 0.0, loc), torch.where(skip, 1.0, scale), skip)
        loc, scale, skip = loc_scale
        scaled = (x - loc) / scale
        if self.use_arcsinh:
            scaled = _unless(skip, torch.arcsinh, scaled)
        return scaled.to(orig_dtype), loc_scale

    def inverse(self, x: torch.Tensor, loc_scale: LocScale) -> torch.Tensor:
        x = x.to(torch.float32)
        if self.use_arcsinh:
            x = _unless(loc_scale.skip, torch.sinh, x)
        return x * loc_scale.scale + loc_scale.loc


def _unless(skip: torch.Tensor | None, fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """``fn(x)``, except on the rows in ``skip`` ((B, 1) bool)."""
    if skip is None:
        return fn(x)
    return torch.where(skip.view(-1, *([1] * (x.ndim - 1))), x, fn(x))


#: the GPU code with fewer passes (torch's ``rms_norm``, ``kernels.qk_finish``) runs from the torch version it was
#: measured on (its pre-releases and container builds included), so the forecasts of torch below 2.14 and from 2.14
#: on differ by rounding; CHRONOS3_FUSED=0 keeps the step-by-step code
_FUSED = version.parse(torch.__version__).release >= (2, 14) and os.environ.get("CHRONOS3_FUSED") != "0"


def _eager_gpu_inference(x: torch.Tensor) -> bool:
    """Where fewer passes on the GPU replace the step-by-step code, which training, ``torch.compile`` and
    ``torch.jit.trace`` (which would not record the kernel) keep."""
    return (
        _FUSED
        and x.is_cuda
        and not (torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.jit.is_tracing())
    )


#: ``kernels.qk_finish`` per (device, dtype, d_kv), or None where it does not run
_QK_FINISH: dict[tuple[torch.device, torch.dtype, int], Callable[..., torch.Tensor] | None] = {}


def _qk_finish(device: torch.device, dtype: torch.dtype, d_kv: int) -> Callable[..., torch.Tensor] | None:
    """``kernels.qk_finish`` if it runs on ``device`` for this dtype and width (its two forms in ``MHA``, tried once,
    on a few rows; off after a failed call), else None: Triton ships only with torch's Linux GPU builds, and needs a C
    compiler the first time it builds a kernel."""
    if (device, dtype, d_kv) not in _QK_FINISH:
        _QK_FINISH[device, dtype, d_kv] = _try_qk_finish(device, dtype, d_kv)
    return _QK_FINISH[device, dtype, d_kv]


def _try_qk_finish(device: torch.device, dtype: torch.dtype, d_kv: int) -> Callable[..., torch.Tensor] | None:
    if dtype not in (torch.float16, torch.bfloat16, torch.float32) or d_kv < 2 or d_kv & (d_kv - 1):
        return None  # the kernel computes in float32, over half a head at a time (in Triton a power of 2)
    try:
        from .kernels import qk_finish

        x = torch.ones(2, 2, 2, d_kv, dtype=dtype, device=device)
        cos, sin = x[0], torch.zeros_like(x[0])
        qk_finish(x, x[0, 0, 0], 1e-6, x[..., 0].float(), cos, sin, 1)  # the queries' form (length scale)
        qk_finish(x, x[0, 0, 0], 1e-6, None, cos, sin, 1)  # the keys'
    except ImportError:
        return None
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        _without_qk_finish(device, dtype, d_kv, error)
        return None
    return qk_finish


def _without_qk_finish(device: torch.device, dtype: torch.dtype, d_kv: int, error: Exception) -> None:
    _QK_FINISH[device, dtype, d_kv] = None
    warnings.warn(
        f"Chronos-3 runs without its GPU kernel for the attention's queries and keys on {device} ({dtype}, d_kv "
        f"{d_kv}), which is slower (CHRONOS3_FUSED=0 turns off all its fused GPU code): {error!r}"
    )


class RMSNorm(nn.Module):
    """RMS norm with a learned gain: no bias, no mean subtraction."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if _eager_gpu_inference(hidden_states):  # the whole norm in float32 (as the variance below), rounded once
            normed = nn.functional.rms_norm(
                hidden_states.float().contiguous(), self.weight.shape, self.weight.float(), self.variance_epsilon
            )
            return normed.to(self.weight.dtype)
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        scale = torch.rsqrt(variance + self.variance_epsilon)
        if self.weight.dtype not in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states * scale
        elif torch.is_grad_enabled() or torch.compiler.is_compiling() or not hidden_states.is_cuda:
            hidden_states = (hidden_states * scale).to(self.weight.dtype)
        else:  # eager GPU inference: the same float32 product, stored in 16 bits directly (``out`` has no gradient)
            hidden_states = torch.mul(
                hidden_states, scale, out=torch.empty_like(hidden_states, dtype=self.weight.dtype)
            )
        return self.weight * hidden_states


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def turn(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``x`` with each dim pair ``(x1, x2)``, one dim in each half of the last dim, turned to
    ``(x1 cos - x2 sin, x2 cos + x1 sin)``; ``cos`` and ``sin`` hold each pair's value in both halves."""
    if torch.is_grad_enabled() or torch.compiler.is_compiling():  # one expression, which the compiler fuses
        return x * cos.to(x.dtype) + rotate_half(x) * sin.to(x.dtype)
    # eager inference: the same sums without the swapped copy of ``x``
    half = x.shape[-1] // 2
    turned, crossed = x * cos.to(x.dtype), x * sin.to(x.dtype)
    turned[..., :half] -= crossed[..., half:]
    turned[..., half:] += crossed[..., :half]
    return turned


def pair_speeds(d_kv: int, theta: float) -> torch.Tensor:
    """The rotary speed of each of the ``d_kv / 2`` dim pairs."""
    return 1.0 / (theta ** (torch.arange(0, d_kv, 2, dtype=torch.int64).float() / d_kv))


class TimeRoPE(nn.Module):
    """Rotary embedding of the time position, on the even dim pairs (the odd ones are the series phase's)."""

    def __init__(self, d_kv: int, theta: float):
        super().__init__()
        self.d_kv, self.theta = d_kv, theta
        self.inv_freq: torch.Tensor
        self.register_buffer("inv_freq", self.initial_buffers()["inv_freq"], persistent=False)

    def initial_buffers(self) -> dict[str, torch.Tensor]:
        inv_freq = pair_speeds(self.d_kv, self.theta)
        inv_freq[1::2] = 0.0
        return {"inv_freq": inv_freq}

    @torch.no_grad()
    def forward(self, like: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """cos and sin, (B, T, d_kv), in ``like``'s dtype."""
        device_type = like.device.type if like.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = position_ids[..., None].float() * self.inv_freq.float()
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(like.dtype), emb.sin().to(like.dtype)


class SeriesPhase(nn.Module):
    """An angle per series, head and odd dim pair, by which the group attention turns its queries and keys, so a score
    depends on the angle gap of two series: the direction of ``1 + mean over context patches s of
    u(s) exp(-i w_k (s - n))``, with ``u(s)`` a learned linear readout of the RMS-normed state at patch s, ``w_k`` the
    rotary speed of pair k and ``n`` the [REG] position."""

    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.signal = nn.Parameter(torch.zeros(config.num_heads, config.d_model))
        self.variance_epsilon = config.layer_norm_epsilon
        self.d_kv, self.theta = config.d_kv, config.rope_theta
        self.speeds: torch.Tensor
        self.turned: torch.Tensor
        for name, value in self.initial_buffers().items():
            self.register_buffer(name, value, persistent=False)

    def initial_buffers(self) -> dict[str, torch.Tensor]:
        turned = torch.ones(self.d_kv // 2, dtype=torch.bool)
        turned[0::2] = False
        return {"speeds": pair_speeds(self.d_kv, self.theta), "turned": turned}

    def forward(
        self, hidden_states: torch.Tensor, context_mask: torch.Tensor, offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """cos and sin, each (B, num_heads, d_kv), of the angles of the rows of ``hidden_states`` (B, T, d_model),
        from its context patches: the ``context_mask.shape[1]`` positions after the first ``offset``."""
        n = context_mask.shape[1]
        mask = context_mask[..., None].float()
        count = mask.sum(1).clamp_min(1)[..., None]
        device_type = hidden_states.device.type if hidden_states.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            x = hidden_states[:, offset : offset + n].float()
            u = (x @ self.signal.float().T) * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            u = u * mask  # (B, n, heads)
            speeds = self.speeds.float()
            clock = (torch.arange(n, device=x.device) - n).float()[:, None] * speeds  # (n, d_kv / 2)
            sums = u.transpose(1, 2) @ torch.cat((clock.cos(), clock.sin()), -1)  # (B, heads, d_kv)
            k = speeds.shape[0]
            re, im = 1 + sums[..., :k] / count, -sums[..., k:] / count
            r2 = re * re + im * im
            inv = torch.rsqrt(r2.clamp_min(torch.finfo(r2.dtype).tiny))
            cos, sin = torch.where(r2 > 0, re * inv, 1.0), im * inv
            cos, sin = torch.where(self.turned, cos, 1.0), torch.where(self.turned, sin, 0.0)
            return torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)


class MHA(nn.Module):
    """Multi-head attention with QK-norm and no ``1 / sqrt(d_kv)`` scaling (in the query norm's gain)."""

    def __init__(self, config: Chronos3Config, use_rope: bool, logn: bool):
        super().__init__()
        self.n_heads, self.kv_proj_dim = config.num_heads, config.d_kv
        self.inner_dim = self.n_heads * self.kv_proj_dim
        self.dropout = config.dropout_rate
        self.q = nn.Linear(config.d_model, self.inner_dim, bias=False)
        self.k = nn.Linear(config.d_model, self.inner_dim, bias=False)
        self.v = nn.Linear(config.d_model, self.inner_dim, bias=False)
        self.o = nn.Linear(self.inner_dim, config.d_model, bias=False)
        self.q_norm = RMSNorm(self.kv_proj_dim, eps=config.layer_norm_epsilon)
        self.k_norm = RMSNorm(self.kv_proj_dim, eps=config.layer_norm_epsilon)
        self.rope = TimeRoPE(self.kv_proj_dim, config.rope_theta) if use_rope else None
        # length-scaled softmax: the logits x gain_h * log(n) / log(ref), n the keys a query reads
        self.logn_gain = nn.Parameter(torch.ones(self.n_heads)) if logn else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        query_logn: torch.Tensor | None = None,
        rotation: tuple[torch.Tensor, torch.Tensor, int] | None = None,
        num_queries: int | None = None,
    ) -> torch.Tensor:
        """Attention along dim -2 of ``hidden_states`` (L, S, d_model). ``mask``: additive, broadcastable to
        (L, heads, queries, S). ``query_logn``: (L, S) ``log(n) / log(ref)``, with ``logn``. ``rotation``: cos, sin
        (S, heads, d_kv), and how many entries along L, the first ones, are not turned. ``num_queries``: queries
        only at the last positions."""

        def heads(x: torch.Tensor) -> torch.Tensor:
            return x.unflatten(-1, (self.n_heads, self.kv_proj_dim))

        def at_queries(x: torch.Tensor) -> torch.Tensor:
            return x if num_queries is None else x[:, -num_queries:]

        query, key, value = (
            heads(self.q(at_queries(hidden_states))),
            heads(self.k(hidden_states)),
            heads(self.v(hidden_states)),
        )
        factor = None
        if self.logn_gain is not None:
            assert query_logn is not None
            factor = at_queries(query_logn)[..., None] * self.logn_gain  # (L, queries, heads)
        if self.rope is not None:
            assert position_ids is not None
            time_cos, time_sin = (angle.unsqueeze(-2) for angle in self.rope(value, position_ids))
        q_norm, k_norm = self.q_norm, self.k_norm
        qk_finish = None
        # the kernel turns once: by the rotary table, or by the series' angles at every query
        one_turn = (self.rope is None) != (rotation is None) and (rotation is None or num_queries is None)
        if (
            one_turn
            and _eager_gpu_inference(query)
            and query.dtype == q_norm.weight.dtype
            # not an offloaded gain (on "meta" until the norm's own forward loads it)
            and q_norm.weight.device == k_norm.weight.device == query.device
        ):
            qk_finish = _qk_finish(query.device, query.dtype, self.kv_proj_dim)
        if qk_finish is not None:  # the steps of the other branch in one pass over the queries and over the keys
            if rotation is None:
                cos, sin, unturned = time_cos, time_sin, 0
            else:
                cos, sin, unturned = rotation[0].to(value.dtype), rotation[1].to(value.dtype), rotation[2]
            try:
                finished_query = qk_finish(
                    query, q_norm.weight, q_norm.variance_epsilon, factor, at_queries(cos), at_queries(sin), unturned
                )
                key = qk_finish(key, k_norm.weight, k_norm.variance_epsilon, None, cos, sin, unturned)
            except torch.OutOfMemoryError:
                raise
            except Exception as error:  # a form the check did not build: the other branch, from this forward on
                _without_qk_finish(query.device, query.dtype, self.kv_proj_dim, error)
                qk_finish = None
            else:
                query = finished_query
        if qk_finish is None:
            query, key = q_norm(query), k_norm(key)
            if factor is not None:
                query = query * factor[..., None].to(query.dtype)
            if self.rope is not None:
                query, key = turn(query, at_queries(time_cos), at_queries(time_sin)), turn(key, time_cos, time_sin)
            if rotation is not None:
                cos, sin, unturned = rotation
                cos, sin = cos.to(value.dtype), sin.to(value.dtype)
                turned_query, turned_key = turn(query, cos, sin), turn(key, cos, sin)
                if unturned:
                    positions = (torch.arange(key.shape[0], device=key.device) >= unturned)[:, None, None, None]
                    turned_query, turned_key = (
                        torch.where(positions, turned_query, query),
                        torch.where(positions, turned_key, key),
                    )
                query, key = turned_query, turned_key

        query, key, value = (x.transpose(1, 2) for x in (query, key, value))  # (L, heads, S, d_kv)
        if num_queries is not None and mask.shape[-2] > 1:
            mask = mask[..., -num_queries:, :]
        if mask.dtype != query.dtype:
            mask = mask.float().clamp_min(torch.finfo(query.dtype).min).to(query.dtype)
        output = nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0, scale=1.0
        )
        return self.o(output.transpose(1, 2).flatten(-2))


class TimeSelfAttention(nn.Module):
    def __init__(self, config: Chronos3Config, logn: bool = True):
        super().__init__()
        self.self_attention = MHA(config, use_rope=True, logn=logn)
        self.layer_norm = RMSNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        query_logn: torch.Tensor | None = None,
        num_output_positions: int | None = None,
    ) -> torch.Tensor:
        attention_output = self.self_attention(
            self.layer_norm(hidden_states),
            mask=attention_mask,
            position_ids=position_ids,
            query_logn=query_logn,
            num_queries=num_output_positions,
        )
        if num_output_positions is not None:
            hidden_states = hidden_states[:, -num_output_positions:]
        return hidden_states + self.dropout(attention_output)


class GroupSelfAttention(nn.Module):
    """Self-attention across the series of a group (along the batch axis), at each time position."""

    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.self_attention = MHA(config, use_rope=False, logn=True)
        self.layer_norm = RMSNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.series_rope = SeriesPhase(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        query_logn: torch.Tensor | None,
        series_angles: tuple[torch.Tensor, torch.Tensor] | None,
        unturned_positions: int = 0,
    ) -> torch.Tensor:
        """``series_angles``: ``SeriesPhase``'s cos and sin of the rows; the first ``unturned_positions`` positions
        (prefix tokens) are not turned. ``attention_mask`` None: every row is its own group, so each row reads only its
        own value (at every position its own key is kept), and queries, keys and angles are not needed."""
        if attention_mask is None:
            attention = self.self_attention
            return hidden_states + self.dropout(attention.o(attention.v(self.layer_norm(hidden_states))))
        assert series_angles is not None and query_logn is not None
        hidden_states = rearrange(hidden_states, "batch time d -> time batch d")
        attention_output = self.self_attention(
            self.layer_norm(hidden_states),
            mask=attention_mask,
            query_logn=query_logn.transpose(0, 1),
            rotation=(*series_angles, unturned_positions),
        )
        hidden_states = hidden_states + self.dropout(attention_output)
        return rearrange(hidden_states, "time batch d -> batch time d")


class MLP(nn.Module):
    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.wi = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.wo = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.wo(self.dropout(nn.functional.silu(self.wi(hidden_states))))


class FeedForward(nn.Module):
    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.mlp = MLP(config)
        self.layer_norm = RMSNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.dropout(self.mlp(self.layer_norm(hidden_states)))


class ResidualBlock(nn.Module):
    """``output_layer(silu(hidden_layer(x))) + residual_layer(x)``: the patch embeddings and output heads."""

    def __init__(self, in_dim: int, h_dim: int, out_dim: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout_p)
        self.hidden_layer = nn.Linear(in_dim, h_dim)
        self.output_layer = nn.Linear(h_dim, out_dim)
        self.residual_layer = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hidden_layer.weight.dtype == torch.float16:  # the float32 stream of a float16 load
            x = x.to(torch.float16)
        hidden = nn.functional.silu(self.hidden_layer(x))
        return self.dropout(self.output_layer(hidden)) + self.residual_layer(x)


def query_logn(
    group_ids: torch.Tensor, attention_mask: torch.Tensor, uncounted: int, time_ref: float, group_ref: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``log(n) / log(ref)`` (B, T), float32, at each query position of time and group attention: n = the row's kept
    positions except its last ``uncounted`` (time), and the series of the query's group kept at its position (group);
    n >= 1."""
    keep = (attention_mask > 0).float()

    def logn(n: torch.Tensor, ref: float) -> torch.Tensor:
        return 1 + torch.log(n.clamp(min=1) / ref) / math.log(ref)

    device_type = keep.device.type if keep.device.type != "mps" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        time = logn(keep[:, : keep.shape[-1] - uncounted].sum(-1, keepdim=True), time_ref).expand_as(keep)
        same_group = (group_ids[:, None] == group_ids[None, :]).float()
        group = logn(same_group @ keep, group_ref)
    return time, group
