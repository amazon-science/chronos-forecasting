# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""A GPU kernel for eager inference, written in Triton (which torch's Linux GPU builds ship with)."""

import torch
import triton
import triton.language as tl


# the sizes are not specialized on (Triton by default builds a kernel per size == 1 and per size divisible by 16), so
# the one kernel per dtype, width and factor that ``layers._qk_finish`` tries out is the one that later runs
@triton.jit(do_not_specialize=["rows", "table_div", "table_rows", "unturned_rows"])
def _qk_finish(
    x_ptr, out_ptr, gain_ptr, factor_ptr, cos_ptr, sin_ptr, rows, table_div, table_rows, unturned_rows, eps,
    D: tl.constexpr, HALF: tl.constexpr, R: tl.constexpr, HAS_FACTOR: tl.constexpr, HAS_TABLE: tl.constexpr,
):  # fmt: skip
    r = (tl.program_id(0) * R + tl.arange(0, R)).to(tl.int64)  # this program's rows of D values
    live = r < rows
    live2 = live[:, None]
    c = tl.arange(0, HALF)
    off = r[:, None] * D + c[None, :]  # the first half of each row; the other dim of each pair is HALF further
    lo = tl.load(x_ptr + off, mask=live2, other=0.0).to(tl.float32)
    hi = tl.load(x_ptr + off + HALF, mask=live2, other=0.0).to(tl.float32)
    scale = tl.rsqrt((tl.sum(lo * lo, axis=1) + tl.sum(hi * hi, axis=1)) / D + eps)
    g_lo = tl.load(gain_ptr + c).to(tl.float32)[None, :]
    g_hi = tl.load(gain_ptr + c + HALF).to(tl.float32)[None, :]
    s = scale[:, None]
    lo = lo * s * g_lo
    hi = hi * s * g_hi
    if HAS_FACTOR:
        f = tl.load(factor_ptr + r, mask=live, other=1.0)[:, None]
        lo = lo * f
        hi = hi * f
    out_lo = lo
    out_hi = hi
    if HAS_TABLE:
        t = (r // table_div) % table_rows
        toff = t[:, None] * D + c[None, :]
        cos_lo = tl.load(cos_ptr + toff, mask=live2, other=1.0).to(tl.float32)
        cos_hi = tl.load(cos_ptr + toff + HALF, mask=live2, other=1.0).to(tl.float32)
        sin_lo = tl.load(sin_ptr + toff, mask=live2, other=0.0).to(tl.float32)
        sin_hi = tl.load(sin_ptr + toff + HALF, mask=live2, other=0.0).to(tl.float32)
        rot_lo = lo * cos_lo - hi * sin_lo
        rot_hi = hi * cos_hi + lo * sin_hi
        turned = (r >= unturned_rows)[:, None]
        out_lo = tl.where(turned, rot_lo, lo)
        out_hi = tl.where(turned, rot_hi, hi)
    tl.store(out_ptr + off, out_lo.to(out_ptr.dtype.element_ty), mask=live2)
    tl.store(out_ptr + off + HALF, out_hi.to(out_ptr.dtype.element_ty), mask=live2)


def qk_finish(
    x: torch.Tensor,
    gain: torch.Tensor,
    eps: float,
    factor: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    unturned: int = 0,
) -> torch.Tensor:
    """What ``layers.MHA`` does to its projected queries or keys ``x`` (L, S, heads, D) before the attention, in one
    pass over ``x`` instead of one per step: the RMS norm over D with ``gain`` (D), times ``factor`` ((L, S, heads),
    float32), then ``layers.turn`` by ``cos`` and ``sin``, each (L, S, 1, D) or (S, heads, D), except at the first
    ``unturned`` entries along L. Computed in float32 and rounded once, to ``x``'s dtype (the steps of the torch code
    each round to it)."""
    assert (cos is None) == (sin is None), "cos and sin: both or neither"
    x, gain = x.contiguous(), gain.contiguous()
    d = x.shape[-1]
    rows = x.numel() // d
    out = torch.empty_like(x)
    if factor is not None:
        factor = factor.contiguous()  # a product keeps the memory layout of a transposed input
    table_div = table_rows = 1  # row r of ``x`` is turned by row ``(r // table_div) % table_rows`` of cos and sin
    if cos is not None and sin is not None:
        cos, sin = cos.contiguous(), sin.contiguous()
        table_div, table_rows = x.shape[-2] // cos.shape[-2], cos.numel() // d
    with torch.cuda.device(x.device):  # Triton launches on the current device
        _qk_finish[(triton.cdiv(rows, 16),)](
            x, out, gain, x if factor is None else factor, x if cos is None else cos, x if sin is None else sin,
            rows, table_div, table_rows, unturned * x.shape[1] * x.shape[2], eps,
            D=d, HALF=d // 2, R=16, HAS_FACTOR=factor is not None, HAS_TABLE=cos is not None, num_warps=2,
        )  # fmt: skip
    return out
