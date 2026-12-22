# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Any

from transformers import PretrainedConfig


@dataclass
class Chronos3ForecastingConfig:
    """The forecasting settings of a checkpoint (``Chronos3Config.chronos_config``)."""

    context_length: int
    input_patch_size: int
    input_patch_stride: int
    output_patch_size: int
    quantiles: list[float]
    use_reg_token: bool = True
    use_arcsinh: bool = True
    max_output_patches: int = 1
    time_encoding_scale: int | None = None

    def __post_init__(self) -> None:
        sizes = (self.input_patch_size, self.input_patch_stride, self.output_patch_size)
        if len(set(sizes)) != 1:
            raise ValueError(f"input_patch_size, input_patch_stride, output_patch_size must be equal: {sizes}")
        levels = list(self.quantiles)
        if 0.5 not in levels or not 0 < levels[0] or not levels[-1] < 1 or levels != sorted(set(levels)):
            raise ValueError(f"quantiles must increase within (0, 1) and contain 0.5, found {levels}")
        self.time_encoding_scale = self.time_encoding_scale or self.context_length


@dataclass
class Chronos3TextConfig:
    """The text inputs of a checkpoint trained with text (``Chronos3Config.text_config``)."""

    #: width of the text embeddings (``Chronos3TextInputs``)
    embed_dim: int
    #: ``scale_hints``: a row is rescaled when a hint lies more than this many of its scales from its level; None: off
    scale_hint_distance: float | None = None
    #: statement types with a learned tag on their position rows (``Chronos3TextInputs.row_tags``); None: no tags
    num_row_tags: int | None = None
    #: the text the checkpoint was trained to read: the translator's prompt (``Translator``), the statement types, how
    #: statements become rows and the embedding instruction (``Chronos3TextEncoder``), as shipped with this library
    #: for each version
    text_version: int = 1
    #: how ``Chronos3TextEncoder`` embeds the text: the embedding model and the most pooled vectors of a series and of
    #: a position row
    embedding_model_id: str | None = None
    max_series_tokens: int | None = None
    max_position_row_tokens: int | None = None
    #: the text tokens' position when a row of a group has no observed context patch. True (default): such rows take
    #: no part in the group's minimum (a group without any observed patch anchors at its last context patch), so the
    #: forecasts do not depend on the other series in the batch. False: such a row counts as observed at the start of
    #: the padded batch and wins the minimum, so the group's forecasts move with the batch's left padding
    anchor_skips_unobserved_rows: bool = True

    def __post_init__(self) -> None:
        if self.scale_hint_distance is not None and not self.scale_hint_distance > 0:
            raise ValueError(f"scale_hint_distance must be positive, found {self.scale_hint_distance}")


class Chronos3Config(PretrainedConfig):
    """Config of ``Chronos3Model``.

    Arguments
    ----------
    d_model
        Size of the hidden states.
    d_kv
        Size of the query, key and value projections per attention head.
    d_ff
        Size of the feed-forward layers.
    num_layers
        Number of encoder blocks.
    num_heads
        Number of attention heads.
    dropout_rate
        Dropout ratio of every dropout layer (training only).
    layer_norm_epsilon
        Epsilon of the RMS norms.
    rope_theta
        Base of the rotary position embedding.
    logn_ref_time, logn_ref_group
        The number of keys at which the length-scaled time and group attention leave their logits unscaled.
    use_aggregation_head
        Whether the model has the aggregation head (quantiles of the sum, max and min over masks of forecast steps).
    aggregation_head_num_layers
        Attention and feed-forward layer pairs of the aggregation head.
    chronos_config
        The forecasting settings: a dict of ``Chronos3ForecastingConfig`` fields.
    text_config
        The text inputs of a checkpoint trained with text: a dict of ``Chronos3TextConfig`` fields; None: time series
        only.
    """

    model_type = "chronos3"
    attribute_map = {
        "hidden_size": "d_model",
        "num_attention_heads": "num_heads",
        "num_hidden_layers": "num_layers",
        "head_dim": "d_kv",
    }

    def __init__(
        self,
        d_model: int = 512,
        d_kv: int = 64,
        d_ff: int = 2048,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout_rate: float = 0.0,
        layer_norm_epsilon: float = 1e-6,
        rope_theta: float = 10000.0,
        logn_ref_time: float = 129.0,
        logn_ref_group: float = 16.0,
        use_aggregation_head: bool = False,
        aggregation_head_num_layers: int = 2,
        chronos_config: dict[str, Any] | None = None,
        text_config: dict[str, Any] | None = None,
        **kwargs,
    ):
        self.d_model = d_model
        self.d_kv = d_kv
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.layer_norm_epsilon = layer_norm_epsilon
        self.rope_theta = rope_theta
        self.logn_ref_time = logn_ref_time
        self.logn_ref_group = logn_ref_group
        self.use_aggregation_head = use_aggregation_head
        self.aggregation_head_num_layers = aggregation_head_num_layers
        self.chronos_config = dict(chronos_config or {})
        self.text_config = None if text_config is None else dict(text_config)
        if d_kv % 2:
            raise ValueError(f"d_kv {d_kv} must be even")
        for ref in (logn_ref_time, logn_ref_group):
            if ref <= 1:
                raise ValueError(f"a logn_ref {ref} must be > 1")
        kwargs.setdefault("chronos_pipeline_class", "Chronos3Pipeline")
        super().__init__(**kwargs)
