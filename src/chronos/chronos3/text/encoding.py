# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the model reads for a ``ForecastTexts``: ``_build_item_text`` gives an item its position rows (known future
0/1 covariates, one per statement), the text of each of its rows and the bounds of its forecast;
``Chronos3TextEncoder`` embeds a batch's text into ``Chronos3TextInputs``, the text input of ``Chronos3Model``."""

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, get_args

import numpy as np
import torch

from chronos.chronos2.dataset import PreparedInput
from chronos.chronos3.config import Chronos3TextConfig

from ._position_rows import position_row
from .translation import ItemTranslation, Statement, StatementType

__all__ = ["Chronos3TextEncoder", "Chronos3TextInputs"]


class Chronos3TextInputs(NamedTuple):
    """The text a batch is conditioned on, per row, from ``Chronos3TextEncoder``. A row without text reads a learned
    no-text token."""

    #: (B, num_slots, embed_dim): the row's pooled text vectors (``text_config.embed_dim``)
    embeds: torch.Tensor | None = None
    #: (B, num_slots) bool: True for a filled slot (default: all filled)
    mask: torch.Tensor | None = None
    #: (B, K): raw values the text says a row reaches, NaN for none; a far one rescales the row
    scale_hints: torch.Tensor | None = None
    #: (B,) long: the statement type of a position row (its tag token is appended to its text tokens, and the row
    #: skips the instance norm), -1 for the other rows
    row_tags: torch.Tensor | None = None


#: the statement types, in the order of their position rows' tags (``StatementType``)
_STATEMENT_TYPES: tuple[str, ...] = get_args(StatementType)
#: the row tag of a series
_NO_TAG = -1
#: a bare-integer ratio ("3 of the context range", "2x"), which training always writes with a decimal ("3.0")
_INT_RATIO = re.compile(r"(?<![\d.])(\d+)(?![.\d])(?=(\s*of the (?:context|visible) (?:range|span)|x\b))")


def _normalize_ratios(sentence: str) -> str:
    return _INT_RATIO.sub(lambda m: m.group(1) + ".0", sentence)


def _prose(statements: Sequence[Statement]) -> str | None:
    """The statements' sentences, space-joined; a seasonality's repeated sentence (several cycles) once."""
    seen: set[str] = set()
    sentences = []
    for st in statements:
        if st.type == "seasonality":
            if st.sentence in seen:
                continue
            seen.add(st.sentence)
        sentences.append(_normalize_ratios(st.sentence))
    return " ".join(sentences) or None


@dataclass(frozen=True)
class _ItemText:
    """What one item's rows read: its series (``columns``), then its position rows."""

    #: (n_position_rows, context_length + prediction_length) 0/1 values, appended to the item as known future
    #: covariates
    position_rows: np.ndarray
    #: per row: its text; None: no text
    texts: list[str | None]
    #: per row: the statement type id of a position row, -1 for the item's series
    tags: list[int]
    #: per row: raw values its text says it reaches
    scale_hints: list[tuple[float, ...]]
    #: (n_targets, prediction_length): the bounds of each target's forecast, -inf / inf where it has none
    floor: np.ndarray
    ceiling: np.ndarray


def _build_item_text(
    item: ItemTranslation | None, *, columns: list[str], n_targets: int, context_length: int, prediction_length: int
) -> _ItemText:
    """The text and position rows of an item whose series are ``columns`` (targets first):

    - one position row per statement, ordered by the series it is about, reading "This is <marker_i> of
      <variate_k>.";
    - every series is named ``<variate_k>``, k its index among them, never by its column name;
    - with any statement in the item, each series reads its anchor sentence "This is variate <variate_k>.", then its
      statements' sentences (a target also those about no column);
    - a bound clips its series' forecast at its floor or ceiling, over its episodes in the forecast window or the
      whole window without episodes.
    """
    n = len(columns)
    stack = {c: i for i, c in enumerate(columns)}
    statements = item.statements if item is not None else ()
    unknown = sorted({st.variate for st in statements if st.variate is not None} - set(columns))
    if unknown:
        raise ValueError(f"text about columns the item does not have: {unknown} (columns: {columns})")

    def series(st: Statement) -> int:
        return stack[st.variate] if st.variate is not None else 0

    ordered = sorted(statements, key=series)
    texts: list[str | None] = [None] * n
    if statements:
        targets = columns[:n_targets]
        for i, c in enumerate(columns):
            prose = _prose([st for st in statements if st.variate == c or (st.variate is None and c in targets)])
            texts[i] = f"This is variate <variate_{i}>." + (f" {prose}" if prose else "")
    texts += [f"This is <marker_{k}> of <variate_{series(st)}>." for k, st in enumerate(ordered)]

    hints: list[list[float]] = [[] for _ in texts]
    floor, ceiling = np.full((n, prediction_length), -np.inf), np.full((n, prediction_length), np.inf)
    for st in statements:
        # a statement about no column hints at the first target only (its prose and bounds are every target's)
        hints[series(st)].extend(float(v) for v in st.value_hints if np.isfinite(v))
        if st.floor is None and st.ceiling is None:
            continue
        held = np.zeros(prediction_length, dtype=bool) if st.episodes else np.ones(prediction_length, dtype=bool)
        for start, end in st.episodes:
            held[max(0, start) : max(0, min(prediction_length, end + 1))] = True
        for i in range(n_targets) if st.variate is None else [stack[st.variate]]:
            if st.floor is not None:
                floor[i, held] = np.maximum(floor[i, held], st.floor)
            if st.ceiling is not None:
                ceiling[i, held] = np.minimum(ceiling[i, held], st.ceiling)
    rows = [position_row(st, context_length=context_length, prediction_length=prediction_length) for st in ordered]
    return _ItemText(
        position_rows=np.stack(rows) if rows else np.zeros((0, context_length + prediction_length)),
        texts=texts,
        tags=[_NO_TAG] * n + [_STATEMENT_TYPES.index(st.type) for st in ordered],
        scale_hints=[tuple(h) for h in hints],
        floor=floor[:n_targets],
        ceiling=ceiling[:n_targets],
    )


def _append_known_covariates(prepared: PreparedInput, rows: np.ndarray) -> PreparedInput:
    """``prepared`` with ``rows`` ((n, context_length + prediction_length)) appended as known future covariates, which
    stack last. Per item: an item without them must not get rows (an all-missing row still changes its group's
    forecast)."""
    if not len(rows):
        return prepared
    context_length = prepared["context"].shape[-1]
    rows_t = torch.from_numpy(rows.astype(np.float32))
    return PreparedInput(
        context=torch.cat([prepared["context"], rows_t[:, :context_length]]),
        future_covariates=torch.cat([prepared["future_covariates"], rows_t[:, context_length:]]),
        n_targets=prepared["n_targets"],
        n_covariates=prepared["n_covariates"] + len(rows),
        n_future_covariates=prepared["n_future_covariates"] + len(rows),
    )


@dataclass(frozen=True)
class _EmbeddingSpec:
    """How the text is embedded (``Chronos3TextConfig``)."""

    model_id: str
    #: prepended to every text
    instruction: str
    #: the most pooled vectors of a series and of a position row: the embedding model's token states pooled into the
    #: mean over the anchor sentence (the text up to its first ".") and segment means of the rest
    max_series_tokens: int
    max_position_row_tokens: int
    #: width of the embedding model's states (``Chronos3TextConfig.embed_dim``)
    embed_dim: int


#: per text version this library implements: the instruction prepended to every text
_EMBEDDING_INSTRUCTIONS = {
    1: "Instruct: Represent the description of a time series' augmentation (spikes, jumps, level shifts, trends, variance-scale changes, volatility regimes and bursts including recurring bursts, seasonality, clipping) for forecasting conditioning.\n\nQuery: ",
}


#: texts per embedding model forward
_EMBED_BATCH_SIZE = 64


class Chronos3TextEncoder:
    """Embeds the text of a batch of items into ``Chronos3TextInputs``: each text with the instruction through the
    embedding model (last layer), pooled over its tokens after the instruction into the mean
    over its anchor sentence and segment means of the rest. ``Chronos3Pipeline.text_encoder`` is one; the embedding
    model loads on first use.

    Parameters
    ----------
    text_config
        The checkpoint's ``text_config``, with its embedding fields set.
    device
        Where the embedding model runs.
    dtype
        The embedding model's dtype. By default bfloat16 on a GPU that supports it, else float32.
    model_id
        A local copy of the version's embedding model.
    """

    def __init__(
        self,
        text_config: Chronos3TextConfig,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        model_id: str | None = None,
    ):
        tc = text_config
        if tc.text_version not in _EMBEDDING_INSTRUCTIONS:
            raise ValueError(f"text_version {tc.text_version} is newer than this library; upgrade chronos-forecasting")
        if tc.num_row_tags is not None and tc.num_row_tags != len(_STATEMENT_TYPES):
            raise ValueError(f"num_row_tags={tc.num_row_tags}, but there are {len(_STATEMENT_TYPES)} statement types")
        if tc.embedding_model_id is None or tc.max_series_tokens is None or tc.max_position_row_tokens is None:
            raise ValueError(
                "text_config has no embedding fields (embedding_model_id, max_series_tokens, max_position_row_tokens)"
            )
        self.spec = _EmbeddingSpec(
            tc.embedding_model_id,
            _EMBEDDING_INSTRUCTIONS[tc.text_version],
            tc.max_series_tokens,
            tc.max_position_row_tokens,
            tc.embed_dim,
        )
        self.device = torch.device(device)
        if dtype is None:
            bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
            dtype = torch.bfloat16 if bf16 else torch.float32
        self.dtype = dtype
        self.model_id = model_id or self.spec.model_id
        self._use_scale_hints = tc.scale_hint_distance is not None
        self._use_row_tags = tc.num_row_tags is not None
        self._model: Any = None
        self._tokenizer: Any = None

    def unload(self) -> None:
        """Free the embedding model; the next call loads it again."""
        self._model = self._tokenizer = None

    def __call__(self, items: Sequence[_ItemText]) -> Chronos3TextInputs:
        """The text inputs of a batch holding ``items``, their rows stacked in order."""
        rows = [row for item in items for row in zip(item.texts, item.tags, item.scale_hints, strict=True)]
        # the batch's distinct texts, embedded together
        keys = [None if t is None else (t, "marker" if tag >= 0 else "series") for t, tag, _ in rows]
        wanted = sorted({k for k in keys if k is not None})
        if not wanted:
            return Chronos3TextInputs()
        pooled = dict(zip(wanted, self._embed(wanted)))
        num_slots = max(self.spec.max_series_tokens, self.spec.max_position_row_tokens)
        embeds = torch.zeros(len(rows), num_slots, self.spec.embed_dim)
        mask = torch.zeros(embeds.shape[:2], dtype=torch.bool)
        for i, k in enumerate(keys):
            if k is not None:
                e = pooled[k]
                embeds[i, : len(e)], mask[i, : len(e)] = e, True
        scale_hints: torch.Tensor | None = None
        if self._use_scale_hints and any(h for *_, h in rows):
            scale_hints = torch.full((len(rows), max(len(h) for *_, h in rows)), torch.nan)
            for i, (*_, h) in enumerate(rows):
                if h:
                    scale_hints[i, : len(h)] = torch.tensor(h, dtype=torch.float32)
        row_tags: torch.Tensor | None = None
        if self._use_row_tags:
            tags = torch.tensor([tag for _, tag, _ in rows], dtype=torch.long)
            if (tags != _NO_TAG).any():
                row_tags = tags
        return Chronos3TextInputs(
            embeds=embeds,
            mask=mask,
            scale_hints=scale_hints,
            row_tags=row_tags,
        )

    def _embed(self, texts: list[tuple[str, str]]) -> list[torch.Tensor]:
        """Per ``(text, pooling)``: its pooled embeddings, (k, embed_dim). A text's tokens are those after the
        instruction, through the closing special token: the mean over the anchor sentence (up to the first "."),
        then segment means of the rest, ``max_series_tokens`` (pooling "series") or ``max_position_row_tokens``
        ("marker") in all."""
        if not texts:
            return []
        tokenizer, model = self._load()
        instruction = self.spec.instruction
        caps = {"series": self.spec.max_series_tokens, "marker": self.spec.max_position_row_tokens}
        out = []
        for start in range(0, len(texts), _EMBED_BATCH_SIZE):
            chunk = texts[start : start + _EMBED_BATCH_SIZE]
            encoded = tokenizer(
                [instruction + t for t, _ in chunk],
                padding=True,
                padding_side="right",  # the pooling reads a text's tokens from the start
                return_tensors="pt",
                return_offsets_mapping=True,
            )
            ends = encoded.pop("offset_mapping")[..., 1].tolist()  # a token's last character + 1; 0: special
            lengths = encoded["attention_mask"].sum(-1).tolist()  # right-padded
            with torch.no_grad():
                hidden = model(**encoded.to(self.device)).last_hidden_state.float()
            for row, (text, pooling) in enumerate(chunk):
                end = ends[row][: lengths[row]]
                tokens = list(range(next(i for i, e in enumerate(end) if e > len(instruction)), len(end)))
                anchor_end = len(instruction) + text.index(".") + 1
                k = sum(0 < end[i] <= anchor_end for i in tokens)
                groups = [tokens[:k], *_split(tokens[k:], caps[pooling] - 1)]
                out.append(torch.stack([hidden[row, g].mean(0) for g in groups]).cpu())
        return out

    def _load(self) -> tuple[Any, Any]:
        if self._model is None:
            from transformers import AutoModel, AutoTokenizer
            from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

            model = AutoModel.from_pretrained(self.model_id, dtype=self.dtype)
            # torch's RMSNorm on the same weights: it rounds once in bfloat16 where Qwen3's rounds twice
            for name, module in list(model.named_modules()):
                if isinstance(module, Qwen3RMSNorm):
                    fused = torch.nn.RMSNorm(module.weight.shape, eps=module.variance_epsilon)
                    fused.weight = module.weight
                    model.set_submodule(name, fused)
            model.config.use_cache = False
            self._model = model.eval().requires_grad_(False).to(self.device)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        return self._tokenizer, self._model


def _split(tokens: list[int], k: int) -> list[list[int]]:
    """``tokens`` in ``min(k, len(tokens))`` near-equal consecutive groups."""
    bounds = np.round(np.linspace(0, len(tokens), min(k, len(tokens)) + 1)).astype(int)
    return [tokens[a:b] for a, b in itertools.pairwise(bounds)]
