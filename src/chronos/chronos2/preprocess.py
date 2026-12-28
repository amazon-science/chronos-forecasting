# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Preprocessing module for converting various input formats to list[PreparedInput] expected by Chronos2Dataset.
"""

from typing import Any, Mapping, Sequence, TypedDict, cast

import numpy as np
import pandas as pd
import pandas.api.types as ptypes
import torch

from chronos.df_utils import get_series_lengths, validate_and_normalize_df


class PreparedInput(TypedDict):
    """A preprocessed time series input ready for model training/inference."""

    context: torch.Tensor  # (n_variates, context_length), float32
    future_covariates: torch.Tensor  # (n_variates, prediction_length), float32
    n_targets: int
    n_covariates: int
    n_future_covariates: int


def prepare_inputs(
    inputs: "torch.Tensor | np.ndarray | Sequence[torch.Tensor | np.ndarray | Mapping[str, Any]]",
    prediction_length: int,
) -> Sequence[PreparedInput]:
    """``inputs`` in any of the formats of ``Chronos2Dataset`` as prepared inputs: a 3-d tensor or array, a list of
    tensors or arrays, a list of dicts, or prepared inputs (returned as they are, e.g. a lazy sequence)."""
    if len(inputs) == 0:
        raise ValueError("`inputs` is empty. Please provide at least one time series.")
    if isinstance(inputs, (torch.Tensor, np.ndarray)):
        return from_tensor(inputs, prediction_length=prediction_length)
    if isinstance(inputs[0], (torch.Tensor, np.ndarray)):
        return from_list_of_tensors(
            cast("list[torch.Tensor | np.ndarray]", inputs), prediction_length=prediction_length
        )
    if "context" in inputs[0]:
        validate_prepared_schema(inputs[0])
        return cast(Sequence[PreparedInput], inputs)
    return from_list_of_dicts(cast(list[dict], inputs), prediction_length=prediction_length)


def validate_prepared_schema(prepared_input: Any) -> None:
    """Validate that an input matches the PreparedInput schema."""
    if not isinstance(prepared_input, Mapping):
        raise TypeError(f"Expected input to be a dict-like, got {type(prepared_input).__name__}.")

    required_keys = {"context", "future_covariates", "n_targets", "n_covariates", "n_future_covariates"}
    missing = required_keys - set(prepared_input.keys())
    if missing:
        raise TypeError(f"Input is missing required keys: {missing}.")

    context = prepared_input["context"]
    if not isinstance(context, torch.Tensor) or context.ndim != 2:
        raise TypeError(
            f"Expected 'context' to be 2-d torch.Tensor, got {type(context).__name__} "
            f"with shape {getattr(context, 'shape', 'N/A')}."
        )

    future_covariates = prepared_input["future_covariates"]
    if not isinstance(future_covariates, torch.Tensor) or future_covariates.ndim != 2:
        raise TypeError(
            f"Expected 'future_covariates' to be 2-d torch.Tensor, got {type(future_covariates).__name__} "
            f"with shape {getattr(future_covariates, 'shape', 'N/A')}."
        )

    if context.shape[0] != future_covariates.shape[0]:
        raise ValueError(
            f"Expected 'context' and 'future_covariates' to have the same first dimension, "
            f"got {context.shape[0]} and {future_covariates.shape[0]}."
        )


def from_tensor(
    data: "torch.Tensor | np.ndarray",
    prediction_length: int,
) -> list[PreparedInput]:
    """
    Convert 3D tensor to list[PreparedInput].

    All variates are treated as targets (no covariates).

    Parameters
    ----------
    data
        Shape: (n_series, n_variates, context_length)
    prediction_length
        Number of future time steps (for NaN padding in future_covariates)

    Returns
    -------
    list[PreparedInput], one per series
    """
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)
    if data.ndim != 3:
        raise ValueError(
            f"Expected 3-d tensor with shape (n_series, n_variates, history_length), got shape {tuple(data.shape)}."
        )

    data = data.to(dtype=torch.float32)
    n_targets = data.shape[1]

    results: list[PreparedInput] = []
    for i in range(data.shape[0]):
        results.append(
            PreparedInput(
                context=data[i].clone(),
                future_covariates=torch.full((n_targets, prediction_length), fill_value=torch.nan),
                n_targets=n_targets,
                n_covariates=0,
                n_future_covariates=0,
            )
        )
    return results


def from_list_of_tensors(
    data: "list[torch.Tensor | np.ndarray]",
    prediction_length: int,
) -> list[PreparedInput]:
    """
    Convert list of 1D/2D tensors to list[PreparedInput].

    All variates are treated as targets (no covariates).

    Parameters
    ----------
    data
        Each item: (context_length,) or (n_variates, context_length)
    prediction_length
        Number of future time steps

    Returns
    -------
    list[PreparedInput], one per input tensor
    """
    results: list[PreparedInput] = []
    for idx, item in enumerate(data):
        if isinstance(item, np.ndarray):
            item = torch.from_numpy(item)
        if item.ndim > 2:
            raise ValueError(
                f"Each element should be 1-d or 2-d, with shape (history_length,) or "
                f"(n_variates, history_length). Found element at index {idx} with shape {tuple(item.shape)}."
            )
        context = item.view(-1, item.shape[-1]).to(dtype=torch.float32)
        n_targets = context.shape[0]
        results.append(
            PreparedInput(
                context=context,
                future_covariates=torch.full((n_targets, prediction_length), fill_value=torch.nan),
                n_targets=n_targets,
                n_covariates=0,
                n_future_covariates=0,
            )
        )
    return results


def from_data_frame(
    df: pd.DataFrame,
    target_columns: list[str],
    prediction_length: int,
    future_df: pd.DataFrame | None = None,
    known_covariates_names: list[str] | None = None,
    id_column: str = "item_id",
    timestamp_column: str = "timestamp",
    use_target_encoding: bool = True,
    validate_inputs: bool = True,
) -> list[PreparedInput]:
    """
    Convert long-format DataFrame to list[PreparedInput].

    Assumptions (when validate_inputs=False)
    ----------------------------------------
    - df is sorted by (id_column, timestamp_column)
    - future_df (if provided) is sorted by (id_column, timestamp_column)
    - future_df has exactly prediction_length rows per item, same item IDs as df
    - Target columns are numeric; other columns are numeric or categorical

    Parameters
    ----------
    df
        Long-format DataFrame with columns: id_column, timestamp_column, target_columns, covariates
    target_columns
        Column names for target variates
    prediction_length
        Number of future time steps
    future_df
        Optional DataFrame with future covariate values (same id_column, timestamp_column).
        Mutually exclusive with known_covariates_names.
    known_covariates_names
        Optional list of column names that are known-future covariates. Use when future values
        are not available (e.g., during training). Future values will be NaN-filled.
        Mutually exclusive with future_df.
    id_column
        Column name for series ID
    timestamp_column
        Column name for timestamps
    use_target_encoding
        When True (default), use target encoding for categoricals (requires single target).
        When False, use ordinal encoding.
    validate_inputs
        When True (default), validates schema and sorts both dataframes by (id_column, timestamp_column).
        When False, skips both — caller is responsible for the assumptions listed above.

    Returns
    -------
    list[PreparedInput], one per unique item_id, in the order in which item_ids first appear in `df`.
    """
    if future_df is not None and known_covariates_names is not None:
        raise ValueError("Cannot provide both future_df and known_covariates_names")

    if validate_inputs:
        df, future_df = validate_and_normalize_df(
            df=df,
            future_df=future_df,
            target_columns=target_columns,
            prediction_length=prediction_length,
            known_covariates_names=known_covariates_names,
            id_column=id_column,
            timestamp_column=timestamp_column,
        )

    covariate_columns = [c for c in df.columns if c not in {id_column, timestamp_column} and c not in target_columns]

    target = df[target_columns].to_numpy(dtype=np.float32, na_value=np.nan).T

    # Normalize each past covariate to float32 (numeric except bool) or "category"; this dtype drives encoding.
    # Future columns are passed through raw — _encode_categorical re-maps them onto the past categories.
    past_covariates = {
        c: df[c].astype(
            np.float32 if ptypes.is_numeric_dtype(df[c]) and not ptypes.is_bool_dtype(df[c]) else "category"
        )
        for c in covariate_columns
    }

    if future_df is not None:
        known_future_columns = [c for c in covariate_columns if c in future_df.columns]
        future_covariates = {c: future_df[c] for c in known_future_columns}
    elif known_covariates_names is not None:
        known_future_columns = known_covariates_names
        future_covariates = {}  # values unavailable → NaN-filled
    else:
        known_future_columns = []
        future_covariates = {}

    series_lengths = get_series_lengths(df, id_column=id_column)

    return _build_prepared_inputs(
        target=target,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        known_future_columns=known_future_columns,
        series_lengths=series_lengths,
        prediction_length=prediction_length,
        use_target_encoding=use_target_encoding,
    )


def from_list_of_dicts(
    data: list[dict],
    prediction_length: int,
    known_covariates_names: list[str] | None = None,
    use_target_encoding: bool = True,
    validate_inputs: bool = True,
) -> list[PreparedInput]:
    """
    Convert list of dicts to list[PreparedInput].

    Each dict has:
    - "target": np.ndarray, shape (context_length,) or (n_targets, context_length)
    - "past_covariates": optional dict[str, np.ndarray], each shape (context_length,)
    - "future_covariates": optional dict[str, np.ndarray], each shape (prediction_length,)

    Assumptions (when validate_inputs=False)
    ----------------------------------------
    - All dicts have same structure (same keys, same n_targets)
    - All past_covariates have the same column names across dicts
    - future_covariates keys are a subset of past_covariates keys
    - future_covariates arrays have length == prediction_length

    Parameters
    ----------
    data
        List of input dicts
    prediction_length
        Number of future time steps
    known_covariates_names
        Optional list of past_covariates keys that are known into the future.
        Use when future values are not available (e.g., during training).
        Mutually exclusive with "future_covariates" in the dicts.
    use_target_encoding
        When True (default), use target encoding for categoricals (requires single target).
        When False, use ordinal encoding.
    validate_inputs
        When True (default), validates all dicts have consistent structure.

    Returns
    -------
    list[PreparedInput], one per dict
    """
    if len(data) == 0:
        return []

    if validate_inputs:
        _validate_list_of_dicts(
            data=data, prediction_length=prediction_length, known_covariates_names=known_covariates_names
        )

    first_future_dict = data[0].get("future_covariates") or {}
    if first_future_dict and known_covariates_names is not None:
        raise ValueError("Cannot provide both known_covariates_names and future_covariates in dicts")

    past_covariate_keys = sorted(data[0].get("past_covariates", {}).keys())
    future_covariate_keys = sorted(first_future_dict.keys())

    # Stack targets: (n_targets, total_context_rows)
    target_arrays = []
    series_lengths = []
    for d in data:
        t = np.asarray(d["target"], dtype=np.float32)
        if t.ndim == 1:
            t = t.reshape(1, -1)
        target_arrays.append(t)
        series_lengths.append(t.shape[-1])
    target = np.concatenate(target_arrays, axis=1)

    past_covariates = {key: _stack_covariate(data, "past_covariates", key) for key in past_covariate_keys}

    # A future-covariate value of None/empty marks the column as known-future-but-values-unavailable
    # (NaN-filled); a non-empty value provides the actual future data. The validator guarantees all
    # dicts agree per key, so the first dict decides. known_covariates_names is the same NaN-filled case.
    if known_covariates_names is not None:
        known_future_columns = known_covariates_names
        future_covariates = {}  # values unavailable → NaN-filled
    else:
        known_future_columns = future_covariate_keys
        future_covariates = {
            key: _stack_covariate(data, "future_covariates", key)
            for key in future_covariate_keys
            if not _is_unavailable(data[0]["future_covariates"][key])
        }

    return _build_prepared_inputs(
        target=target,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        known_future_columns=known_future_columns,
        series_lengths=series_lengths,
        prediction_length=prediction_length,
        use_target_encoding=use_target_encoding,
    )


def _stack_covariate(data: list[dict], group: str, key: str) -> pd.Series:
    """Concatenate a covariate column across dicts into a Series: float32 if numeric, else "category"."""
    stacked = np.concatenate([np.asarray(d[group][key]) for d in data])
    dtype = np.float32 if np.issubdtype(stacked.dtype, np.number) else "category"
    return pd.Series(stacked, dtype=dtype)


def _encode_categorical(
    past: pd.Series,
    future: pd.Series | None,
    target: np.ndarray,
    id_codes: np.ndarray,
    future_id_codes: np.ndarray,
    n_series: int,
    target_encode: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Encode one categorical covariate to float32. The future series is mapped onto the past's
    categories so codes line up. NaN is its own category (slot `n_real`); future values unseen in
    the past go to the sentinel slot above it.

    With `target_encode`, returns per-item target-encoded values (the NaN slot gets its own mean;
    the sentinel slot falls back to item mean). Otherwise returns ordinal codes as float, with the
    sentinel mapped to NaN.
    """
    n_real = len(past.dtype.categories)
    nan_slot = n_real  # NaN is a real category: it accumulates its own per-item mean / ordinal code
    n_categories = n_real + 1  # _target_encode adds the unseen sentinel slot above these

    # .cat.codes gives -1 for missing; in the past, -1 can only be NaN → fold it into nan_slot.
    past_codes = past.cat.codes.to_numpy(dtype=np.intp)
    past_codes = np.where(past_codes < 0, nan_slot, past_codes)

    future_codes = None
    if future is not None:
        codes = past.dtype.categories.get_indexer(future).astype(np.intp)
        # -1 means either NaN (→ nan_slot) or a string unseen in the past (→ sentinel).
        future_codes = np.where(codes < 0, np.where(future.isna().to_numpy(), nan_slot, n_categories), codes)

    if target_encode:
        return _target_encode(
            id_codes=id_codes,
            cat_codes=past_codes,
            target=target[0],
            n_items=n_series,
            n_categories=n_categories,
            future_id_codes=future_id_codes if future_codes is not None else None,
            future_cat_codes=future_codes,
        )

    enc_past = past_codes.astype(np.float32)  # past codes are always valid slots, never the sentinel
    enc_future = None
    if future_codes is not None:
        enc_future = np.where(future_codes == n_categories, np.nan, future_codes).astype(np.float32)
    return enc_past, enc_future


def _build_prepared_inputs(
    target: np.ndarray,
    past_covariates: dict[str, pd.Series],
    future_covariates: dict[str, pd.Series],
    known_future_columns: list[str],
    series_lengths: list[int],
    prediction_length: int,
    use_target_encoding: bool,
) -> list[PreparedInput]:
    """
    Build list[PreparedInput] from stacked covariate columns. Handles categorical encoding.

    Assumptions
    -----------
    - Rows are stacked in item order (item 0's rows first, then item 1's, etc.)
    - Covariate Series are either float32 (numeric) or "category" dtype (categorical)
    - known_future_columns is a subset of past_covariates' keys. A known-future column whose
      future values are available also appears in future_covariates; otherwise it is NaN-filled.

    Parameters
    ----------
    target
        Shape: (n_targets, total_context_rows), dtype float32
    past_covariates
        {name: Series} for every covariate (past-only and known-future). Consumed via pop().
        Each Series has length total_context_rows.
    future_covariates
        {name: Series} of future values for the known-future covariates whose values are available.
        Each Series has length n_series * prediction_length. Consumed via pop().
    known_future_columns
        Covariates known into the future (NaN-filled when absent from future_covariates).
    series_lengths
        Context length of each series (sum = total_context_rows)
    prediction_length
        Number of future time steps
    use_target_encoding
        When True, use target encoding (requires n_targets == 1). When False, use ordinal.

    Returns
    -------
    list[PreparedInput], one per series
    """
    n_series = len(series_lengths)
    n_targets = target.shape[0]
    n_covariates = len(past_covariates)
    nan_future = np.full(n_series * prediction_length, np.nan, dtype=np.float32)
    target_encode = use_target_encoding and n_targets == 1

    id_codes = np.repeat(np.arange(n_series), series_lengths)
    future_id_codes = np.repeat(np.arange(n_series), prediction_length)

    # past-only first, known-future last (Chronos2Dataset relies on this row order)
    ordered_columns = [c for c in past_covariates if c not in known_future_columns]
    ordered_columns += [c for c in past_covariates if c in known_future_columns]
    n_future_covariates = len(known_future_columns)

    encoded_past: list[np.ndarray] = []
    encoded_future: list[np.ndarray] = []
    for col in ordered_columns:
        past = past_covariates.pop(col)
        future = future_covariates.pop(col, None)

        if isinstance(past.dtype, pd.CategoricalDtype):
            enc_past, enc_future = _encode_categorical(
                past=past,
                future=future,
                target=target,
                id_codes=id_codes,
                future_id_codes=future_id_codes,
                n_series=n_series,
                target_encode=target_encode,
            )
        else:
            enc_past = past.to_numpy(dtype=np.float32, na_value=np.nan)
            enc_future = future.to_numpy(dtype=np.float32, na_value=np.nan) if future is not None else None

        encoded_past.append(enc_past)
        encoded_future.append(enc_future if enc_future is not None else nan_future)

    indptr = np.concatenate([[0], np.cumsum(series_lengths)]).astype(np.intp)
    n_rows = n_targets + n_covariates

    results: list[PreparedInput] = []
    for i in range(n_series):
        p_start, p_end = int(indptr[i]), int(indptr[i + 1])
        f_start = i * prediction_length
        f_end = f_start + prediction_length
        series_len = p_end - p_start

        context = np.empty((n_rows, series_len), dtype=np.float32)
        context[:n_targets] = target[:, p_start:p_end]
        for j, row in enumerate(encoded_past):
            context[n_targets + j] = row[p_start:p_end]

        future = np.empty((n_rows, prediction_length), dtype=np.float32)
        future[:n_targets] = np.nan
        for j, row in enumerate(encoded_future):
            future[n_targets + j] = row[f_start:f_end]

        results.append(
            PreparedInput(
                context=torch.from_numpy(context),
                future_covariates=torch.from_numpy(future),
                n_targets=n_targets,
                n_covariates=n_covariates,
                n_future_covariates=n_future_covariates,
            )
        )

    return results


def _validate_list_of_dicts(
    data: list[dict],
    prediction_length: int,
    known_covariates_names: list[str] | None = None,
) -> None:
    """
    Validate list[dict] structure. Raises ValueError on failure.

    Checks:
    - Each dict has only allowed keys, and "target" is present
    - past_covariates / future_covariates (when present) are dicts
    - All targets have the same n_targets and are 1-d or 2-d
    - All past_covariates have the same column names across dicts
    - All future_covariates have the same column names and are a subset of past_covariates
    - known_covariates_names are all past_covariates keys
    - future_covariates values are None, empty, or 1-d with length == prediction_length
    - For a given future-covariate key, all dicts must agree on availability (None or non-None)
    - past_covariates values are 1-d with length == target's history length
    """
    if len(data) == 0:
        return

    allowed_keys = {"target", "past_covariates", "future_covariates"}

    # First pass: validate types and shapes per element so callers get actionable errors
    # for any malformed dict, regardless of which one it is.
    for idx, d in enumerate(data):
        keys = set(d.keys())
        if not keys.issubset(allowed_keys):
            raise ValueError(
                f"Found invalid keys in element at index {idx}. Allowed keys are {allowed_keys}, but found {keys}"
            )
        if "target" not in keys:
            raise ValueError(f"Element at index {idx} does not contain the required key 'target'")

        target = np.asarray(d["target"])
        if target.ndim > 2:
            raise ValueError(
                f"Target must be 1-d or 2-d (got shape {tuple(target.shape)} at index {idx}). "
                f"When the input is a list of dicts, the `target` should either be 1-d with shape "
                f"(history_length,) or 2-d with shape (n_variates, history_length)."
            )
        history_length = target.shape[-1]

        past_covariates = d.get("past_covariates", {})
        if not isinstance(past_covariates, dict):
            raise ValueError(
                f"Found invalid type for `past_covariates` in element at index {idx}. "
                f'Expected dict with {{"feat_1": tensor_1, ...}}, but found {type(past_covariates)}'
            )
        for key, val in past_covariates.items():
            arr = np.asarray(val)
            if arr.ndim != 1 or len(arr) != history_length:
                raise ValueError(
                    f"Individual `past_covariates` must be 1-d with length equal to the length of `target` "
                    f"(= {history_length}), found: {key} with shape {tuple(arr.shape)} in element at index {idx}"
                )

        future_covariates = d.get("future_covariates", {})
        if not isinstance(future_covariates, dict):
            raise ValueError(
                f"Found invalid type for `future_covariates` in element at index {idx}. "
                f'Expected dict with {{"feat_1": tensor_1, ...}}, but found {type(future_covariates)}'
            )
        for key, val in future_covariates.items():
            if val is None or (hasattr(val, "__len__") and len(val) == 0):
                continue
            arr = np.asarray(val)
            if arr.ndim != 1 or len(arr) != prediction_length:
                raise ValueError(
                    f"Individual `future_covariates` must be 1-d with length equal to the "
                    f"prediction_length={prediction_length}, got shape {tuple(arr.shape)} at index {idx}"
                )

    # Second pass: cross-element consistency (homogeneous schema).
    first_target = np.asarray(data[0]["target"])
    first_n_targets = 1 if first_target.ndim == 1 else first_target.shape[0]
    first_past_keys = sorted(data[0].get("past_covariates", {}).keys())
    first_future_keys = sorted(data[0].get("future_covariates", {}).keys())
    first_future_availability = {k: _is_unavailable(data[0]["future_covariates"][k]) for k in first_future_keys}

    if not set(first_future_keys).issubset(first_past_keys):
        raise ValueError(
            f"Expected keys in `future_covariates` must be a subset of `past_covariates` {first_past_keys}, "
            f"but found {first_future_keys}"
        )

    if known_covariates_names is not None:
        unknown = set(known_covariates_names) - set(first_past_keys)
        if unknown:
            raise ValueError(
                f"known_covariates_names must all be `past_covariates` keys {first_past_keys}, "
                f"but found unknown columns: {unknown}"
            )

    for idx, d in enumerate(data):
        target = np.asarray(d["target"])
        n_targets = 1 if target.ndim == 1 else target.shape[0]
        if n_targets != first_n_targets:
            raise ValueError(
                f"All targets must have the same n_targets. Expected {first_n_targets}, got {n_targets} "
                f"at index {idx}. Heterogeneous lists with different target shapes are not supported — "
                f"please loop over the inputs and call the model per-item instead."
            )

        past_keys = sorted(d.get("past_covariates", {}).keys())
        if past_keys != first_past_keys:
            raise ValueError(
                f"All past_covariates must have same keys. Expected {first_past_keys}, "
                f"got {past_keys} at index {idx}. Heterogeneous lists are not supported."
            )

        future_dict = d.get("future_covariates", {})
        if sorted(future_dict.keys()) != first_future_keys:
            raise ValueError(
                f"All future_covariates must have same keys. Expected {first_future_keys}, "
                f"got {sorted(future_dict.keys())} at index {idx}. Heterogeneous lists are not supported."
            )
        for key in first_future_keys:
            if _is_unavailable(future_dict[key]) != first_future_availability[key]:
                raise ValueError(
                    f"All dicts must agree on whether `future_covariates['{key}']` is available "
                    f"(None/empty) or provided. Mismatch at index {idx}."
                )


def _is_unavailable(value: Any) -> bool:
    """A future-covariate value is 'unavailable' if it is None or an empty sequence."""
    return value is None or (hasattr(value, "__len__") and len(value) == 0)


def _target_encode(
    id_codes: np.ndarray,
    cat_codes: np.ndarray,
    target: np.ndarray,
    n_items: int,
    n_categories: int,
    future_id_codes: np.ndarray | None = None,
    future_cat_codes: np.ndarray | None = None,
    smooth: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Per-item target encoding using vectorized bincount operations.

    Computes smoothed mean target value for each (item, category) pair:
        encoded = (smooth * item_mean + category_sum) / (smooth + category_count)

    Assumptions
    -----------
    - id_codes and cat_codes are non-negative integers in [0, n_items) and [0, n_categories)
    - future_id_codes (if provided) are valid item IDs that appear in id_codes
    - future_cat_codes are non-negative integers in [0, n_categories)

    Edge cases
    ----------
    - NaN values in target are excluded from sum/count computations
    - Unseen (item, category) pairs naturally get item_mean via the smoothing formula

    Parameters
    ----------
    id_codes
        Item ID for each row, shape: (n_rows,)
    cat_codes
        Integer category codes, shape: (n_rows,)
    target
        Target values, shape: (n_rows,). May contain NaNs.
    n_items
        Number of unique items
    n_categories
        Number of unique categories
    future_id_codes
        Item ID for each future row, shape: (n_future_rows,). Optional.
    future_cat_codes
        Category codes for future rows, shape: (n_future_rows,). Optional.
    smooth
        Smoothing parameter. Higher values give more weight to item mean vs category mean.

    Returns
    -------
    encoded_past
        Encoded values for past rows, shape: (n_rows,), dtype float32
    encoded_future
        Encoded values for future rows, shape: (n_future_rows,), dtype float32.
        None if future_id_codes and future_cat_codes not provided.
    """
    mask = np.isfinite(target)
    target_masked = np.where(mask, target, 0.0)

    item_sums = np.bincount(id_codes, weights=target_masked * mask, minlength=n_items)
    item_counts = np.bincount(id_codes, weights=mask.astype(float), minlength=n_items)
    item_means = np.divide(item_sums, item_counts, out=np.zeros(n_items), where=item_counts > 0)

    # extra slot for unseen categories — sums/counts stay 0, so lookup → item_mean
    n_slots = n_categories + 1
    n_pairs = n_items * n_slots
    combined_codes = id_codes * n_slots + cat_codes
    future_combined_codes = None
    unique_pairs = None

    n_past = len(cat_codes)
    n_future = len(future_cat_codes) if future_cat_codes is not None else 0
    # Factorizing bounds the lookup by the number of rows, but its hash table, codes and uniques need several
    # row-sized arrays of working memory, so it only pays off when possible pairs far outnumber the rows.
    if n_pairs > 4 * (n_past + n_future):
        if future_id_codes is not None and future_cat_codes is not None:
            # Future-only pairs get zero counts and fall back to the item mean
            combined_codes = np.concatenate([combined_codes, future_id_codes * n_slots + future_cat_codes])
        combined_codes, unique_pairs = pd.factorize(combined_codes)
        combined_codes, future_combined_codes = combined_codes[:n_past], combined_codes[n_past:]
        n_pairs = len(unique_pairs)

    sums = np.bincount(combined_codes, weights=target_masked * mask, minlength=n_pairs)
    counts = np.bincount(combined_codes, weights=mask.astype(float), minlength=n_pairs)

    # lookup = (smooth * item_mean + sums) / (smooth + counts), computed in place to limit peak memory
    prior = smooth * item_means
    lookup = np.repeat(prior, n_slots) if unique_pairs is None else prior[unique_pairs // n_slots]
    lookup += sums
    lookup /= smooth + counts
    encoded_past = lookup[combined_codes].astype(np.float32)

    encoded_future = None
    if future_id_codes is not None and future_cat_codes is not None:
        if future_combined_codes is None:
            future_combined_codes = future_id_codes * n_slots + future_cat_codes
        encoded_future = lookup[future_combined_codes].astype(np.float32)

    return encoded_past, encoded_future
