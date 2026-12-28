# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""
What the translator sends the LLM: one request per item (its text, dates and context values), the system prompt
with the dataset notes, and one user message per item with the step index and the context statistics the trained
text sizes changes against. Steps count from the forecast start (0 is the first forecast step, -1 the last context
step); ``ts`` holds the context's timestamps, then the forecast window's.
"""

import bisect
import datetime as dt
import itertools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from chronos.df_utils import infer_freq_from_df, make_future_df, validate_and_normalize_df

MINUTE, HOUR, DAY, WEEK = 60.0, 3600.0, 86400.0, 7 * 86400.0
GRID_SLACK = 0.1
GRID_NAMES = {
    365.25 * DAY: "yearly",
    91.3 * DAY: "quarterly",
    30.4 * DAY: "monthly",
    WEEK: "weekly",
    DAY: "daily",
    HOUR: "hourly",
}
SPAN_UNITS = {365.25 * DAY: "year", WEEK: "week", DAY: "day", HOUR: "hour", MINUTE: "minute"}
MONTHS = [dt.date(2000, m, 1).strftime("%B") for m in range(1, 13)]
ISO_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}):(\d{2}))?\b")
WORD_DATE = re.compile(
    rf"\b(?:(?:(\d{{1,2}})[-–])?(\d{{1,2}}) ({'|'.join(MONTHS)})|({'|'.join(MONTHS)}) (\d{{1,2}})(?:st|nd|rd|th)?)"
    rf"(?:,? (\d{{4}}))?\b"
)

WINDOWS = {
    1.0: "the history",
    0.5: "the last half of the history",
    0.25: "the last quarter of the history",
    0.125: "the last eighth of the history",
}
MIN_WINDOW_STEPS = 16
MIN_VALUES = 8

# a {{#NAME}}...{{/NAME}} block of the system prompt: kept or left out per dataset
BLOCK = r"\{\{#NAME\}\}(\n)?(.*?)\{\{/NAME\}\}(?(1)\n)"
MAX_WINDOW_COVARIATES = 6
MAX_WINDOW_VALUES = 168


@dataclass(frozen=True)
class _TranslationRequest:
    """
    What the LLM sees for one item besides the system prompt: its text fields, the timestamps of its context and
    then of its forecast window, its context values by column (the targets, then the numeric covariates) and the
    forecast-window values of its known future covariates.
    """

    item_id: str
    text: dict[str, str]
    timestamps: list[dt.datetime]
    prediction_length: int
    target: list[str]
    context: dict[str, np.ndarray]
    future_covariates: dict[str, np.ndarray]

    @property
    def context_length(self) -> int:
        return len(self.timestamps) - self.prediction_length


@dataclass(frozen=True, eq=False)
class PromptSet:
    system: str
    user: str
    tool: dict[str, Any]
    clauses: dict[str, Any]


@cache
def load_prompts(text_version: int) -> PromptSet:
    folder = Path(__file__).parent / "prompts" / f"v{text_version}"
    if not folder.is_dir():
        raise ValueError(f"text_version {text_version} is newer than this library; upgrade chronos-forecasting")

    def read(name: str) -> str:
        return (folder / name).read_text(encoding="utf-8")

    return PromptSet(
        system=read("system.md"),
        user=read("user.md"),
        tool=json.loads(read("tool.json")),
        clauses=json.loads(read("clauses.json")),
    )


def item_requests(
    df: pd.DataFrame,
    text: str | Mapping[str, str | Mapping[str, str]],
    prediction_length: int,
    future_df: pd.DataFrame | None,
    *,
    id_column: str,
    timestamp_column: str,
    target: list[str],
    freq: str | None,
    context_length: int,
) -> tuple[list[_TranslationRequest], list[str], str]:
    """
    One request per item with text, of its last ``context_length`` steps (non-numeric covariates left out), the
    series columns (targets, past-only and known future covariates) and the frequency.
    """
    df, future_df = validate_and_normalize_df(
        df,
        future_df,
        target_columns=target,
        prediction_length=prediction_length,
        id_column=id_column,
        timestamp_column=timestamp_column,
    )
    fields = _text_fields(text, list(map(str, df[id_column].unique())))
    known = [c for c in future_df.columns if c not in (id_column, timestamp_column)] if future_df is not None else []
    past = [c for c in df.columns if c not in (id_column, timestamp_column, *target, *known)]
    freq = freq or infer_freq_from_df(df, id_column=id_column, timestamp_column=timestamp_column)
    futures = dict(iter(future_df.groupby(id_column, sort=False))) if future_df is not None else {}
    requests = []
    for item_id, group in df.groupby(id_column, sort=False):
        if str(item_id) not in fields:
            continue
        group, future = group.iloc[-context_length:], futures.get(item_id)
        context = {c: group[c].to_numpy(np.float64) for c in target}
        future_covariates = {}
        for c in [*past, *known]:
            try:
                context[c] = group[c].to_numpy(np.float64)
                if c in known and future is not None:
                    future_covariates[c] = future[c].to_numpy(np.float64)
            except (TypeError, ValueError):
                continue
        timestamps = pd.DatetimeIndex(group[timestamp_column])
        # the timestamps predict_df forecasts, also when the last one is not on the grid of `freq`
        window = make_future_df(
            group, prediction_length, freq=freq, id_column=id_column, timestamp_column=timestamp_column
        )
        forecast = pd.DatetimeIndex(window[timestamp_column])
        requests.append(
            _TranslationRequest(
                item_id=str(item_id),
                text=fields[str(item_id)],
                timestamps=[t.to_pydatetime() for t in timestamps.append(forecast)],
                prediction_length=prediction_length,
                target=target,
                context=context,
                future_covariates=future_covariates,
            )
        )
    return requests, [*target, *past, *known], freq


def _text_fields(text: str | Mapping[str, str | Mapping[str, str]], item_ids: list[str]) -> dict[str, dict[str, str]]:
    """Each item's non-empty text fields, by item id; items without text are left out."""
    if isinstance(text, str):
        text = dict.fromkeys(item_ids, text)
    if unknown := sorted(set(map(str, text)) - set(item_ids)):
        raise ValueError(f"text for {len(unknown)} item(s) not in the df, e.g. {unknown[0]!r}")
    named = {str(item_id): {"text": t} if isinstance(t, str) else dict(t) for item_id, t in text.items()}
    if len(kinds := {frozenset(f) for f in named.values()}) > 1:
        raise ValueError(f"every item's text must have the same fields, found {sorted(map(sorted, kinds))}")
    fields = {item_id: {k: v.strip() for k, v in f.items() if v and v.strip()} for item_id, f in named.items()}
    return {item_id: f for item_id, f in fields.items() if f}


def system_prompt(prompts: PromptSet, requests: list[_TranslationRequest], columns: list[str]) -> list[str]:
    """
    The rules for a ``translate_df`` call, with its blocks kept or left out: the univariate or multivariate opening
    (one series without covariates or not) and the known-future rules (some item lists future covariate values).
    """
    rules = prompts.system
    for name, keep in (
        ("UNIVARIATE", len(columns) == 1),
        ("MULTIVARIATE", len(columns) > 1),
        ("KNOWN_COVARIATE_WINDOW", any(r.future_covariates for r in requests)),
    ):
        rules = re.sub(BLOCK.replace("NAME", name), r"\2" if keep else "", rules, flags=re.DOTALL)
    return [rules]


def user_message(prompts: PromptSet, request: _TranslationRequest) -> str:
    r, template = request, prompts.user
    covariates = [c for c in r.context if c not in r.target]
    known = [c for c in covariates if c in r.future_covariates][:MAX_WINDOW_COVARIATES]
    text = "\n\n".join(f"[{label}]\n{t}" for label, t in r.text.items())
    for slot, present in (("KNOWN_COVARIATE_WINDOW", known), ("COVARIATE_STATS", covariates)):
        if not present:
            template = re.sub(r"## [^\n]*\n\{\{" + slot + r"\}\}\n*", "", template)

    def statistics(c: str, with_role: bool = False) -> str:
        role = (" (known-future)" if c in r.future_covariates else " (past-only)") if with_role else ""
        return f"### {c}{role}\n{column_statistics(r.context[c])}"

    sections = {
        "COLUMNS": lambda: ", ".join(r.target),
        "SPAN": lambda: span_section(r.timestamps, r.context_length),
        "COMPACT_RULER_SUBDAILY_WITH_WEEKDAYS": lambda: step_index(
            r.timestamps, r.context_length, r.prediction_length, text
        ),
        "PER_COLUMN_STATS": lambda: "\n".join(statistics(c) for c in r.target),
        "COVARIATE_STATS": lambda: "\n".join(statistics(c, with_role=True) for c in covariates),
        "KNOWN_COVARIATE_WINDOW": lambda: "\n".join(f"### {c}\n{_future_values(r, c)}" for c in known),
        "TEXT": lambda: text,
    }
    return re.sub(r"\{\{([^{}]*)\}\}", lambda m: sections[m[1]](), template)


def _future_values(request: _TranslationRequest, column: str) -> str:
    """
    A known future covariate over the forecast window: a line per day on a sub-daily grid, else per 7 (daily) or
    12 steps; more than ``MAX_WINDOW_VALUES`` steps as the min..max of blocks of steps.
    """
    values = request.future_covariates[column]
    if not values.size:
        return "no forecast-window values"
    k = int(np.ceil(values.size / MAX_WINDOW_VALUES))
    if k > 1:
        lines = [f"min..max of each block of {k} steps:"]
        for a in range(0, values.size, 12 * k):
            b = min(a + 12 * k, values.size)
            blocks = [values[i : i + k] for i in range(a, b, k)]
            cells = [
                f"{_value(np.nanmin(x))}..{_value(np.nanmax(x))}" if np.isfinite(x).any() else "NaN" for x in blocks
            ]
            lines.append(f"  steps {a}-{b - 1}: " + " ".join(cells))
        return "\n".join(lines)
    ts, cadence = request.timestamps, median_cadence(request.timestamps)
    if is_sub_daily(cadence):
        days = [ts[request.context_length + i].date().isoformat() for i in range(values.size)]
        rows = [(days.index(d), len(days) - 1 - days[::-1].index(d), f" ({d})") for d in dict.fromkeys(days)]
    else:
        width = 7 if cadence is not None and abs(cadence - DAY) < GRID_SLACK * DAY else 12
        rows = [(a, min(a + width, values.size) - 1, "") for a in range(0, values.size, width)]
    return "\n".join(f"  steps {a}-{b}{day}: " + " ".join(_value(v) for v in values[a : b + 1]) for a, b, day in rows)


def _value(v: float) -> str:
    # positional with 4 significant digits: `.4g` would print 17050 as "1.705e+04"
    return np.format_float_positional(v, precision=4, fractional=False, trim="-") if np.isfinite(v) else "NaN"


def median_cadence(ts: list[dt.datetime]) -> float | None:
    if len(ts) < 2:
        return None
    return float(np.median([(b - a).total_seconds() for a, b in itertools.pairwise(ts)]))


def is_sub_daily(cadence: float | None) -> bool:
    return cadence is not None and cadence < 0.75 * DAY


def _format(cadence: float | None) -> str:
    # fine enough to name each step uniquely, so that a copied label resolves to its step
    if cadence is None or not is_sub_daily(cadence):
        return "date"
    return "%Y-%m-%d %H:%M" if cadence >= MINUTE else "%Y-%m-%d %H:%M:%S"


def _label(t: dt.datetime, fmt: str) -> str:
    return t.date().isoformat() if fmt == "date" else t.strftime(fmt)


def span_section(ts: list[dt.datetime], context_length: int) -> str:
    cadence = median_cadence(ts[:context_length])
    if not cadence:
        return f"Context: {context_length} steps."
    grid = next((name for s, name in GRID_NAMES.items() if abs(cadence - s) <= GRID_SLACK * s), None)
    if grid is None:
        grid = f"{cadence / MINUTE:.0f}-minute" if cadence >= MINUTE else f"{cadence:.0f}-second"
    span = context_length * cadence
    unit = next(((s, u) for s, u in SPAN_UNITS.items() if s > 1.5 * cadence and span >= s), None)
    if unit is None:
        return f"Context: {context_length} {grid} steps."
    value = span / unit[0]
    amount = f"{value:.0f}" if value >= 10 else f"{value:.1f}".removesuffix(".0")
    return f"Context: {context_length} {grid} steps (about {amount} {unit[1]}{'' if amount == '1' else 's'})."


def step_index(ts: list[dt.datetime], context_length: int, prediction_length: int, text: str) -> str:
    """The shorter of the compact step index with and without a line per step of a sub-daily forecast window."""
    return min(
        _compact_index(ts, context_length, prediction_length, text, sub_daily_full_max=0),
        _compact_index(ts, context_length, prediction_length, text, sub_daily_full_max=100),
        key=len,
    )


def _full_index(ts: list[dt.datetime], context_length: int, prediction_length: int) -> str:
    """About 10 context landmarks and a line per forecast step, in day blocks on a sub-daily grid."""
    cadence = median_cadence(ts)
    fmt = _format(cadence)
    daily = fmt == "date" and abs((cadence or 0.0) - DAY) <= GRID_SLACK * DAY

    def line(s: int, t: dt.datetime) -> str:
        return f"  step {s} ({t:%a}) = {_label(t, fmt)}" if daily else f"  step {s} = {_label(t, fmt)}"

    landmarks = sorted({-context_length, *range(-context_length, 0, max(1, context_length // 10)), -1})
    lines = ["Context landmarks:", *(line(s, ts[context_length + s]) for s in landmarks)]
    forecast = [(s, ts[context_length + s]) for s in range(prediction_length)]
    days: dict[dt.date, list[int]] = {}
    for s, t in forecast:
        days.setdefault(t.date(), []).append(s)
    if fmt == "date" or len(days) == 1:
        return "\n".join([*lines, "Forecast steps (full):", *(line(s, t) for s, t in forecast)])
    lines.append("Forecast steps (full), in day blocks — match the day heading, not just the time:")
    for k, (day, steps) in enumerate(days.items(), start=1):
        lines.append(f"# day {k} = {day.isoformat()} {day:%a}, steps {steps[0]}-{steps[-1]} #")
        lines += [line(s, ts[context_length + s]) for s in steps]
    return "\n".join(lines)


def _compact_index(
    ts: list[dt.datetime], context_length: int, prediction_length: int, text: str, sub_daily_full_max: int
) -> str:
    """
    For a forecast window of more than 100 steps (``sub_daily_full_max`` on a sub-daily grid) on a grid without
    gaps: the grid rule, a few landmarks a whole number of days (weeks on a daily grid) apart, the dates ``text``
    names and a heading per day of a sub-daily window. Otherwise the full index.
    """
    gaps = {(b - a).total_seconds() for a, b in itertools.pairwise(ts)}
    cadence = gaps.pop() if len(gaps) == 1 and min(gaps) > 0.0 else None
    sub_daily = is_sub_daily(cadence)
    if cadence is None or prediction_length <= (sub_daily_full_max if sub_daily else 100):
        return _full_index(ts, context_length, prediction_length)
    fmt = _format(cadence)
    daily = cadence == DAY
    unit = int(DAY // cadence) if sub_daily and DAY % cadence == 0 else 7 if daily else 1

    def stride(n: int) -> int:
        return unit * max(1, -(-n // (unit * 7)))

    def line(i: int, weekday: bool) -> str:
        return f"  step {i - context_length}{f' ({ts[i]:%a})' if weekday else ''} = {_label(ts[i], fmt)}"

    spacing = next(
        (
            f"{int(cadence // s)} {name}{'' if cadence == s else 's'}"
            for s, name in ((WEEK, "week"), (DAY, "day"), (HOUR, "hour"), (MINUTE, "minute"), (1, "second"))
            if cadence % s == 0
        ),
        f"{cadence:g} seconds",
    )
    rates = [
        f"{int(s // cadence)} {name}"
        for s, name in ((HOUR, "an hour"), (DAY, "a day"), (WEEK, "a week"))
        if s > cadence and s % cadence == 0
    ][:2]
    rates_text = f" ({', '.join(rates)})" if rates else ""
    end = context_length + prediction_length
    named = sorted(_named_steps(text, ts, sub_daily))
    named = ([i for i in named if context_length <= i < end] + [i for i in named if i < context_length])[:40]
    back, ahead = stride(context_length), stride(prediction_length)
    context_rows = {0, context_length - 1, *range(context_length - back, 0, -back)}
    context_rows |= {i for i in named if i < context_length}
    forecast_rows = {context_length, end - 1, *(i for i in named if i >= context_length)}
    if sub_daily and unit > 24:  # finer than hourly: a row every 6 hours
        quarters = (dt.time(6), dt.time(12), dt.time(18))
        forecast_rows |= {i for i in range(context_length, end) if ts[i].time() in quarters}
    elif not sub_daily:
        forecast_rows |= set(range(context_length + ahead, end, ahead))
    lines = [
        (
            f"Grid: one step every {spacing}, without gaps{rates_text}. A step not listed below: step N is "
            f"N × {spacing} after step 0 (a negative N: before it)."
        ),
        f"Forecast window: {prediction_length} steps (step 0 to step {prediction_length - 1}).",
        "Context landmarks:",
        *(line(i, weekday=True) for i in sorted(context_rows)),
    ]
    days: dict[dt.date, list[int]] = {}
    for i in range(context_length, end):
        days.setdefault(ts[i].date(), []).append(i)
    if not sub_daily or len(days) == 1:
        lines.append("Forecast steps: only the steps below are listed, the others follow the grid:")
        return "\n".join([*lines, *(line(i, weekday=daily or sub_daily) for i in sorted(forecast_rows))])
    lines.append(
        "Forecast steps in day blocks: each heading gives the day's first and last step and their times; only the "
        "steps below are listed, the others follow the grid — match the day heading, not just the time:"
    )
    for k, (day, idx) in enumerate(days.items(), start=1):
        clock = f"{ts[idx[0]]:%H:%M}-{ts[idx[-1]]:%H:%M}"
        first, last = idx[0] - context_length, idx[-1] - context_length
        lines.append(f"# day {k} = {day.isoformat()} {day:%a}, steps {first}-{last} ({clock}) #")
        lines += [line(i, weekday=False) for i in sorted(forecast_rows) if idx[0] <= i <= idx[-1]]
    return "\n".join(lines)


def _named_steps(text: str, ts: list[dt.datetime], sub_daily: bool) -> set[int]:
    """
    Indices into ``ts`` of the dates ``text`` names, each with the step before it: a grid date itself, the points
    around one off the grid, the first and last point of a bare date on a sub-daily grid.
    """
    index = {t: i for i, t in enumerate(ts)}
    out: set[int] = set()
    for when, whole_day in _text_dates(text, sorted({t.year for t in ts}), sub_daily):
        if whole_day:
            points = [t for t in ts if t.date() == when.date()]
            points = points[:1] + points[-1:]
        elif ts[0] <= when <= ts[-1]:
            i = bisect.bisect_left(ts, when)
            points = [when] if ts[i] == when else ts[max(i - 1, 0) : i + 1]
        else:
            continue
        out |= {i for t in points for i in (index[t] - 1, index[t]) if i >= 0}
    return out


def _text_dates(text: str, years: list[int], sub_daily: bool) -> list[tuple[dt.datetime, bool]]:
    """The dates ``text`` names, ISO or in words, each with whether it stands for a whole day of the grid."""
    out = []
    for m in ISO_DATE.finditer(text):
        try:
            when = dt.datetime.fromisoformat(m[1])
        except ValueError:
            continue
        if m[2] is not None:
            hour, minute = int(m[2]), int(m[3])
            if (hour, minute) == (24, 0):
                when += dt.timedelta(days=1)
            elif hour < 24 and minute < 60:
                when = when.replace(hour=hour, minute=minute)
        out.append((when, m[2] is None and sub_daily))
    for m in WORD_DATE.finditer(text):
        first, day, month = (m[1], m[2], m[3]) if m[3] else (None, m[5], m[4])
        for year in [int(m[6])] if m[6] else years:
            for d in (first, day) if first else (day,):
                try:
                    out.append((dt.datetime(year, MONTHS.index(month) + 1, int(d)), sub_daily))
                except ValueError:  # 29 February of a common year
                    pass
    return out


def date_to_step(date: str, ts: list[dt.datetime], context_length: int) -> int | None:
    """The step of a grid date (a bare date on a daily or coarser grid) or of a date-time within half a step of one."""
    try:
        when = dt.datetime.fromisoformat(date.strip())
    except ValueError:
        return None
    if when.tzinfo is not None:
        return None
    cadence = median_cadence(ts)
    if ":" not in date and when.time() == dt.time(0):
        hits = [] if is_sub_daily(cadence) else [i for i, t in enumerate(ts) if t.date() == when.date()]
        return hits[0] - context_length if hits else None
    distances = [abs((t - when).total_seconds()) for t in ts]
    i = int(np.argmin(distances))
    return i - context_length if distances[i] <= (DAY if cadence is None else cadence) / 2 else None


def snap_to_grid(date: str, ts: list[dt.datetime]) -> str | None:
    """
    On a weekly or coarser grid, the grid date that an off-grid date in its range stands for: the point of its
    period when the grid marks month starts or ends, else the nearest one.
    """
    cadence = median_cadence(ts)
    if cadence is None or cadence < 6.5 * DAY:
        return None
    try:
        when = dt.datetime.fromisoformat(date.strip())
    except ValueError:
        return None
    if when.tzinfo is not None or any(t.date() == when.date() for t in ts):
        return None
    if when < ts[0] or when > ts[-1] + dt.timedelta(seconds=cadence):
        return None
    if all(t.day == 1 for t in ts):
        chosen = max(t for t in ts if t <= when)
    elif all((t + dt.timedelta(days=1)).day == 1 for t in ts):
        chosen = next((t for t in ts if t >= when), ts[-1])
    else:
        chosen = min(ts, key=lambda t: abs((t - when).total_seconds()))
    return _label(chosen, _format(cadence))


def context_frame(values: np.ndarray, min_observed: int = MIN_VALUES) -> dict[str, float] | None:
    """The referents a stated number is read against, or None with fewer than ``min_observed`` observed values."""
    x = values[np.isfinite(values)]
    if x.size < max(1, min_observed):
        return None
    return {
        "recent": float(np.median(x[-max(8, x.size // 8) :])),
        "range": float(x.max() - x.min()),
        "last": float(x[-1]),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def column_statistics(values: np.ndarray) -> str:
    seen = values[np.isfinite(values)]
    if not seen.size:
        return "no observed values in the context"
    recent = np.median(seen[-max(8, seen.size // 8) :])
    lines = [
        f"min={seen.min():.6g}  max={seen.max():.6g}  range={seen.max() - seen.min():.6g}  std={seen.std():.6g}",
        f"mean={seen.mean():.6g}  last value={seen[-1]:.6g}  recent level={recent:.6g}",
    ]
    steps, stds, iqrs = window_spreads(values)
    spreads = [
        f"{name} ({k} steps): " + ", ".join(f"{s}={v:.4g}" for s, v in (("std", std), ("IQR", iqr)) if v > 0.0)
        for name, k, std, iqr in zip(WINDOWS.values(), steps, stds, iqrs)
        if k >= MIN_WINDOW_STEPS and (std > 0.0 or iqr > 0.0)
    ]
    if spreads:
        lines.append("spread by window: " + "; ".join(spreads))
    if seen.size >= MIN_VALUES and iqrs[-1] > 0.0 and abs(recent) >= 2.0 * iqrs[-1]:
        lines.append(f"normal level={recent:.6g}")
    if peaks := excursions(values, iqrs[0]):
        listed = "; ".join(f"{'peak' if h > 0 else 'dip'} {_steps(b)} before the cutoff, {h:+.4g}" for b, h in peaks)
        lines.append(f"standout excursions (height from the median {np.median(seen):.6g}): {listed}")
    observed = np.isfinite(values) & (values != 0.0)
    if observed.any() and (first := int(np.argmax(observed))) > 0:
        lines.append(f"observed from {_steps(values.size - first)} before the cutoff (missing or 0 before)")
    period, swing = dominant_cycle(values)
    if period > 0 and swing > 0.0:
        lines.append(f"dominant cycle: period {period} steps, swing {swing:.4g}")
    return "\n".join(lines)


def _steps(n: int) -> str:
    return f"{n} step{'s' if n != 1 else ''}"


def window_spreads(x: np.ndarray) -> tuple[list[int], list[float], list[float]]:
    """
    The length, std and IQR of each window of the history (from its first observed value), over its observed
    values; the std and IQR are 0 with fewer than 2 of them.
    """
    finite = np.isfinite(x)
    n = int(x.size - np.argmax(finite)) if finite.any() else 0
    steps, stds, iqrs = [], [], []
    for fraction in WINDOWS:
        k = int(n * fraction)
        w = x[x.size - k :][finite[x.size - k :]]
        steps.append(k)
        q25, q75 = np.quantile(w, [0.25, 0.75]) if w.size >= 2 else (0.0, 0.0)
        stds.append(float(w.std()) if w.size >= 2 else 0.0)
        iqrs.append(float(q75 - q25))
    return steps, stds, iqrs


def excursions(x: np.ndarray, iqr: float, max_peaks: int = 4) -> list[tuple[int, float]]:
    """
    The standout excursions from the median, highest first, as (steps before the cutoff, signed height): local
    maxima of the distance from the median at least 3 IQRs high and 3 steps before the cutoff, each its own (the
    series comes back to half its height before a higher one).
    """
    finite = np.isfinite(x)
    if finite.sum() < MIN_VALUES or iqr <= 0.0:
        return []
    median = float(np.median(x[finite]))
    dev = np.where(finite, np.abs(x - median), -1.0)
    n, gap = x.size, max(8, x.size // 64)
    half = gap // 2
    window_max = np.lib.stride_tricks.sliding_window_view(np.pad(dev, half, constant_values=-np.inf), 2 * half + 1)
    top = (dev >= window_max.max(-1)) & (dev > np.concatenate([[-np.inf], dev[:-1]])) & (dev >= 3.0 * iqr)
    top[max(0, n - 3) :] = False
    candidates = np.flatnonzero(top)
    picked: list[int] = []
    for i in candidates[np.argsort(-dev[candidates], kind="stable")]:
        if len(picked) == max_peaks:
            break
        if all(abs(i - j) >= gap and dev[min(i, j) : max(i, j) + 1].min() <= 0.5 * dev[i] for j in picked):
            picked.append(int(i))
    return [(n - i, float(x[i] - median)) for i in picked]


def dominant_cycle(values: np.ndarray) -> tuple[int, float]:
    """
    The period and swing of the dominant cycle of the detrended last 4096 observed values: the lag of the highest
    autocorrelation after its first dip below 0 if it reaches 0.5, and the median range of the last 4 periods.
    (0, 0.0) without one.
    """
    x = values[np.isfinite(values)][-4096:]
    if x.size < 24:
        return 0, 0.0
    t = np.arange(x.size, dtype=np.float64)
    y = x - np.polyval(np.polyfit(t, x, 1), t)
    energy = float(np.dot(y, y))
    if energy <= 0.0:
        return 0, 0.0
    f = np.fft.rfft(y, 2 * x.size)
    acf = np.fft.irfft(f * np.conj(f))[1 : x.size // 3 + 1] / energy
    below = np.flatnonzero(acf < 0.0)
    if not below.size:
        return 0, 0.0
    lag = int(below[0] + np.argmax(acf[below[0] :]))
    period = lag + 1
    if period < 2 or acf[lag] < 0.5:
        return 0, 0.0
    swings = [np.ptp(y[y.size - (i + 1) * period : y.size - i * period]) for i in range(min(4, x.size // period))]
    return period, float(np.median(swings))
