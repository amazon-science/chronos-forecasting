# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""A statement's position row, as the released text checkpoint was trained (``text_version`` 1): a 0/1 row over the
item's context and forecast window marking where the statement happens; a seasonality's is a wave (+1 at its highs,
-1 at its lows)."""

import itertools
from typing import get_args

import numpy as np

from .translation import Statement, StatementType

#: a seasonality row marks at most this many highs (lows) at or after the forecast start
_MAX_PEAKS = 3


def position_row(statement: Statement, *, context_length: int, prediction_length: int) -> np.ndarray:
    """The row over ``[-context_length, prediction_length)`` (index 0: the oldest context step) for ``statement``: a
    seasonality with a period is a wave through its highs and lows, a bound without episodes is all ones, a jump marks
    the first step of each episode, any other statement its episodes."""
    n = context_length + prediction_length
    kind, episodes = statement.type, list(statement.episodes)
    if kind == "seasonality" and statement.period_steps:
        marks = _seasonality_marks(statement, context_length=context_length, prediction_length=prediction_length)
        return _cycle_wave(n, statement.period_steps, marks)
    if kind == "censor" and not episodes:
        return np.ones(n, dtype=np.float64)
    if kind == "jump":
        episodes = [(a, a) for a, _ in episodes]
    elif kind not in get_args(StatementType):
        raise ValueError(f"Unknown statement type {kind!r}")
    row = np.zeros(n, dtype=np.float64)
    for start, end in episodes:
        lo, hi = max(0, int(start) + context_length), min(n - 1, int(end) + context_length)
        if lo <= hi:
            row[lo : hi + 1] = 1.0
    return row


def _cycle_wave(n: int, period: float, marks: list[tuple[float, float, float]]) -> np.ndarray:
    """+1 over each high and -1 over each low (``marks``: ``(first, last, level)`` row positions), a half cosine
    between a high and a low, a whole one between two of a kind, the cosine at the period before the first and after
    the last; without marks, the clock ``(t / period) mod 1``."""
    t = np.arange(n, dtype=np.float64)
    if not marks:
        return (t / period) % 1.0
    marks = sorted(marks)
    first, last = marks[0], marks[-1]
    row = np.where(t < first[0], first[2] * np.cos(2 * np.pi * (t - first[0]) / period), 0.0)
    row = np.where(t > last[1], last[2] * np.cos(2 * np.pi * (t - last[1]) / period), row)
    for a, b, level in marks:
        row[(t >= a) & (t <= b)] = level
    for (_, end, level), (start, _, next_level) in itertools.pairwise(marks):
        inside = (t > end) & (t < start)
        u = (t[inside] - end) / (start - end)
        row[inside] = level * np.cos(np.pi * u) if level != next_level else level * np.cos(2 * np.pi * u)
    return row


def _cycle_train(side: list[tuple[int, int]], period: int, *, lo: int, end: int) -> list[tuple[int, int]]:
    """``side``'s ``(first, last)`` steps, sorted, with the ones the period adds: back to ``lo`` before the first, in
    a gap of more than one and a half periods, and up to ``end`` after the last."""
    a, b = side[0]
    out = [(a - k * period, b - k * period) for k in range((a - lo) // period, 0, -1)]
    for (a, b), nxt in zip(side, [*side[1:], None]):
        out.append((a, b))
        stop = end if nxt is None else nxt[0] - period / 2
        k = 1
        while a + k * period <= stop:
            out.append((a + k * period, b + k * period))
            k += 1
    return out


def _seasonality_marks(
    statement: Statement, *, context_length: int, prediction_length: int
) -> list[tuple[float, float, float]]:
    """Every high (+1) and low (-1) of the window, in row positions: an episode is a low when a step of ``lows`` lies
    inside it or a whole number of periods away, else a high; each side repeats by the period across the window, and
    past its end up to ``_MAX_PEAKS`` at or after the forecast start."""
    assert statement.period_steps is not None
    period, n = int(statement.period_steps), context_length + prediction_length
    marks: list[tuple[float, float, float]] = []
    for level in (1.0, -1.0):
        side = sorted(
            (a, b)
            for a, b in statement.episodes
            if (level < 0) == any((s - a) % period <= b - a for s in statement.lows)
        )
        if not side:
            continue
        train = _cycle_train(side, period, lo=-context_length, end=n)
        inside = [(a, b) for a, b in train if a < prediction_length]
        room = _MAX_PEAKS - sum(a >= 0 for a, _ in inside)
        past = [(a, b) for a, b in train if prediction_length <= a <= n][: max(0, room)]
        marks += [(a + context_length, b + context_length, level) for a, b in [*inside, *past]]
    return marks
