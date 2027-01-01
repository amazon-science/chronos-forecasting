# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The translator's reply as ``Statement``s. The LLM gives each statement a sentence, a type and an anchor (dated
episodes, a period, peak and trough marks). The steps are recomputed from the dates, and what the model reads besides
the sentence (the windows of a recurrence, value hints, a bound's level) is read back from the sentence with the
clauses the checkpoint was trained on.
"""

import itertools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any, get_args

import numpy as np

from . import translation
from ._prompt import PromptSet, _TranslationRequest, context_frame, date_to_step, snap_to_grid

STATEMENT_KEYS = {"sentence", "type", "direction", "source", "confidence", "anchor", "variate", "latent"}
ANCHOR_KEYS = {"kind", "episodes", "period_steps", "phase_marks"}
EPISODE_KEYS = {"start_step", "end_step", "start_date", "end_date"}
# a sentence that states a step is dropped when the dates move its steps by more than the tolerance
STATED_STEP = re.compile(r"\b\d+ steps?\b|\bfirst forecast step\b")
STEP_TOLERANCE = {100: 5, 50: 3, 20: 2, 10: 1}


def read_reply(
    reply: Mapping[str, Any], request: _TranslationRequest, prompts: PromptSet
) -> tuple["translation.Statement", ...]:
    """
    The statements of a reply about ``request``'s targets. A statement that breaks the reply schema, or states what
    the model cannot read (a monthly schedule, a size relative to an earlier episode), is dropped.
    """
    by_column = {}
    entries = reply.get("per_variate") or []
    if isinstance(entries, str):  # some models send the array as JSON text
        try:
            entries = json.loads(entries)
        except json.JSONDecodeError as e:
            raise translation.TranslationError(f"per_variate is a string that is not JSON: {entries[:80]!r}") from e
    for entry in entries if isinstance(entries, list) else [entries]:
        if not isinstance(entry, Mapping):
            raise translation.TranslationError(f"A per_variate entry is not an object: {entry!r}")
        column = str(entry.get("variate") or "") or (request.target[0] if len(request.target) == 1 else "")
        if column not in request.target:
            raise translation.TranslationError(f"The reply is about {column!r}, not one of {request.target}")
        # the prompt asks for one entry per column; a later one replaces an earlier one
        by_column[column] = entry.get("statements") or []
    out: list[translation.Statement] = []
    for column, statements in by_column.items():
        dated = [_dated(s, request) for s in map(_normalized, statements) if s is not None]
        out += _to_statements([s for s in dated if s is not None], column, request, _clauses(prompts))
    return tuple(out)


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _normalized(s: Any) -> dict | None:
    """
    ``s`` with its sentence stripped, a cycle's episodes in order (the LLM lists the highs, then the lows) and the
    anchor kind the episodes say; None if it breaks the reply schema.
    """
    if not (isinstance(s, dict) and set(s) <= STATEMENT_KEYS and isinstance(anchor := s.get("anchor"), dict)):
        return None
    episodes, marks = anchor.get("episodes", []), anchor.get("phase_marks")
    if not (
        isinstance(s.get("sentence"), str)
        and s["sentence"].strip()
        and s.get("latent") is None
        and s.get("type") in get_args(translation.StatementType)
        and isinstance(s.get("direction"), (str, type(None)))
        and s.get("source") in ("text", "world", "both")
        and s.get("confidence") in ("high", "medium", "low")
        and set(anchor) <= ANCHOR_KEYS
        and anchor.get("kind") in ("point", "span", "multi", "periodic", "none")
        and (anchor.get("period_steps") is None or _is_int(anchor["period_steps"]))
        and isinstance(episodes, list)
        and all(
            isinstance(e, dict)
            and set(e) <= EPISODE_KEYS
            and _is_int(e.get("start_step"))
            and _is_int(e.get("end_step"))
            and all(isinstance(e.get(k), (str, type(None))) for k in ("start_date", "end_date"))
            for e in episodes
        )
        and (marks is None or isinstance(marks, list))
        and all(
            isinstance(m, dict)
            and set(m) == {"step", "level"}
            and _is_int(m["step"])
            and m["level"] in ("peak", "trough", "boundary")
            for m in marks or []
        )
    ):
        return None
    if s["type"] == "seasonality":
        episodes = sorted(episodes, key=lambda e: e["start_step"])
    kind = anchor["kind"]
    if kind in ("point", "span", "multi") and episodes:
        kind = (
            "multi"
            if len(episodes) > 1
            else "point"
            if episodes[0]["start_step"] == episodes[0]["end_step"]
            else "span"
        )
    s = {**s, "sentence": s["sentence"].strip(), "anchor": {**anchor, "kind": kind, "episodes": episodes}}
    return s if _valid_anchor(s["anchor"]) else None


def _valid_anchor(anchor: dict) -> bool:
    kind, episodes, period = anchor["kind"], anchor["episodes"], anchor.get("period_steps")
    return (
        (kind == "none") == (not episodes)
        and (kind != "point" or (len(episodes) == 1 and episodes[0]["start_step"] == episodes[0]["end_step"]))
        and (kind != "span" or len(episodes) == 1)
        and (kind != "periodic" or (period is not None and period > 0))
        and all(e["start_step"] <= e["end_step"] for e in episodes)
        and all(b["start_step"] > a["end_step"] for a, b in itertools.pairwise(episodes))
    )


def _dated(s: dict, request: _TranslationRequest) -> dict | None:
    """
    ``s`` with its dates snapped to a coarse grid and its steps recomputed from them, unless a date does not resolve
    or the anchor turns invalid. None for a sentence whose stated steps the correction moved too far.
    """
    ts, context_length = request.timestamps, request.context_length
    snapped = [dict(e) for e in s["anchor"]["episodes"]]
    for e in snapped:
        for k in ("start_date", "end_date"):
            if e.get(k) and (date := snap_to_grid(e[k], ts)):
                e[k] = date
    corrected = [dict(e) for e in snapped]
    for e in corrected:
        for step, date in (("start_step", "start_date"), ("end_step", "end_date")):
            if e.get(date) is not None:
                if (resolved := date_to_step(e[date], ts, context_length)) is None:
                    return {**s, "anchor": {**s["anchor"], "episodes": snapped}}
                e[step] = resolved
    if corrected == snapped or not _valid_anchor({**s["anchor"], "episodes": corrected}):
        return {**s, "anchor": {**s["anchor"], "episodes": snapped}}
    if STATED_STEP.search(s["sentence"]):
        for a, b in zip(corrected, snapped):
            length = max(a["end_step"], -1) - max(a["start_step"], 0) + 1
            tolerance = next((t for n, t in STEP_TOLERANCE.items() if length >= n), 0)
            if max(abs(a["start_step"] - b["start_step"]), abs(a["end_step"] - b["end_step"])) > tolerance:
                return None
    return {**s, "anchor": {**s["anchor"], "episodes": corrected}}


def _to_statements(
    statements: list[dict], column: str, request: _TranslationRequest, clauses: "Clauses"
) -> list["translation.Statement"]:
    context = request.context[column]
    frame = context_frame(context)
    resolved = []
    for s in statements:
        if (episodes := _episodes(s, request, clauses)) is not None:
            resolved.append((s, episodes))
    bounds = _bounds(
        [(s, episodes) for s, episodes in resolved if s["type"] == "censor"],
        context,
        request.prediction_length,
        clauses,
    )
    out = []
    for s, episodes in resolved:
        anchor, bound = s["anchor"], bounds.get(id(s))
        try:
            statement = translation.Statement(
                sentence=s["sentence"],
                type=s["type"],
                variate=column,
                episodes=episodes,
                period_steps=anchor.get("period_steps"),
                lows=tuple(m["step"] for m in anchor.get("phase_marks") or [] if m["level"] == "trough"),
                value_hints=tuple(_value_hints(s, frame, clauses)) if frame else (),
                **({bound[0]: bound[1]} if bound else {}),
            )
        except ValueError:  # a period of 0 on an anchor that is not periodic
            continue
        out.append(statement)
    return out


def _episodes(s: dict, request: _TranslationRequest, clauses: "Clauses") -> tuple[tuple[int, int], ...] | None:
    """The steps the position row marks: a recurrence's and a spike train's from the schedule its sentence states."""
    sentence, kind = s["sentence"], s["type"]
    episodes = tuple((e["start_step"], e["end_step"]) for e in s["anchor"]["episodes"])
    if kind in ("level_shift", "jump") and clauses.sized_by_episode(sentence):
        return None
    if kind in ("level_shift", "censor") and clauses.is_recurring(sentence):
        schedule = clauses.schedule(sentence)
        if schedule is None:
            return episodes
        if schedule.period is None:
            return None
        return tuple(schedule.windows(-request.context_length, request.prediction_length)) or episodes
    if kind == "spike" and (schedule := clauses.spike_schedule(sentence)) is not None:
        return tuple(schedule.windows(-request.context_length, request.prediction_length)) or episodes
    if kind == "censor" and not clauses.temporary_bound.search(sentence):
        return ()  # a bound that states no start or end holds throughout
    return episodes


def _value_hints(s: dict, frame: dict[str, float], clauses: "Clauses") -> list[float]:
    """
    The levels a statement says the forecast reaches: its number as a level, or as a change from the last value;
    for a recurrence that changes, the level it changes to as well. No hints for an event that began in the context,
    for a share of the context range, or for a percent of a zero recent level.
    """
    episodes = s["anchor"]["episodes"]
    if episodes and episodes[0]["start_step"] < 0:
        return []

    def hint(sentence: str) -> list[float]:
        q = _quantity(sentence, s.get("direction"), frame)
        if q is None or q[2] == "rel" or (q[2] == "pct" and frame["recent"] == 0):
            return []
        return [q[0] if q[1] == "level" else frame["last"] + q[0]]

    hints = hint(s["sentence"])
    if hints and (changed := clauses.changed_clause(s["sentence"])) is not None:
        hints += hint(changed)
    return hints


BOUND_NUMBER = r"(-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)"
TEMPORARY = re.compile(r"\btemporary\b|\bstarting\b|\blifting\b|\brecurring\b")


def _bounds(
    censors: list[tuple[dict, tuple[tuple[int, int], ...]]],
    context: np.ndarray,
    prediction_length: int,
    clauses: "Clauses",
) -> dict[int, tuple[str, float]]:
    """
    The floor or ceiling of each bound statement (by id). One at the observed extreme counts only when it is
    temporary or one side of a floor and ceiling over the whole window: the truth often passes a "bounded by the
    historical maximum".
    """
    frame = context_frame(context, min_observed=1)
    if frame is None:
        return {}
    read = []
    for s, resolved_episodes in censors:
        if s.get("direction") in ("upper", "lower"):
            upper = s["direction"] == "upper"
        else:
            upper = re.search(r"ceiling|capped|upper|at or below", s["sentence"]) is not None
        level = _bound_level(s["sentence"], upper, frame)
        if level is None or not np.isfinite(level[0]):
            continue
        is_temporary = bool(TEMPORARY.search(s["sentence"]) or clauses.temporary_bound.search(s["sentence"]))
        episodes = resolved_episodes if is_temporary else ()
        held = np.zeros(prediction_length, dtype=bool) if episodes else np.ones(prediction_length, dtype=bool)
        for start, end in episodes:
            held[max(0, start) : max(0, end + 1)] = True
        read.append((s, upper, *level, not held.all()))
    two_sided = {upper for _, upper, _, _, temporary in read if not temporary} == {True, False}
    return {
        id(s): ("ceiling" if upper else "floor", level)
        for s, upper, level, at_extreme, temporary in read
        if temporary or two_sided or not at_extreme
    }


def _bound_level(sentence: str, upper: bool, f: dict[str, float]) -> tuple[float, bool] | None:
    """The level a bound's sentence states, and whether it is the observed extreme."""
    if m := re.search(rf"by up to {BOUND_NUMBER} of the context range (?:above|below) it", sentence):
        return (f["max"] + _number(m[1]) * f["range"] if upper else f["min"] - _number(m[1]) * f["range"]), False
    for side, extreme in (("above", "min"), ("below", "min"), ("below", "max"), ("above", "max")):
        phrase = f"{side} the observed {extreme}imum"
        if m := re.search(rf"about {BOUND_NUMBER} of the context range {phrase}", sentence):
            return f[extreme] + _sign(side) * _number(m[1]) * f["range"], False
    if m := re.search(rf"about {BOUND_NUMBER} of the context range (above|below) (?:its|the) recent level", sentence):
        return f["recent"] + _sign(m[2]) * _number(m[1]) * f["range"], False
    if m := re.search(rf"{BOUND_NUMBER}% (above|below) (?:its|the) recent level", sentence):
        return f["recent"] + _sign(m[2]) * _number(m[1]) / 100 * abs(f["recent"]), False
    if re.search(r"at the observed maximum|at or below the (?:maximum observed|observed maximum)", sentence):
        return f["max"], True
    if re.search(
        r"at the observed minimum|at or above the minimum observed|held above the observed minimum", sentence
    ):
        return f["min"], True
    if m := re.search(rf"at a level about {BOUND_NUMBER}(?=\.$|,|\s+with\b)", sentence) or re.search(
        rf"stay at or (?:above|below) {BOUND_NUMBER}", sentence
    ):
        return _number(m[1]), False
    return None


NUMBER = r"(?P<n>-?\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?)(?![\d.,]*\d)"
PERCENT = NUMBER + r"\s*(?:%|percent|per cent)"
SIDE = (
    r"(?P<side>(?:above|below|higher than|lower than|upward of|beneath|on the high side of|on the low side of)"
    r"(?: (?:its|the) (?:recent level|current level)| the observed (?:minimum|maximum)| it)?)"
)
# what follows a number in the series' units in the sentence forms: the end of its clause, or its time phrase
UNITS_END = (
    r"(?=\s*(?:[,;]|\.(?!\d)|$|throughout|for its duration|while it last|and hold|each time|in each|every time"
    r"|by its end|during it|at its extreme|within the forecast window|in the forecast window))"
)
# (kind, pattern), the first that matches states the sentence's number; a share of the context range states no hint
QUANTITIES = [
    ("range", NUMBER + r" of the context range"),
    (
        "pct_change_from_start",
        r"(?:ending|finishing|reaching|developing) (?:[a-z]+ )+?"
        + PERCENT
        + r" of its recent level "
        + SIDE
        + r" (?:where it began|its start)",
    ),
    ("pct_change", r"(?:height (?:about|around)|reaching roughly) " + PERCENT + r" of its recent level"),
    ("pct_change", PERCENT + r" of its recent level in (?:height|amplitude)"),
    ("times_level", r"(?P<n>-?\d+(?:\.\d+)?) times its (?:normal|usual) level"),
    ("pct_level", PERCENT + " " + SIDE),
    ("share", PERCENT + r" of (?:its|the) recent (?:level|one)"),
    # a size in units may name them ("about 10.8 degC"); range shares and percents are read above
    ("abs_change", r"(?:height (?:about|around)|reaching roughly) " + NUMBER + r"(?![\d.,]*\s*times\b)"),
    ("abs_change", r"about " + NUMBER + r" in amplitude"),
    ("abs_level", r"(?<!\bsit )\b(?:at|near|about|around|to|exactly|roughly) " + NUMBER + UNITS_END),
]
QUANTITY_PATTERNS = [(kind, re.compile(pattern)) for kind, pattern in QUANTITIES]


def _quantity(sentence: str, direction: str | None, f: dict[str, float]) -> tuple[float, str, str] | None:
    """The number a sentence states, in the series' units, with its form (level, change) and surface (abs, pct)."""
    for kind, pattern in QUANTITY_PATTERNS:
        if not (m := pattern.search(sentence)):
            continue
        if kind == "range":
            return None
        n, side = _number(m["n"]), m.groupdict().get("side")
        if side is None:
            sign = -1.0 if direction == "down" else 1.0
        else:
            sign = -1.0 if re.search(r"below|lower|beneath|low side", side) else 1.0
        recent = abs(f["recent"])
        return {
            "pct_change_from_start": (sign * n / 100 * recent, "change", "pct"),
            "pct_change": (sign * n / 100 * recent, "change", "pct"),
            "times_level": (sign * n * recent, "change", "pct"),
            "pct_level": (f["recent"] + sign * n / 100 * recent, "level", "pct"),
            "share": (n / 100 * f["recent"], "level", "pct"),
            "abs_change": (sign * n, "change", "abs"),
            "abs_level": (n, "level", "abs"),
        }[kind]
    return None


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def _sign(side: str) -> float:
    return 1.0 if side == "above" else -1.0


@dataclass(frozen=True)
class Schedule:
    """Windows of ``duration`` steps every ``period`` steps (None: each month start) through the stated one."""

    duration: int
    period: int | None
    start: int
    first: bool = False
    pattern: tuple[int, int] = (1, 1)
    off: bool = False
    stop: int | None = None
    running: bool = False

    def windows(self, lo: int, hi: int) -> list[tuple[int, int]]:
        """
        The windows that start in ``[lo, hi)``: none before a first one, none from ``stop`` on, and with ``off`` only
        the first ``k`` cycles of every ``n`` of the ``pattern``. A stated window farther from the forecast start than
        the longest gap is the first one, unless the train is ``running`` (its next window of a pattern it does not
        size).
        """
        assert self.period is not None
        if self.period <= 0:
            return []
        k, n = self.pattern
        first = self.first or (not self.running and self.start >= self.period * n)
        out = []
        j = (lo - self.duration - self.start) // self.period
        while (s := self.start + j * self.period) < hi:
            on = not self.off or j % n < k
            if s >= lo and on and not (first and s < self.start) and (self.stop is None or s < self.stop):
                out.append((s, s + self.duration - 1))
            j += 1
        return out


SCHEDULE_SLOTS = {"r": r"(?:\d+ cycles|cycle)", "s": r".+?", "q": r"\S+", **dict.fromkeys("dpknmab", r"(\d+)")}


def _pattern(template: str, slots: Mapping[str, str], named: bool = True) -> str:
    parts = re.split(r"\{(\w+)\}", template)
    return "".join(
        re.escape(p) if i % 2 == 0 else f"(?P<{p}>{slots[p]})" if named else slots[p] for i, p in enumerate(parts)
    )


def _schedule_clauses(templates: list[str], slots: Mapping[str, str] = SCHEDULE_SLOTS) -> list[re.Pattern[str]]:
    # "1 step" and "4 steps", and also "4 step"; the longest first, so a clause holding a shorter one wins
    patterns = [re.compile(re.sub(r"\bsteps?\b", "steps?", _pattern(t, slots))) for t in templates]
    return sorted(patterns, key=lambda p: -len(p.pattern))


def _find(patterns: list[re.Pattern[str]], sentence: str) -> re.Match[str] | None:
    return next((m for p in patterns if (m := p.search(sentence))), None)


class Clauses:
    """The clauses the sentences of a prompt set state numbers and schedules in."""

    def __init__(self, clauses: Mapping[str, Any]):
        self.recurrence = {k: _schedule_clauses(v) for k, v in clauses["recurrence"].items()}
        self.recurrence["monthly_at"] = _schedule_clauses(
            clauses["recurrence"]["monthly_at"], {**SCHEDULE_SLOTS, "m": r"(\d+(?:(?:,? and |, )\d+)*)"}
        )
        self.spike = {k: _schedule_clauses(v) for k, v in clauses["spike"].items()}
        self.episode_sizes = [p for v in clauses["episode_reference"].values() for p in _schedule_clauses(v)]
        self.temporary_bound = re.compile(
            "|".join(
                re.escape(c).replace(re.escape("{m}"), r"\S+").replace("steps", "steps?")
                for c in clauses["temporary_censor"]
            )
        )

    def is_recurring(self, sentence: str) -> bool:
        return any(p.match(sentence) for p in self.recurrence["head"])

    def sized_by_episode(self, sentence: str) -> bool:
        return _find(self.episode_sizes, sentence) is not None

    def changed_clause(self, sentence: str) -> str | None:
        """The clause a recurrence's windows change to ("then <clause> from M steps ...")."""
        if not self.is_recurring(sentence) or (m := _find(self.recurrence["change"], sentence)) is None:
            return None
        return m["s"]

    def schedule(self, sentence: str) -> Schedule | None:
        r = self.recurrence
        if every := _find(r["every"], sentence):
            duration, period = int(every["d"]), int(every["p"])
        elif monthly := _find(r["monthly"], sentence):
            duration, period = int(monthly["d"]), None
        else:
            return None
        pattern, off = (1, 1), False
        if m := _find(r["pattern"], sentence):
            pattern, off = (int(m.groupdict().get("k") or 1), int(m["n"])), _find(r["off"], sentence) is not None
        starts = (
            ("first_run", 1, True),
            ("run", 1, False),
            ("first", 1, True),
            ("next", 1, False),
            ("last", -1, False),
        )
        for kind, sign, first in (*starts, ("monthly_at", 1, False)):
            if m := _find(r[kind], sentence):
                start = sign * int(re.findall(r"\d+", m["m"])[0])
                break
        else:
            return None
        stop = None
        if m := _find(r["stop_fwd"], sentence):
            stop = int(m["m"])
        elif m := _find(r["stop_back"], sentence):
            stop = -int(m["m"])
        return Schedule(duration, period, start, first=first, pattern=pattern, off=off, stop=stop)

    def spike_schedule(self, sentence: str) -> Schedule | None:
        r = self.spike
        if (every := _find(r["every"], sentence)) is None:
            return None
        for kind, sign, first in (("first", 1, True), ("cycle", 1, False), ("fwd", 1, False), ("back", -1, False)):
            if m := _find(r[kind], sentence):
                start, running = sign * int(m["m"]), kind == "cycle"
                break
        else:
            return None
        stop = int(m["m"]) if (m := _find(r["stop"], sentence)) else None
        return Schedule(1, int(every["m"]), start, first=first, stop=stop, running=running)


@cache
def _clauses(prompts: PromptSet) -> Clauses:
    return Clauses(prompts.clauses)
