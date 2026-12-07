"""Smoothing, event extraction, gap merging, min-duration filtering, and summary math.

Order of operations: smooth -> merge gaps -> min-duration filter -> events.
Gap merging runs BEFORE the min-duration filter so that a fragmented event
(e.g. two 8 s phone runs split by a 3 s gap) survives as one 19 s event.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from .config import TemporalConfig
from .schema import DISTRACTION_STATES, STATE_PRIORITY, Event, State
from .timing import TimingResult, seconds_to_frames


@dataclass
class Run:
    state: State
    start: int
    end: int  # inclusive

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass
class Summary:
    total_frames: int
    counts: dict[State, int]
    breakdown_percent: dict[State, float]
    focus_percent: float | None
    real_duration_seconds: float | None


@dataclass
class TemporalResult:
    smoothed: list[State]
    final: list[State]
    events: list[Event]
    summary: Summary
    warnings: list[str] = field(default_factory=list)


def smoothing_window_frames(window_s: float, interval: float) -> int:
    """Window in frames: floor(window/interval), forced odd, minimum 1.
    10 s -> 19 @0.5s, 9 @1s, 5 @2s, 1 @4s, 1 @8s."""
    n = int(window_s // interval)
    if n % 2 == 0:
        n -= 1
    return max(1, n)


def smooth(states: Sequence[State], window: int) -> list[State]:
    """Centered sliding majority vote. Ties prefer the frame's own state, then WORKING,
    then priority order. Windows are truncated at the edges."""
    if window <= 1 or not states:
        return list(states)
    half = window // 2
    out: list[State] = []
    for i, cur in enumerate(states):
        counts = Counter(states[max(0, i - half) : i + half + 1])
        best = max(counts.values())
        tied = {s for s, c in counts.items() if c == best}
        if cur in tied:
            out.append(cur)
        elif State.WORKING in tied:
            out.append(State.WORKING)
        else:
            out.append(next(s for s in STATE_PRIORITY if s in tied))
    return out


def extract_runs(states: Sequence[State]) -> list[Run]:
    runs: list[Run] = []
    for i, s in enumerate(states):
        if runs and runs[-1].state is s:
            runs[-1].end = i
        else:
            runs.append(Run(s, i, i))
    return runs


def merge_gaps(states: Sequence[State], max_gap_frames: int) -> list[State]:
    """Fill WORKING gaps shorter than ``max_gap_frames`` between two runs of the same
    distraction state."""
    out = list(states)
    if max_gap_frames <= 1:
        return out
    runs = extract_runs(out)
    for prev, gap, nxt in zip(runs, runs[1:], runs[2:]):
        if (
            gap.state is State.WORKING
            and prev.state is nxt.state
            and prev.state is not State.WORKING
            and gap.length < max_gap_frames
        ):
            for i in range(gap.start, gap.end + 1):
                out[i] = prev.state
    return out


def filter_min_duration(states: Sequence[State], min_frames: dict[State, int]) -> list[State]:
    """Distraction runs shorter than their minimum revert to WORKING."""
    out = list(states)
    for run in extract_runs(out):
        if run.state is State.WORKING:
            continue
        if run.length < min_frames.get(run.state, 1):
            for i in range(run.start, run.end + 1):
                out[i] = State.WORKING
    return out


def build_events(
    states: Sequence[State], confidences: Sequence[float], timing: TimingResult
) -> list[Event]:
    events = []
    for run in extract_runs(states):
        if run.state is State.WORKING:
            continue
        conf_slice = confidences[run.start : run.end + 1]
        conf = sum(conf_slice) / len(conf_slice) if conf_slice else 0.0
        events.append(
            Event(
                type=run.state,
                start_idx=run.start,
                end_idx=run.end,
                confidence=conf,
                start_s=timing.frame_to_seconds(run.start),
                end_s=timing.frame_to_seconds(run.end + 1),
            )
        )
    return events


def summarize(
    states: Sequence[State],
    timing: TimingResult,
    other_person_counts_against_focus: bool,
    turned_away_counts_against_focus: bool = True,
) -> Summary:
    total = len(states)
    counts = {s: 0 for s in State}
    for s in states:
        counts[s] += 1
    if total == 0:
        return Summary(0, counts, {s: 0.0 for s in State}, None, timing.real_duration_seconds)
    pct = {s: 100.0 * c / total for s, c in counts.items()}
    focus = pct[State.WORKING]
    if not other_person_counts_against_focus:
        focus += pct[State.OTHER_PERSON_PRESENT]
    if not turned_away_counts_against_focus:
        focus += pct[State.TURNED_AWAY]
    return Summary(total, counts, pct, focus, timing.real_duration_seconds)


def process_states(
    raw_states: Sequence[State],
    confidences: Sequence[float],
    timing: TimingResult,
    cfg: TemporalConfig,
) -> TemporalResult:
    interval = timing.interval_for_thresholds
    warnings: list[str] = []
    if len(raw_states) != len(confidences):
        raise ValueError("raw_states and confidences must be the same length")

    window = smoothing_window_frames(cfg.smoothing_window_s, interval)
    smoothed = smooth(raw_states, window)
    merged = merge_gaps(smoothed, seconds_to_frames(cfg.merge_gap_s, interval))
    min_frames = {
        s: seconds_to_frames(cfg.min_duration_s.get(s.value, 0.0), interval)
        for s in DISTRACTION_STATES
    }
    final = filter_min_duration(merged, min_frames)

    if len(raw_states) < 3:
        warnings.append(f"very short video ({len(raw_states)} frames); results are unreliable")

    return TemporalResult(
        smoothed=smoothed,
        final=final,
        events=build_events(final, confidences, timing),
        summary=summarize(
            final, timing, cfg.other_person_counts_against_focus,
            cfg.turned_away_counts_against_focus,
        ),
        warnings=warnings,
    )
