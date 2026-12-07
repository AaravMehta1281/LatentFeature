import pytest

from focus_analyzer.config import TemporalConfig
from focus_analyzer.schema import State
from focus_analyzer.temporal import (
    extract_runs,
    filter_min_duration,
    merge_gaps,
    process_states,
    smooth,
    smoothing_window_frames,
    summarize,
)
from focus_analyzer.timing import resolve_interval

W, A, P, C, O = (
    State.WORKING,
    State.ABSENT,
    State.ON_PHONE,
    State.POSSIBLE_CONVERSATION,
    State.OTHER_PERSON_PRESENT,
)


def seq(*parts):
    """seq((W, 3), (P, 2)) -> [W, W, W, P, P]"""
    return [s for s, n in parts for _ in range(n)]


@pytest.mark.parametrize("interval,expected", [(0.5, 19), (1, 9), (2, 5), (4, 1), (8, 1)])
def test_smoothing_window(interval, expected):
    assert smoothing_window_frames(10, interval) == expected


def test_smooth_removes_single_flicker():
    assert smooth(seq((W, 3), (P, 1), (W, 3)), 3) == seq((W, 7))
    assert smooth(seq((P, 3), (W, 1), (P, 3)), 3) == seq((P, 7))


def test_smooth_window_1_is_identity():
    s = seq((W, 1), (P, 1), (W, 1))
    assert smooth(s, 1) == s


def test_smooth_keeps_sustained_runs():
    s = seq((W, 5), (P, 5), (W, 5))
    assert smooth(s, 3) == s


def test_smooth_tie_prefers_current():
    # Edge window [W, P] at i=0 is a tie -> keep W.
    assert smooth([W, P, P], 3)[0] is W


def test_extract_runs():
    runs = extract_runs(seq((W, 2), (A, 3), (W, 1)))
    assert [(r.state, r.start, r.end) for r in runs] == [(W, 0, 1), (A, 2, 4), (W, 5, 5)]


def test_merge_gaps_same_type():
    s = seq((P, 4), (W, 2), (P, 4))
    assert merge_gaps(s, 3) == seq((P, 10))


def test_merge_gaps_gap_too_long():
    s = seq((P, 4), (W, 3), (P, 4))
    assert merge_gaps(s, 3) == s


def test_merge_gaps_different_types_not_merged():
    s = seq((P, 4), (W, 1), (A, 4))
    assert merge_gaps(s, 3) == s


def test_merge_gaps_chain():
    s = seq((P, 2), (W, 1), (P, 2), (W, 1), (P, 2))
    assert merge_gaps(s, 2) == seq((P, 8))


def test_merge_gaps_only_working_gaps():
    s = seq((P, 2), (O, 1), (P, 2))
    assert merge_gaps(s, 5) == s


def test_filter_min_duration():
    s = seq((W, 2), (P, 2), (W, 2), (A, 5), (W, 1))
    out = filter_min_duration(s, {P: 3, A: 5})
    assert out == seq((W, 6), (A, 5), (W, 1))


def test_merge_before_filter_rescues_fragmented_event():
    # Interval 1s: two 8s phone runs with a 3s gap. min phone = 10s, merge gap = 10s.
    timing = resolve_interval(19, override_interval=1.0)
    raw = seq((P, 8), (W, 3), (P, 8))
    cfg = TemporalConfig(smoothing_window_s=0)
    res = process_states(raw, [0.9] * len(raw), timing, cfg)
    assert res.final == seq((P, 19))
    assert len(res.events) == 1
    ev = res.events[0]
    assert (ev.start_s, ev.end_s) == (0, 19)


def test_summarize_percentages_and_focus():
    timing = resolve_interval(10, override_interval=2.0)
    s = seq((W, 6), (A, 2), (O, 2))
    summ = summarize(s, timing, other_person_counts_against_focus=False)
    assert summ.breakdown_percent[W] == pytest.approx(60)
    assert summ.breakdown_percent[A] == pytest.approx(20)
    assert summ.focus_percent == pytest.approx(80)  # other_person not penalized
    assert sum(summ.breakdown_percent.values()) == pytest.approx(100)
    assert summ.real_duration_seconds == 20
    assert summarize(s, timing, True).focus_percent == pytest.approx(60)


def test_summarize_empty():
    timing = resolve_interval(1, override_interval=1.0)
    assert summarize([], timing, False).focus_percent is None


def test_events_have_real_seconds():
    # 2s interval: absent >= 30s -> 15 frames.
    n = 100
    raw = seq((W, 20), (A, 20), (W, 60))
    timing = resolve_interval(n, override_interval=2.0)
    res = process_states(raw, [1.0] * n, timing, TemporalConfig())
    assert len(res.events) == 1
    ev = res.events[0]
    assert ev.type is A
    assert (ev.start_s, ev.end_s) == (40, 80)
    assert res.summary.focus_percent == pytest.approx(80)


def test_short_absent_reverts_to_working():
    raw = seq((W, 20), (A, 10), (W, 20))  # 20s absent at 2s/frame < 30s
    timing = resolve_interval(len(raw), override_interval=2.0)
    res = process_states(raw, [1.0] * len(raw), timing, TemporalConfig())
    assert res.events == []
    assert res.summary.focus_percent == pytest.approx(100)


def test_unreliable_timing_gives_null_seconds():
    raw = seq((W, 300), (A, 100), (W, 300))
    timing = resolve_interval(len(raw))  # 700 frames -> unknown
    res = process_states(raw, [1.0] * len(raw), timing, TemporalConfig())
    assert len(res.events) == 1
    assert res.events[0].start_s is None and res.events[0].end_s is None
    assert res.events[0].start_idx == 300
    assert res.summary.real_duration_seconds is None
    assert res.summary.focus_percent == pytest.approx(600 / 7)


def test_event_confidence_is_mean():
    raw = seq((W, 2), (A, 4), (W, 2))
    timing = resolve_interval(len(raw), override_interval=8.0)
    conf = [1, 1, 0.5, 0.7, 0.9, 0.9, 1, 1]
    res = process_states(raw, conf, timing, TemporalConfig())
    assert res.events[0].confidence == pytest.approx(0.75)


def test_8s_interval_single_frame_phone_event_counts():
    # 10s min phone at 8s/frame -> 2 frames; window collapses to 1.
    raw = seq((W, 5), (P, 2), (W, 5))
    timing = resolve_interval(len(raw), override_interval=8.0)
    res = process_states(raw, [1.0] * len(raw), timing, TemporalConfig())
    assert [e.type for e in res.events] == [P]
    assert (res.events[0].start_s, res.events[0].end_s) == (40, 56)


def test_mismatched_lengths_raise():
    timing = resolve_interval(3, override_interval=1.0)
    with pytest.raises(ValueError):
        process_states([W, W, W], [1.0], timing, TemporalConfig())


def test_summarize_turned_away_focus_flag():
    timing = resolve_interval(10, override_interval=2.0)
    s = seq((W, 8), (State.TURNED_AWAY, 2))
    assert summarize(s, timing, False).focus_percent == pytest.approx(80)
    assert summarize(s, timing, False, turned_away_counts_against_focus=False).focus_percent == pytest.approx(100)
