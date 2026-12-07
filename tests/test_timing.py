import pytest

from focus_analyzer.timing import (
    TIERS,
    expected_interval_for_duration,
    resolve_interval,
    seconds_to_frames,
    snap_to_tier,
)


@pytest.mark.parametrize(
    "raw,expected",
    [(0.5, 0.5), (0.6, 0.5), (0.75, 1.0), (1.1, 1.0), (1.9, 2.0), (3.5, 4.0), (8.0, 8.0), (20, 8.0), (0.1, 0.5)],
)
def test_snap_to_tier(raw, expected):
    assert snap_to_tier(raw) == expected


@pytest.mark.parametrize(
    "minutes,expected",
    [(0, 0.5), (5, 0.5), (9.99, 0.5), (10, 1.0), (15, 1.0), (20, 2.0), (39.9, 2.0), (40, 4.0), (79, 4.0), (80, 8.0), (300, 8.0)],
)
def test_expected_interval_for_duration(minutes, expected):
    assert expected_interval_for_duration(minutes * 60) == expected


@pytest.mark.parametrize(
    "minutes,interval", [(5, 0.5), (15, 1.0), (30, 2.0), (60, 4.0), (120, 8.0)]
)
def test_session_duration_each_tier(minutes, interval):
    frames = round(minutes * 60 / interval)
    r = resolve_interval(frames, session_seconds=minutes * 60)
    assert r.interval_seconds == interval
    assert r.source == "session_duration"
    assert r.reliable
    assert r.real_duration_seconds == pytest.approx(minutes * 60)
    assert r.warnings == []


def test_session_slightly_off_still_snaps():
    # Backend says 31 min, phone recorded ~30 min at 2s -> 900 frames.
    r = resolve_interval(900, session_seconds=31 * 60)
    assert r.interval_seconds == 2.0
    assert r.warnings == []


def test_session_off_tier_uses_exact_interval():
    r = resolve_interval(900, session_seconds=900 * 1.4)  # raw 1.4s, between tiers
    assert any("from nearest iPhone tier" in w for w in r.warnings)
    assert r.source == "session_duration_exact"
    assert r.interval_seconds == pytest.approx(1.4)
    assert r.real_duration_seconds == pytest.approx(900 * 1.4)


def test_app_export_exact_interval():
    # Latent share export: 2h 54m of active time compressed into 414 frames.
    r = resolve_interval(414, session_seconds=174 * 60)
    assert r.interval_seconds == pytest.approx(174 * 60 / 414)
    assert r.real_duration_seconds == pytest.approx(174 * 60)
    assert not any("tier table" in w for w in r.warnings)


def test_tier_table_mismatch_warns():
    # 45 min but 1350 frames -> 2s, but the table says 4s for 45 min.
    r = resolve_interval(1350, session_seconds=45 * 60)
    assert r.interval_seconds == 2.0
    assert any("tier table" in w for w in r.warnings)


def test_tier_table_mismatch_suppressed_near_boundary():
    # 20.5 min recording; backend clock vs phone could straddle the 20-min boundary.
    r = resolve_interval(1230, session_seconds=20.5 * 60)
    assert r.interval_seconds == 1.0
    assert not any("tier table" in w for w in r.warnings)


def test_override_used_when_no_session():
    r = resolve_interval(900, override_interval=2.0)
    assert (r.interval_seconds, r.source, r.reliable) == (2.0, "override", True)


def test_override_non_tier_warns():
    r = resolve_interval(900, override_interval=3.0)
    assert r.interval_seconds == 3.0
    assert r.warnings


def test_session_beats_override():
    r = resolve_interval(900, session_seconds=900, override_interval=4.0)
    assert r.interval_seconds == 1.0
    assert any("ignored" in w for w in r.warnings)


@pytest.mark.parametrize("frames", [1, 100, 599])
def test_inferred_short(frames):
    r = resolve_interval(frames)
    assert (r.interval_seconds, r.source, r.reliable) == (0.5, "inferred_short", True)


@pytest.mark.parametrize("frames", [600, 900, 1200])
def test_ambiguous_is_unknown(frames):
    r = resolve_interval(frames)
    assert r.interval_seconds is None
    assert r.source == "unknown"
    assert not r.reliable
    assert r.real_duration_seconds is None
    assert r.frame_to_seconds(10) is None
    assert r.interval_for_thresholds == 1.0
    assert r.warnings


def test_bad_inputs():
    with pytest.raises(ValueError):
        resolve_interval(0)
    with pytest.raises(ValueError):
        resolve_interval(10, session_seconds=-1)
    with pytest.raises(ValueError):
        resolve_interval(10, override_interval=0)


@pytest.mark.parametrize(
    "threshold,interval,expected",
    [(30, 0.5, 60), (30, 1, 30), (30, 2, 15), (30, 4, 8), (30, 8, 4), (5, 8, 1), (0, 2, 1), (10, 0.5, 20), (0.3, 0.1, 3)],
)
def test_seconds_to_frames(threshold, interval, expected):
    assert seconds_to_frames(threshold, interval) == expected


def test_tiers_double():
    assert all(b == 2 * a for a, b in zip(TIERS, TIERS[1:]))
