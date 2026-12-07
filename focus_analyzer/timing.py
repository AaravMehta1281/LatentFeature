"""Frame -> real-time conversion for iPhone time-lapses.

iPhone tiers (community-tested on iOS 8; verify on current iOS):
    < 10 min  -> 0.5 s/frame
    10-20 min -> 1 s
    20-40 min -> 2 s
    40-80 min -> 4 s
    80 min +  -> 8 s
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

TIERS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
# Lower bound (real seconds) at which each tier begins.
TIER_STARTS_S: tuple[float, ...] = (0.0, 600.0, 1200.0, 2400.0, 4800.0)
# Any recording >= 10 min yields at least this many frames.
MIN_FRAMES_IF_LONG = 600


@dataclass
class TimingResult:
    interval_seconds: float | None
    source: str  # "session_duration" | "override" | "inferred_short" | "unknown"
    reliable: bool
    frame_count: int
    # Interval used to convert second-based thresholds to frames. Equals
    # interval_seconds when known, otherwise a conservative assumption.
    interval_for_thresholds: float
    warnings: list[str] = field(default_factory=list)

    @property
    def real_duration_seconds(self) -> float | None:
        if not self.reliable or self.interval_seconds is None:
            return None
        return self.frame_count * self.interval_seconds

    def frame_to_seconds(self, idx: int) -> float | None:
        if not self.reliable or self.interval_seconds is None:
            return None
        return idx * self.interval_seconds


def snap_to_tier(raw_interval: float) -> float:
    """Nearest tier in log space (tiers double, so log distance is the fair metric)."""
    if raw_interval <= 0:
        raise ValueError("interval must be positive")
    return min(TIERS, key=lambda t: abs(math.log2(raw_interval / t)))


def expected_interval_for_duration(real_seconds: float) -> float:
    """Tier the iPhone would use for a recording of this real length."""
    if real_seconds < 0:
        raise ValueError("duration must be non-negative")
    return TIERS[bisect.bisect_right(TIER_STARTS_S, real_seconds) - 1]


def _near_tier_boundary(real_seconds: float, slack: float) -> bool:
    return any(b > 0 and abs(real_seconds - b) <= b * slack for b in TIER_STARTS_S)


def seconds_to_frames(threshold_seconds: float, interval: float) -> int:
    """``max(1, ceil(threshold / interval))`` with float-noise protection."""
    if interval <= 0:
        raise ValueError("interval must be positive")
    return max(1, math.ceil(threshold_seconds / interval - 1e-9))


def resolve_interval(
    frame_count: int,
    session_seconds: float | None = None,
    override_interval: float | None = None,
    *,
    tier_tolerance: float = 0.25,
    boundary_slack: float = 0.05,
    unknown_interval_assumption: float = 1.0,
) -> TimingResult:
    """Resolve seconds-per-frame. Priority: session duration > override > short-video inference."""
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    warnings: list[str] = []

    if session_seconds is not None:
        if session_seconds <= 0:
            raise ValueError("session duration must be positive")
        raw = session_seconds / frame_count
        snapped = snap_to_tier(raw)
        rel_err = abs(raw / snapped - 1)
        if rel_err > tier_tolerance:
            # Not a native iPhone time-lapse (e.g. an app export, or a session with
            # pauses): trust the given duration and use the exact interval.
            warnings.append(
                f"raw interval {raw:.3f}s is {rel_err:.0%} from nearest iPhone tier {snapped}s; "
                "using the exact interval from the session duration (not a native iPhone "
                "time-lapse?)"
            )
            if override_interval is not None and override_interval != raw:
                warnings.append(
                    f"--interval-seconds {override_interval} ignored; session duration gives "
                    f"{raw:.3f}s"
                )
            return TimingResult(raw, "session_duration_exact", True, frame_count, raw, warnings)
        expected = expected_interval_for_duration(session_seconds)
        if expected != snapped and not _near_tier_boundary(session_seconds, boundary_slack):
            warnings.append(
                f"snapped interval {snapped}s disagrees with tier table ({expected}s for "
                f"{session_seconds / 60:.1f} min); iOS tiers may have changed"
            )
        if override_interval is not None and override_interval != snapped:
            warnings.append(
                f"--interval-seconds {override_interval} ignored; session duration gives {snapped}s"
            )
        return TimingResult(snapped, "session_duration", True, frame_count, snapped, warnings)

    if override_interval is not None:
        if override_interval <= 0:
            raise ValueError("override interval must be positive")
        if override_interval not in TIERS:
            warnings.append(f"override interval {override_interval}s is not a known iPhone tier")
        return TimingResult(
            override_interval, "override", True, frame_count, override_interval, warnings
        )

    if frame_count < MIN_FRAMES_IF_LONG:
        return TimingResult(TIERS[0], "inferred_short", True, frame_count, TIERS[0], warnings)

    warnings.append(
        f"{frame_count} frames is ambiguous without session duration; reporting percentages only "
        f"(thresholds assume {unknown_interval_assumption}s/frame)"
    )
    return TimingResult(
        None, "unknown", False, frame_count, unknown_interval_assumption, warnings
    )
