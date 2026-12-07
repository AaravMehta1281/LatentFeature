"""All tunable thresholds live here. Load from YAML, override with ``section.key=value``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DetectionConfig:
    pose_model: str = "models/yolo11n-pose.pt"
    detect_model: str = "models/yolo11n.pt"
    face_model: str = "models/face_landmarker.task"
    device: str | None = None  # e.g. "mps", "cpu"; None = auto
    # Low floor used when *caching* detections; the thresholds below are applied later.
    cache_conf_floor: float = 0.1
    max_faces: int = 3
    # Thresholds applied in the signals stage.
    person_conf: float = 0.4
    phone_conf: float = 0.25
    laptop_conf: float = 0.3


@dataclass
class TimingConfig:
    # A raw interval more than this relative distance from every tier is used as-is
    # (not snapped), with a warning: the footage isn't a native iPhone time-lapse.
    tier_tolerance: float = 0.25
    # Session durations within this fraction of a tier boundary don't warn on tier mismatch.
    boundary_slack: float = 0.05
    # Interval assumed for threshold->frame conversion when the real interval is unknown.
    unknown_interval_assumption: float = 1.0
    expected_playback_fps: float = 30.0
    playback_fps_tolerance: float = 3.0
    # Mean abs pixel diff (0-255, on 64x64 grayscale) below which frames count as duplicates.
    duplicate_diff_threshold: float = 0.5


@dataclass
class MainUserConfig:
    match_iou: float = 0.3
    # Max center distance for a track match, as a fraction of the frame diagonal.
    max_center_dist: float = 0.15
    # Warn if the runner-up track's score is at least this fraction of the best.
    ambiguity_ratio: float = 0.6


@dataclass
class PhoneConfig:
    # device_area / face_area must be below this to count as a phone (not a tablet).
    max_area_ratio_face: float = 2.0
    # Fallback when no face: device_area / main_user_box_area.
    max_area_ratio_person: float = 0.05
    # Wrist-to-device distance / person box height.
    max_hand_dist: float = 0.12
    # Face-box-to-device distance / person box height (phone held up to face).
    max_face_dist: float = 0.1
    wrist_kpt_conf: float = 0.3
    # With no wrist keypoints, count a phone as held if it overlaps the user's box.
    held_if_overlap_without_wrists: bool = True


@dataclass
class ConversationConfig:
    turn_angle_deg: float = 25.0
    # Sign convention of yaw vs image direction. "auto" works it out per session by
    # comparing face yaw with where the nose sits relative to the eyes/ears/shoulders;
    # true/false force it.
    yaw_positive_is_image_right: bool | str = "auto"
    # Auto sign: weighted share of pose measurements that must agree, else fall back to true.
    sign_min_agreement: float = 0.7
    min_faces_for_baseline: int = 5
    # Ignore other-person boxes shorter than this fraction of the main user's box height.
    min_height_frac_of_main: float = 0.25
    # Other-person boxes overlapping the main user more than this are treated as duplicates.
    duplicate_iou: float = 0.7
    # --- head direction from pose keypoints (used when the face isn't found)
    pose_kpt_conf: float = 0.5
    # A pose measurement is used only if it correlates with face yaw at least this well
    # in this session, over at least pose_fit_min_samples frames.
    pose_fit_min_corr: float = 0.4
    pose_fit_min_samples: int = 20
    # Pose measurements beyond the calibration range by more than this fraction of the
    # range are treated as unreliable (keypoint glitches, rotated camera).
    pose_range_margin: float = 0.5
    # Confidence multiplier for states that rely on pose-estimated yaw.
    pose_yaw_conf_factor: float = 0.8
    # --- is the other person facing the main user?
    # Other person counts as facing the user when turned this far toward the user's side.
    other_facing_angle_deg: float = 15.0
    # If true, a conversation needs the other person to visibly face the user.
    require_mutual: bool = False
    # Confidence multipliers when the other person's direction is unknown / facing away.
    mutual_unknown_factor: float = 0.85
    mutual_away_factor: float = 0.7
    # --- turned away (long head turn not toward anyone or any work direction)
    away_angle_deg: float = 35.0
    # Directions holding at least this share of the session's yaw samples count as
    # work directions (e.g. a second monitor), not "turned away".
    work_direction_min_share: float = 0.15
    # Half-width (degrees) of the window used to find work directions.
    work_direction_halfwidth_deg: float = 10.0


@dataclass
class TemporalConfig:
    smoothing_window_s: float = 10.0
    merge_gap_s: float = 10.0
    min_duration_s: dict[str, float] = field(
        default_factory=lambda: {
            "absent": 30.0,
            "on_phone": 10.0,
            "possible_conversation": 15.0,
            "other_person_present": 15.0,
            "turned_away": 30.0,
        }
    )
    other_person_counts_against_focus: bool = False
    turned_away_counts_against_focus: bool = True


@dataclass
class ReportConfig:
    working_sample_every: int = 25  # save every Nth working frame in debug output
    jpeg_quality: int = 85


@dataclass
class Config:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    main_user: MainUserConfig = field(default_factory=MainUserConfig)
    phone: PhoneConfig = field(default_factory=PhoneConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _update(obj: Any, data: dict[str, Any], path: str = "") -> None:
    valid = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        where = f"{path}{key}"
        if key not in valid:
            raise KeyError(f"Unknown config key: {where}")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"Config section {where} must be a mapping")
            _update(current, value, f"{where}.")
        elif isinstance(current, dict) and isinstance(value, dict):
            merged = dict(current)
            merged.update(value)
            setattr(obj, key, merged)
        else:
            setattr(obj, key, value)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Build a Config from defaults, an optional YAML file, then ``a.b=value`` overrides."""
    cfg = Config()
    if path is not None:
        data = yaml.safe_load(Path(path).read_text()) or {}
        _update(cfg, data)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        nested: dict[str, Any] = {}
        cursor = nested
        parts = dotted.strip().split(".")
        for p in parts[:-1]:
            cursor = cursor.setdefault(p, {})
        cursor[parts[-1]] = yaml.safe_load(raw)
        _update(cfg, nested)
    return cfg
