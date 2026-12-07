"""Core data types shared by every stage of the pipeline.

Pass 1 (detectors) produces ``FrameDetections``; Pass 2 (signals) turns those into
``FrameSignals`` with a ``State``; Pass 3 (temporal) turns states into ``Event``s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

# COCO-17 keypoint indices used by YOLO-pose.
KPT_NOSE = 0
KPT_LEFT_EYE = 1
KPT_RIGHT_EYE = 2
KPT_LEFT_EAR = 3
KPT_RIGHT_EAR = 4
KPT_LEFT_SHOULDER = 5
KPT_RIGHT_SHOULDER = 6
KPT_LEFT_WRIST = 9
KPT_RIGHT_WRIST = 10


class State(StrEnum):
    """Per-frame state. Declaration order == priority order (highest first)."""

    ABSENT = "absent"
    ON_PHONE = "on_phone"
    POSSIBLE_CONVERSATION = "possible_conversation"
    TURNED_AWAY = "turned_away"
    OTHER_PERSON_PRESENT = "other_person_present"
    WORKING = "working"


STATE_PRIORITY: tuple[State, ...] = tuple(State)
DISTRACTION_STATES: tuple[State, ...] = tuple(s for s in State if s is not State.WORKING)


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates (x1, y1) top-left, (x2, y2) bottom-right."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def iou(self, other: Box) -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def distance_to_point(self, x: float, y: float) -> float:
        """Euclidean distance from a point to this box (0 if inside)."""
        dx = max(self.x1 - x, 0.0, x - self.x2)
        dy = max(self.y1 - y, 0.0, y - self.y2)
        return math.hypot(dx, dy)

    def distance_to_box(self, other: Box) -> float:
        """Euclidean gap between two boxes (0 if they overlap)."""
        dx = max(other.x1 - self.x2, 0.0, self.x1 - other.x2)
        dy = max(other.y1 - self.y2, 0.0, self.y1 - other.y2)
        return math.hypot(dx, dy)

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2, self.conf]

    @classmethod
    def from_list(cls, v: list[float]) -> Box:
        return cls(*v)


@dataclass(frozen=True)
class Person:
    box: Box
    # COCO-17 keypoints as (x, y, conf) triples; None if pose unavailable.
    keypoints: tuple[tuple[float, float, float], ...] | None = None

    def wrists(self, min_conf: float) -> list[tuple[float, float]]:
        if not self.keypoints or len(self.keypoints) <= KPT_RIGHT_WRIST:
            return []
        out = []
        for idx in (KPT_LEFT_WRIST, KPT_RIGHT_WRIST):
            x, y, c = self.keypoints[idx]
            if c >= min_conf:
                out.append((x, y))
        return out

    def kpt(self, idx: int, min_conf: float) -> tuple[float, float] | None:
        """(x, y) of keypoint ``idx`` if present and confident enough."""
        if not self.keypoints or len(self.keypoints) <= idx:
            return None
        x, y, c = self.keypoints[idx]
        return (x, y) if c >= min_conf else None


@dataclass(frozen=True)
class Face:
    box: Box
    yaw: float | None = None  # degrees
    pitch: float | None = None  # degrees


@dataclass
class FrameDetections:
    """Raw detector output for one frame. Detectors use a LOW confidence floor so
    thresholds can be tuned later without re-running models."""

    idx: int
    width: int
    height: int
    persons: list[Person] = field(default_factory=list)
    phones: list[Box] = field(default_factory=list)
    laptops: list[Box] = field(default_factory=list)
    faces: list[Face] = field(default_factory=list)

    @property
    def diagonal(self) -> float:
        return math.hypot(self.width, self.height)


@dataclass
class FrameSignals:
    """Derived per-frame signals plus the chosen state. Every numeric field is
    logged to the debug CSV for threshold tuning."""

    idx: int
    state: State
    confidence: float
    main_user: Person | None = None
    main_face: Face | None = None
    # phone
    phone_box: Box | None = None
    phone_size_ratio: float | None = None
    phone_size_basis: str | None = None  # "face" | "person"
    phone_hand_dist: float | None = None
    phone_face_dist: float | None = None
    phone_held: bool = False
    # conversation
    second_person_count: int = 0
    yaw: float | None = None
    yaw_dev: float | None = None
    yaw_source: str | None = None  # "face" | "pose"
    turned_toward: bool = False
    # Is any other person in frame facing the main user? None = couldn't tell.
    other_facing: bool | None = None
    # Gap between the main user and the nearest other person / main user height.
    other_gap: float | None = None
    # Degrees from the nearest work direction (baseline or a secondary screen).
    work_dir_dev: float | None = None
    turned_away: bool = False

    def to_row(self) -> dict:
        return {
            "frame": self.idx,
            "state": self.state.value,
            "confidence": round(self.confidence, 4),
            "main_user_conf": self.main_user.box.conf if self.main_user else None,
            "face_found": self.main_face is not None,
            "phone_conf": self.phone_box.conf if self.phone_box else None,
            "phone_size_ratio": self.phone_size_ratio,
            "phone_size_basis": self.phone_size_basis,
            "phone_hand_dist": self.phone_hand_dist,
            "phone_face_dist": self.phone_face_dist,
            "phone_held": self.phone_held,
            "second_person_count": self.second_person_count,
            "yaw": self.yaw,
            "yaw_dev": self.yaw_dev,
            "yaw_source": self.yaw_source,
            "turned_toward": self.turned_toward,
            "other_facing": self.other_facing,
            "other_gap": self.other_gap,
            "work_dir_dev": self.work_dir_dev,
            "turned_away": self.turned_away,
        }


@dataclass
class Event:
    type: State
    start_idx: int
    end_idx: int  # inclusive
    confidence: float
    start_s: float | None = None
    end_s: float | None = None

    @property
    def n_frames(self) -> int:
        return self.end_idx - self.start_idx + 1

    def to_dict(self) -> dict:
        return {
            "type": self.type.value,
            "start_frame": self.start_idx,
            "end_frame": self.end_idx,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "confidence": round(self.confidence, 3),
        }
