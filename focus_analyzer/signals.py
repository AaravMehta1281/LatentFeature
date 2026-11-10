"""Pass 2: whole-session analysis of cached detections -> per-frame signals + state.

Needs the whole session up front because main-user selection and baseline yaw
are session-level statistics.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Sequence

from .config import Config
from .schema import Box, Face, FrameDetections, FrameSignals, Person, State


# --------------------------------------------------------------------------- main user


@dataclass
class _Track:
    id: int
    last_box: Box
    frames: dict[int, int] = field(default_factory=dict)  # frame idx -> person idx
    score: float = 0.0  # sum of normalized box areas = size x persistence

    def boxes(self, dets: Sequence[FrameDetections]) -> list[Box]:
        by_idx = {d.idx: d for d in dets}
        return [by_idx[f].persons[p].box for f, p in self.frames.items()]


@dataclass
class MainUserResult:
    # Per frame (aligned with input order): index into that frame's persons, or None.
    person_idx: list[int | None]
    reference_box: Box | None
    warnings: list[str] = field(default_factory=list)


def _center_dist_norm(a: Box, b: Box, diag: float) -> float:
    (ax, ay), (bx, by) = a.center, b.center
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / diag if diag > 0 else 0.0


def _confident_persons(det: FrameDetections, min_conf: float) -> list[int]:
    return [i for i, p in enumerate(det.persons) if p.box.conf >= min_conf]


def select_main_user(dets: Sequence[FrameDetections], cfg: Config) -> MainUserResult:
    """Greedy IoU/center-distance tracking; main user = track with the largest
    sum of normalized box areas (rewards both size and persistence)."""
    mu = cfg.main_user
    min_conf = cfg.detection.person_conf
    tracks: list[_Track] = []

    for det in dets:
        cand = _confident_persons(det, min_conf)
        frame_area = max(1.0, det.width * det.height)
        pairs = []
        for pi in cand:
            box = det.persons[pi].box
            for t in tracks:
                iou = box.iou(t.last_box)
                dist = _center_dist_norm(box, t.last_box, det.diagonal)
                if iou >= mu.match_iou or dist <= mu.max_center_dist:
                    pairs.append((iou, -dist, pi, t))
        pairs.sort(key=lambda x: (x[0], x[1]), reverse=True)
        used_p: set[int] = set()
        used_t: set[int] = set()
        for _, _, pi, t in pairs:
            if pi in used_p or t.id in used_t:
                continue
            used_p.add(pi)
            used_t.add(t.id)
            t.frames[det.idx] = pi
            t.last_box = det.persons[pi].box
            t.score += det.persons[pi].box.area / frame_area
        for pi in cand:
            if pi not in used_p:
                box = det.persons[pi].box
                tracks.append(_Track(len(tracks), box, {det.idx: pi}, box.area / frame_area))

    warnings: list[str] = []
    if not tracks:
        warnings.append("no person detected in any frame")
        return MainUserResult([None] * len(dets), None, warnings)

    tracks.sort(key=lambda t: t.score, reverse=True)
    main = tracks[0]
    if len(tracks) > 1 and tracks[1].score >= mu.ambiguity_ratio * main.score:
        # Only ambiguous if the runner-up is a different place, not a fragment of the same seat.
        ref_a = _median_box(main.boxes(dets))
        ref_b = _median_box(tracks[1].boxes(dets))
        if ref_a.iou(ref_b) < mu.match_iou:
            warnings.append(
                "multiple people with similar presence; no clear primary user "
                f"(scores {main.score:.2f} vs {tracks[1].score:.2f}); picked largest"
            )

    ref = _median_box(main.boxes(dets))
    person_idx: list[int | None] = []
    for det in dets:
        if det.idx in main.frames:
            person_idx.append(main.frames[det.idx])
            continue
        # Second chance: a fragmented track sitting where the main user usually sits.
        best, best_iou = None, mu.match_iou
        for pi in _confident_persons(det, min_conf):
            iou = det.persons[pi].box.iou(ref)
            if iou >= best_iou:
                best, best_iou = pi, iou
        person_idx.append(best)
    return MainUserResult(person_idx, ref, warnings)


def _median_box(boxes: Sequence[Box]) -> Box:
    return Box(
        statistics.median(b.x1 for b in boxes),
        statistics.median(b.y1 for b in boxes),
        statistics.median(b.x2 for b in boxes),
        statistics.median(b.y2 for b in boxes),
        statistics.median(b.conf for b in boxes),
    )


# --------------------------------------------------------------------------- faces / yaw


def assign_main_face(
    det: FrameDetections, main: Person | None, others: Sequence[Person]
) -> Face | None:
    """Main face = largest face whose center is inside the main user's box. With no
    main box, the largest face not inside any other person's box (covers person-
    detection dropouts in low light)."""
    candidates = []
    for f in det.faces:
        cx, cy = f.box.center
        if main is not None:
            if main.box.contains_point(cx, cy):
                candidates.append(f)
        elif not any(o.box.contains_point(cx, cy) for o in others):
            candidates.append(f)
    return max(candidates, key=lambda f: f.box.area, default=None)


def baseline_yaw(faces: Sequence[Face | None], min_samples: int) -> float | None:
    yaws = [f.yaw for f in faces if f is not None and f.yaw is not None]
    if len(yaws) < min_samples:
        return None
    return statistics.median(yaws)


# --------------------------------------------------------------------------- phone


@dataclass
class PhoneCheck:
    box: Box
    size_ratio: float
    size_basis: str
    size_ok: bool
    hand_dist: float | None
    face_dist: float | None
    held: bool


def check_phone(phone: Box, main: Person, face: Face | None, cfg: Config) -> PhoneCheck:
    pc = cfg.phone
    if face is not None and face.box.area > 0:
        ratio, basis, cutoff = phone.area / face.box.area, "face", pc.max_area_ratio_face
    else:
        ratio, basis, cutoff = (
            phone.area / max(1.0, main.box.area),
            "person",
            pc.max_area_ratio_person,
        )
    size_ok = ratio <= cutoff

    h = max(1.0, main.box.height)
    wrists = main.wrists(pc.wrist_kpt_conf)
    hand_dist = min((phone.distance_to_point(x, y) for x, y in wrists), default=None)
    hand_dist = hand_dist / h if hand_dist is not None else None
    face_dist = phone.distance_to_box(face.box) / h if face is not None else None

    near_hand = hand_dist is not None and hand_dist <= pc.max_hand_dist
    near_face = face_dist is not None and face_dist <= pc.max_face_dist
    fallback = (
        not wrists
        and pc.held_if_overlap_without_wrists
        and phone.iou(main.box) > 0
    )
    held = size_ok and (near_hand or near_face or fallback)
    return PhoneCheck(phone, ratio, basis, size_ok, hand_dist, face_dist, held)


def best_phone(
    det: FrameDetections, main: Person, face: Face | None, cfg: Config
) -> PhoneCheck | None:
    """Most confident held phone; if none held, the closest one (logged for tuning)."""
    checks = [
        check_phone(p, main, face, cfg) for p in det.phones if p.conf >= cfg.detection.phone_conf
    ]
    if not checks:
        return None
    held = [c for c in checks if c.held]
    if held:
        return max(held, key=lambda c: c.box.conf)
    return min(checks, key=lambda c: c.hand_dist if c.hand_dist is not None else float("inf"))


# --------------------------------------------------------------------------- conversation


def second_persons(det: FrameDetections, main: Person | None, cfg: Config) -> list[Person]:
    cc = cfg.conversation
    out = []
    for p in det.persons:
        if p is main or p.box.conf < cfg.detection.person_conf:
            continue
        if main is not None:
            if p.box.iou(main.box) > cc.duplicate_iou:
                continue
            if p.box.height < cc.min_height_frac_of_main * main.box.height:
                continue
        out.append(p)
    return out


def is_turned_toward(
    yaw_dev: float | None, main: Person | None, others: Sequence[Person], cfg: Config
) -> bool:
    cc = cfg.conversation
    if yaw_dev is None or main is None or not others or abs(yaw_dev) <= cc.turn_angle_deg:
        return False
    turn_dir = 1 if yaw_dev > 0 else -1  # +1 = turned toward image-right
    if not cc.yaw_positive_is_image_right:
        turn_dir = -turn_dir
    mx = main.box.center[0]
    return any((1 if o.box.center[0] > mx else -1) == turn_dir for o in others)


# --------------------------------------------------------------------------- driver


@dataclass
class SignalsResult:
    frames: list[FrameSignals]
    baseline_yaw: float | None
    warnings: list[str] = field(default_factory=list)


def compute_frame_signals(
    det: FrameDetections, main: Person | None, baseline: float | None, cfg: Config
) -> FrameSignals:
    others = second_persons(det, main, cfg)
    face = assign_main_face(det, main, others)
    sig = FrameSignals(idx=det.idx, state=State.WORKING, confidence=1.0, main_user=main,
                       main_face=face, second_person_count=len(others))

    if face is not None and face.yaw is not None:
        sig.yaw = face.yaw
        if baseline is not None:
            sig.yaw_dev = face.yaw - baseline

    if main is not None:
        pc = best_phone(det, main, face, cfg)
        if pc is not None:
            sig.phone_box = pc.box
            sig.phone_size_ratio = pc.size_ratio
            sig.phone_size_basis = pc.size_basis
            sig.phone_hand_dist = pc.hand_dist
            sig.phone_face_dist = pc.face_dist
            sig.phone_held = pc.held

    sig.turned_toward = is_turned_toward(sig.yaw_dev, main, others, cfg)

    # Priority order.
    if main is None and face is None:
        sig.state = State.ABSENT
        max_person = max((p.box.conf for p in det.persons), default=0.0)
        sig.confidence = 1.0 - max_person
    elif sig.phone_held:
        sig.state = State.ON_PHONE
        sig.confidence = sig.phone_box.conf if sig.phone_box else 0.5
    elif others and sig.turned_toward:
        sig.state = State.POSSIBLE_CONVERSATION
        sig.confidence = max(o.box.conf for o in others)
    elif others:
        sig.state = State.OTHER_PERSON_PRESENT
        sig.confidence = max(o.box.conf for o in others)
    return sig


def compute_signals(dets: Sequence[FrameDetections], cfg: Config) -> SignalsResult:
    mu = select_main_user(dets, cfg)
    warnings = list(mu.warnings)
    mains = [
        det.persons[pi] if pi is not None else None for det, pi in zip(dets, mu.person_idx)
    ]

    # Baseline yaw from the main user's face across the session.
    faces = [
        assign_main_face(det, m, second_persons(det, m, cfg)) for det, m in zip(dets, mains)
    ]
    base = baseline_yaw(faces, cfg.conversation.min_faces_for_baseline)
    if base is None:
        warnings.append("too few faces for a baseline yaw; head-turn logic disabled")

    frames = [compute_frame_signals(det, m, base, cfg) for det, m in zip(dets, mains)]
    return SignalsResult(frames, base, warnings)
