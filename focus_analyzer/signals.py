"""Pass 2: whole-session analysis of cached detections -> per-frame signals + state.

Needs the whole session up front because main-user selection, the pose->yaw
calibration, the yaw sign, and the work directions are session-level statistics.
"""

from __future__ import annotations

import bisect
import math
import statistics
from dataclasses import dataclass, field
from typing import Sequence

from .config import Config
from .schema import (
    KPT_LEFT_EAR,
    KPT_LEFT_EYE,
    KPT_LEFT_SHOULDER,
    KPT_NOSE,
    KPT_RIGHT_EAR,
    KPT_RIGHT_EYE,
    KPT_RIGHT_SHOULDER,
    Box,
    Face,
    FrameDetections,
    FrameSignals,
    Person,
    State,
)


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


# --------------------------------------------------------------------------- head direction
#
# Face yaw (MediaPipe) is the primary head-direction signal, but the face is often lost
# when the user turns far sideways or is backlit. Pose keypoints survive those cases, so
# each session fits a mapping from simple pose measurements to face yaw, on frames that
# have both, and uses it when the face is missing. Which measurement works best depends
# on the camera angle, so the fit picks per session.

POSE_FEATURES: tuple[str, ...] = ("eye", "ear", "shoulder")


def pose_head_features(person: Person, min_conf: float) -> dict[str, float]:
    """Head-turn measurements from pose keypoints, in image space. Each is positive
    when the nose sits to the image-right of its reference point, i.e. the head is
    turned toward image-right. Scale-free (divided by eye or shoulder width).

    eye:      nose vs. eye midpoint / half eye distance
    ear:      nose vs. visible ear(s) / shoulder width (works with one ear)
    shoulder: nose vs. shoulder midpoint / shoulder width
    """
    out: dict[str, float] = {}
    nose = person.kpt(KPT_NOSE, min_conf)
    if nose is None:
        return out
    le, re = person.kpt(KPT_LEFT_EYE, min_conf), person.kpt(KPT_RIGHT_EYE, min_conf)
    ls, rs = person.kpt(KPT_LEFT_SHOULDER, min_conf), person.kpt(KPT_RIGHT_SHOULDER, min_conf)
    # Horizontal offsets only mean "head turn" for an upright person. If the shoulder
    # (or eye) line is steeper than 45°, the camera or person is sideways: skip.
    line = (ls, rs) if ls and rs else (le, re) if le and re else None
    if line and abs(line[1][1] - line[0][1]) > abs(line[1][0] - line[0][0]):
        return out
    if le and re and abs(re[0] - le[0]) > 1:
        out["eye"] = (nose[0] - (le[0] + re[0]) / 2) / (abs(re[0] - le[0]) / 2)
    if ls and rs and abs(rs[0] - ls[0]) > 1:
        sw = abs(rs[0] - ls[0])
        ears = [e[0] for e in (person.kpt(KPT_LEFT_EAR, min_conf), person.kpt(KPT_RIGHT_EAR, min_conf)) if e]
        if ears:
            out["ear"] = (nose[0] - sum(ears) / len(ears)) / sw
        out["shoulder"] = (nose[0] - (ls[0] + rs[0]) / 2) / sw
    return out


@dataclass
class FeatureFit:
    """yaw ~= intercept + slope * feature. Reduced-major-axis fit (slope = sign(r) *
    sd_yaw / sd_feature) so estimates keep the real spread of head turns instead of
    shrinking toward the mean like least squares does with noisy inputs."""

    name: str
    slope: float
    intercept: float
    corr: float
    n: int
    # Feature range seen during calibration; values far outside it are not trusted.
    lo: float = -math.inf
    hi: float = math.inf

    def accepts(self, x: float, margin: float) -> bool:
        pad = margin * (self.hi - self.lo) if math.isfinite(self.hi - self.lo) else 0.0
        return self.lo - pad <= x <= self.hi + pad

    def to_dict(self) -> dict:
        return {"feature": self.name, "slope": round(self.slope, 2),
                "intercept": round(self.intercept, 2), "corr": round(self.corr, 3), "n": self.n,
                "range": [round(self.lo, 3), round(self.hi, 3)]}


def fit_feature(name: str, pairs: Sequence[tuple[float, float]]) -> FeatureFit | None:
    if len(pairs) < 3:
        return None
    ys = [p[0] for p in pairs]
    xs = [p[1] for p in pairs]
    sx, sy = statistics.pstdev(xs), statistics.pstdev(ys)
    if sx == 0 or sy == 0:
        return None
    r = statistics.correlation(xs, ys)
    slope = math.copysign(sy / sx, r)
    return FeatureFit(name, slope, statistics.fmean(ys) - slope * statistics.fmean(xs), r,
                      len(pairs), min(xs), max(xs))


def configured_sign(cfg: Config) -> bool | None:
    """True/False if the sign is forced in config, None for "auto"."""
    v = cfg.conversation.yaw_positive_is_image_right
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.lower() == "auto":
        return None
    raise ValueError(f"conversation.yaw_positive_is_image_right must be auto/true/false, got {v!r}")


@dataclass
class HeadModel:
    """Per-session head-direction calibration."""

    fits: list[FeatureFit]  # usable pose measurements, best first
    pos_is_right: bool  # positive yaw == head turned toward image-right
    sign_source: str  # "config" | "auto" | "auto_fallback"
    sign_agreement: float | None = None
    # Allowed extrapolation beyond each fit's calibration range, as a fraction of it.
    range_margin: float = 0.5

    def pose_yaw(self, person: Person, min_conf: float) -> float | None:
        """Estimated face-yaw (degrees, same scale as MediaPipe) from pose keypoints."""
        if not self.fits:
            return None
        feats = pose_head_features(person, min_conf)
        for fit in self.fits:
            if fit.name in feats and fit.accepts(feats[fit.name], self.range_margin):
                return fit.intercept + fit.slope * feats[fit.name]
        return None

    def image_right_deg(self, yaw: float) -> float:
        """Convert an absolute yaw to degrees turned toward image-right."""
        return yaw if self.pos_is_right else -yaw

    def pose_image_right_deg(self, person: Person, min_conf: float) -> float | None:
        """Degrees an arbitrary person's head is turned toward image-right, relative to
        facing the camera. Uses slopes only: intercepts encode the main user's seat."""
        if not self.fits:
            return None
        feats = pose_head_features(person, min_conf)
        for fit in self.fits:
            if fit.name in feats and fit.accepts(feats[fit.name], self.range_margin):
                return self.image_right_deg(fit.slope * feats[fit.name])
        return None

    def to_dict(self) -> dict:
        return {
            "yaw_positive_is_image_right": self.pos_is_right,
            "sign_source": self.sign_source,
            "sign_agreement": None if self.sign_agreement is None else round(self.sign_agreement, 3),
            "pose_fits": [f.to_dict() for f in self.fits],
        }


def fit_head_model(
    pairs: Sequence[tuple[float, dict[str, float]]], cfg: Config
) -> tuple[HeadModel, list[str]]:
    """Fit pose->yaw mappings from (face yaw, pose features) pairs and, when the sign is
    "auto", infer it: the features are positive for image-right turns, so a positive
    correlation means positive yaw is image-right."""
    cc = cfg.conversation
    warnings: list[str] = []
    fits = []
    for name in POSE_FEATURES:
        fit = fit_feature(name, [(y, f[name]) for y, f in pairs if name in f])
        if fit and fit.n >= cc.pose_fit_min_samples and abs(fit.corr) >= cc.pose_fit_min_corr:
            fits.append(fit)
    fits.sort(key=lambda f: abs(f.corr), reverse=True)
    if not fits:
        warnings.append("no pose measurement tracks face yaw in this session; "
                        "head direction only available when the face is found")

    m = cc.pose_range_margin
    forced = configured_sign(cfg)
    if forced is not None:
        return HeadModel(fits, forced, "config", range_margin=m), warnings

    weights = {True: 0.0, False: 0.0}
    for f in fits:
        weights[f.corr > 0] += f.n * abs(f.corr)
    total = weights[True] + weights[False]
    if total == 0:
        warnings.append("couldn't determine yaw sign automatically; assuming positive = image-right")
        return HeadModel(fits, True, "auto_fallback", range_margin=m), warnings
    pos_is_right = weights[True] >= weights[False]
    agreement = weights[pos_is_right] / total
    if agreement < cc.sign_min_agreement:
        warnings.append(f"yaw sign unclear (pose measurements agree {agreement:.0%}); "
                        "assuming positive = image-right")
        return HeadModel(fits, True, "auto_fallback", agreement, m), warnings
    # Drop fits whose sign contradicts the majority: they'd turn heads the wrong way.
    fits = [f for f in fits if (f.corr > 0) == pos_is_right]
    return HeadModel(fits, pos_is_right, "auto", agreement, m), warnings


def find_work_directions(
    yaws: Sequence[float], halfwidth: float, min_share: float, separation: float
) -> list[float]:
    """Directions the user faces for a large share of the session. The first is the
    primary (most common) direction and is always returned when there are samples;
    others need ``min_share`` of all samples. Each found direction removes samples
    within ``separation`` degrees so one wide peak isn't counted twice."""
    remaining = sorted(yaws)
    n = len(remaining)
    dirs: list[float] = []
    while remaining:
        # Densest window; ties (flat distributions) go to the one nearest the median.
        med = statistics.median(remaining)
        best_lo, best_hi, best_dist = 0, 0, math.inf
        for y in remaining:
            lo = bisect.bisect_left(remaining, y - halfwidth)
            hi = bisect.bisect_right(remaining, y + halfwidth)
            dist = abs(y - med)
            if hi - lo > best_hi - best_lo or (hi - lo == best_hi - best_lo and dist < best_dist):
                best_lo, best_hi, best_dist = lo, hi, dist
        if dirs and best_hi - best_lo < min_share * n:
            break
        center = statistics.median(remaining[best_lo:best_hi])
        dirs.append(center)
        remaining = [y for y in remaining if abs(y - center) > separation]
    return dirs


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
    yaw_dev: float | None,
    main: Person | None,
    others: Sequence[Person],
    cfg: Config,
    pos_is_right: bool | None = None,
) -> bool:
    return bool(turned_targets(yaw_dev, main, others, cfg, pos_is_right))


def turned_targets(
    yaw_dev: float | None,
    main: Person | None,
    others: Sequence[Person],
    cfg: Config,
    pos_is_right: bool | None = None,
) -> list[Person]:
    """Other people on the side the main user's head is turned toward (past the turn angle)."""
    cc = cfg.conversation
    if yaw_dev is None or main is None or not others or abs(yaw_dev) <= cc.turn_angle_deg:
        return []
    if pos_is_right is None:
        pos_is_right = configured_sign(cfg) is not False
    turn_dir = 1 if yaw_dev > 0 else -1  # +1 = turned toward image-right
    if not pos_is_right:
        turn_dir = -turn_dir
    mx = main.box.center[0]
    return [o for o in others if (1 if o.box.center[0] > mx else -1) == turn_dir]


def other_face(det: FrameDetections, person: Person, exclude: Face | None) -> Face | None:
    inside = [
        f for f in det.faces
        if f is not exclude and person.box.contains_point(*f.box.center)
    ]
    return max(inside, key=lambda f: f.box.area, default=None)


def facing_main_user(
    det: FrameDetections, other: Person, main: Person, main_face: Face | None,
    head: HeadModel, cfg: Config,
) -> bool | None:
    """Is ``other`` turned toward the main user's side of the image? None = unknown
    (no face and no usable pose measurement, e.g. back to the camera)."""
    cc = cfg.conversation
    face = other_face(det, other, main_face)
    if face is not None and face.yaw is not None:
        right_deg = head.image_right_deg(face.yaw)
    else:
        right_deg = head.pose_image_right_deg(other, cc.pose_kpt_conf)
    if right_deg is None:
        return None
    toward_main = 1 if main.box.center[0] > other.box.center[0] else -1
    return right_deg * toward_main >= cc.other_facing_angle_deg


def _combine_facing(values: Sequence[bool | None]) -> bool | None:
    if any(v is True for v in values):
        return True
    if any(v is False for v in values):
        return False
    return None


# --------------------------------------------------------------------------- driver


@dataclass
class SignalsResult:
    frames: list[FrameSignals]
    baseline_yaw: float | None
    warnings: list[str] = field(default_factory=list)
    head: HeadModel | None = None
    work_directions: list[float] = field(default_factory=list)

    def diagnostics(self) -> dict:
        n = len(self.frames)
        src = [f.yaw_source for f in self.frames]
        return {
            **(self.head.to_dict() if self.head else {}),
            "work_directions_deg": [round(d, 1) for d in self.work_directions],
            "yaw_from_face_frames": src.count("face"),
            "yaw_from_pose_frames": src.count("pose"),
            "yaw_unknown_frames": n - src.count("face") - src.count("pose"),
        }


def default_head_model(cfg: Config) -> HeadModel:
    forced = configured_sign(cfg)
    return HeadModel([], forced if forced is not None else True,
                     "config" if forced is not None else "auto_fallback")


def compute_frame_signals(
    det: FrameDetections,
    main: Person | None,
    baseline: float | None,
    cfg: Config,
    head: HeadModel | None = None,
    work_dirs: Sequence[float] | None = None,
) -> FrameSignals:
    cc = cfg.conversation
    head = head or default_head_model(cfg)
    if work_dirs is None:
        work_dirs = [baseline] if baseline is not None else []
    others = second_persons(det, main, cfg)
    face = assign_main_face(det, main, others)
    sig = FrameSignals(idx=det.idx, state=State.WORKING, confidence=1.0, main_user=main,
                       main_face=face, second_person_count=len(others))

    if face is not None and face.yaw is not None:
        sig.yaw, sig.yaw_source = face.yaw, "face"
    elif main is not None and (py := head.pose_yaw(main, cc.pose_kpt_conf)) is not None:
        sig.yaw, sig.yaw_source = py, "pose"
    if sig.yaw is not None and baseline is not None:
        sig.yaw_dev = sig.yaw - baseline
    if sig.yaw is not None and work_dirs:
        sig.work_dir_dev = min(abs(sig.yaw - d) for d in work_dirs)

    if main is not None:
        pc = best_phone(det, main, face, cfg)
        if pc is not None:
            sig.phone_box = pc.box
            sig.phone_size_ratio = pc.size_ratio
            sig.phone_size_basis = pc.size_basis
            sig.phone_hand_dist = pc.hand_dist
            sig.phone_face_dist = pc.face_dist
            sig.phone_held = pc.held

    targets = turned_targets(sig.yaw_dev, main, others, cfg, head.pos_is_right)
    sig.turned_toward = bool(targets)
    if main is not None and others:
        sig.other_gap = min(main.box.distance_to_box(o.box) for o in others) / max(1.0, main.box.height)
        sig.other_facing = _combine_facing(
            [facing_main_user(det, o, main, face, head, cfg) for o in (targets or others)]
        )
    sig.turned_away = (
        sig.work_dir_dev is not None
        and sig.work_dir_dev > cc.away_angle_deg
        and not sig.turned_toward
    )
    pose_factor = cc.pose_yaw_conf_factor if sig.yaw_source == "pose" else 1.0

    # Priority order.
    if main is None and face is None:
        sig.state = State.ABSENT
        max_person = max((p.box.conf for p in det.persons), default=0.0)
        sig.confidence = 1.0 - max_person
    elif sig.phone_held:
        sig.state = State.ON_PHONE
        sig.confidence = sig.phone_box.conf if sig.phone_box else 0.5
    elif sig.turned_toward and (sig.other_facing is True or not cc.require_mutual):
        sig.state = State.POSSIBLE_CONVERSATION
        mutual = {True: 1.0, None: cc.mutual_unknown_factor, False: cc.mutual_away_factor}
        sig.confidence = max(o.box.conf for o in targets) * mutual[sig.other_facing] * pose_factor
    elif sig.turned_away:
        sig.state = State.TURNED_AWAY
        # Grows from 0.5 at the threshold to 1.0 at twice the threshold.
        over = min(1.0, sig.work_dir_dev / (2 * cc.away_angle_deg))
        sig.confidence = over * pose_factor
    elif others:
        sig.state = State.OTHER_PERSON_PRESENT
        sig.confidence = max(o.box.conf for o in others)
    return sig


def compute_signals(dets: Sequence[FrameDetections], cfg: Config) -> SignalsResult:
    cc = cfg.conversation
    mu = select_main_user(dets, cfg)
    warnings = list(mu.warnings)
    mains = [
        det.persons[pi] if pi is not None else None for det, pi in zip(dets, mu.person_idx)
    ]
    faces = [
        assign_main_face(det, m, second_persons(det, m, cfg)) for det, m in zip(dets, mains)
    ]
    n_face_yaws = sum(1 for f in faces if f is not None and f.yaw is not None)
    if n_face_yaws < cc.min_faces_for_baseline:
        warnings.append("too few faces for a baseline yaw; head-turn logic disabled")
        head = default_head_model(cfg)
        frames = [compute_frame_signals(det, m, None, cfg, head, []) for det, m in zip(dets, mains)]
        return SignalsResult(frames, None, warnings, head, [])

    # 1. Calibrate: pose measurements vs face yaw on frames that have both.
    pairs = [
        (f.yaw, pose_head_features(m, cc.pose_kpt_conf))
        for f, m in zip(faces, mains)
        if f is not None and f.yaw is not None and m is not None
    ]
    head, head_warnings = fit_head_model(pairs, cfg)
    warnings += head_warnings

    # 2. Work directions (and the baseline = primary one) from every frame's head yaw.
    yaws = []
    for f, m in zip(faces, mains):
        if f is not None and f.yaw is not None:
            yaws.append(f.yaw)
        elif m is not None and (py := head.pose_yaw(m, cc.pose_kpt_conf)) is not None:
            yaws.append(py)
    work = find_work_directions(
        yaws, cc.work_direction_halfwidth_deg, cc.work_direction_min_share, cc.away_angle_deg
    )
    base = work[0]
    if len(work) > 1:
        warnings.append(
            f"{len(work) - 1} secondary work direction(s) at "
            + ", ".join(f"{d - base:+.0f}°" for d in work[1:])
            + " from the main one (e.g. a second screen); not counted as turned away"
        )

    frames = [compute_frame_signals(det, m, base, cfg, head, work) for det, m in zip(dets, mains)]
    return SignalsResult(frames, base, warnings, head, work)
