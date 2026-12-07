"""Signal logic tests on hand-made detections (no models)."""

import pytest

from focus_analyzer.config import Config
from focus_analyzer.schema import Box, Face, FrameDetections, Person, State
from focus_analyzer.signals import (
    HeadModel,
    FeatureFit,
    check_phone,
    compute_frame_signals,
    compute_signals,
    find_work_directions,
    fit_head_model,
    is_turned_toward,
    pose_head_features,
    select_main_user,
)

W_, H_ = 1920, 1080


def kpts(left_wrist=None, right_wrist=None):
    k = [(0.0, 0.0, 0.0)] * 17
    if left_wrist:
        k[9] = (*left_wrist, 0.9)
    if right_wrist:
        k[10] = (*right_wrist, 0.9)
    return tuple(k)


# Main user sits center-left: box 700-1200 x 200-1080, face ~ 120x150 at top.
USER = Person(Box(700, 200, 1200, 1080, 0.9), kpts((800, 800), (1100, 800)))
FACE = Face(Box(890, 250, 1010, 400, 0.9), yaw=5.0)
ROOMMATE_RIGHT = Person(Box(1500, 150, 1850, 1080, 0.85))
ROOMMATE_LEFT = Person(Box(50, 150, 400, 1080, 0.85))


def frame(idx=0, persons=(), phones=(), faces=(), laptops=()):
    return FrameDetections(idx, W_, H_, list(persons), list(phones), list(laptops), list(faces))


@pytest.fixture
def cfg():
    return Config()


# --------------------------------------------------------------- phone vs tablet


def test_phone_in_hand_is_held(cfg):
    phone = Box(780, 760, 840, 870, 0.7)  # ~60x110, at left wrist
    pc = check_phone(phone, USER, FACE, cfg)
    assert pc.size_basis == "face"
    assert pc.size_ok and pc.held
    assert pc.hand_dist == 0


def test_tablet_too_big_not_held(cfg):
    tablet = Box(750, 650, 1150, 950, 0.6)  # 400x300 -> ~6.7x face area
    pc = check_phone(tablet, USER, FACE, cfg)
    assert not pc.size_ok
    assert not pc.held
    assert pc.size_ratio > cfg.phone.max_area_ratio_face


def test_phone_on_desk_far_from_hands_not_held(cfg):
    phone = Box(1150, 1000, 1200, 1060, 0.7)  # in user's box but far from both wrists
    pc = check_phone(phone, USER, FACE, cfg)
    assert pc.size_ok
    assert pc.hand_dist > cfg.phone.max_hand_dist
    assert not pc.held


def test_phone_at_ear_is_held(cfg):
    phone = Box(1015, 300, 1060, 390, 0.6)  # right next to face
    no_wrists = Person(USER.box, kpts())
    pc = check_phone(phone, no_wrists, FACE, cfg)
    assert pc.face_dist is not None and pc.face_dist <= cfg.phone.max_face_dist
    assert pc.held


def test_size_falls_back_to_person_box_without_face(cfg):
    phone = Box(780, 760, 840, 870, 0.7)
    pc = check_phone(phone, USER, None, cfg)
    assert pc.size_basis == "person"
    assert pc.held


def test_no_wrists_overlap_fallback(cfg):
    no_kpts = Person(USER.box, None)
    phone = Box(780, 760, 840, 870, 0.7)
    assert check_phone(phone, no_kpts, None, cfg).held
    cfg.phone.held_if_overlap_without_wrists = False
    assert not check_phone(phone, no_kpts, None, cfg).held


def test_low_conf_phone_ignored(cfg):
    phone = Box(780, 760, 840, 870, 0.1)
    sig = compute_frame_signals(frame(persons=[USER], phones=[phone], faces=[FACE]), USER, 5.0, cfg)
    assert sig.state is State.WORKING


# --------------------------------------------------------------- priority order


def test_absent_requires_no_person_and_no_face(cfg):
    sig = compute_frame_signals(frame(), None, None, cfg)
    assert sig.state is State.ABSENT


def test_face_without_person_box_is_not_absent(cfg):
    sig = compute_frame_signals(frame(faces=[FACE]), None, None, cfg)
    assert sig.state is State.WORKING


def test_phone_beats_conversation(cfg):
    phone = Box(780, 760, 840, 870, 0.7)
    face = Face(FACE.box, yaw=60)
    det = frame(persons=[USER, ROOMMATE_RIGHT], phones=[phone], faces=[face])
    assert compute_frame_signals(det, USER, 5.0, cfg).state is State.ON_PHONE


def test_absent_beats_everything(cfg):
    det = frame(persons=[ROOMMATE_RIGHT], phones=[Box(1600, 500, 1650, 600, 0.8)])
    sig = compute_frame_signals(det, None, None, cfg)
    # Roommate present but main user gone; roommate's face would be inside their box.
    assert sig.state is State.ABSENT


# --------------------------------------------------------------- conversation


def test_turned_toward_person_is_conversation(cfg):
    face = Face(FACE.box, yaw=40)  # +35 from baseline 5 -> image-right
    det = frame(persons=[USER, ROOMMATE_RIGHT], faces=[face])
    sig = compute_frame_signals(det, USER, 5.0, cfg)
    assert sig.yaw_dev == pytest.approx(35)
    assert sig.turned_toward
    assert sig.state is State.POSSIBLE_CONVERSATION


def test_turned_away_from_other_person_is_turned_away(cfg):
    face = Face(FACE.box, yaw=-40)  # -45 from baseline: away from the roommate, past 35
    det = frame(persons=[USER, ROOMMATE_RIGHT], faces=[face])
    sig = compute_frame_signals(det, USER, 5.0, cfg)
    assert not sig.turned_toward
    assert sig.state is State.TURNED_AWAY


def test_moderate_turn_away_from_person_is_only_other_present(cfg):
    face = Face(FACE.box, yaw=-25)  # -30: past the conversation angle, short of away angle
    det = frame(persons=[USER, ROOMMATE_RIGHT], faces=[face])
    assert compute_frame_signals(det, USER, 5.0, cfg).state is State.OTHER_PERSON_PRESENT


def test_small_turn_is_only_other_present(cfg):
    face = Face(FACE.box, yaw=20)  # +15 < 25
    det = frame(persons=[USER, ROOMMATE_RIGHT], faces=[face])
    assert compute_frame_signals(det, USER, 5.0, cfg).state is State.OTHER_PERSON_PRESENT


def test_no_face_means_no_turn_logic(cfg):
    det = frame(persons=[USER, ROOMMATE_RIGHT])
    sig = compute_frame_signals(det, USER, 5.0, cfg)
    assert sig.yaw is None and sig.state is State.OTHER_PERSON_PRESENT


def test_sign_convention_flag(cfg):
    cfg.conversation.yaw_positive_is_image_right = False
    assert is_turned_toward(35, USER, [ROOMMATE_LEFT], cfg)
    assert not is_turned_toward(35, USER, [ROOMMATE_RIGHT], cfg)


def test_tiny_background_person_ignored(cfg):
    far = Person(Box(1700, 400, 1750, 520, 0.8))  # 120px tall vs main 880
    det = frame(persons=[USER, far], faces=[FACE])
    assert compute_frame_signals(det, USER, 5.0, cfg).state is State.WORKING


def test_duplicate_box_of_main_user_ignored(cfg):
    dup = Person(Box(705, 205, 1195, 1075, 0.5))
    det = frame(persons=[USER, dup], faces=[FACE])
    assert compute_frame_signals(det, USER, 5.0, cfg).state is State.WORKING


# --------------------------------------------------------------- main user / session


def test_main_user_is_largest_persistent(cfg):
    dets = []
    for i in range(20):
        persons = [USER]
        if 5 <= i < 8:  # roommate walks by briefly, larger box
            persons.append(Person(Box(1300, 0, 1900, 1080, 0.9)))
        dets.append(frame(i, persons=persons))
    res = select_main_user(dets, cfg)
    assert all(pi == 0 for pi in res.person_idx)
    assert res.warnings == []


def test_main_user_missing_frames(cfg):
    dets = [frame(i, persons=[USER] if i < 5 else []) for i in range(10)]
    res = select_main_user(dets, cfg)
    assert res.person_idx == [0] * 5 + [None] * 5


def test_ambiguous_main_user_warns(cfg):
    a = Person(Box(100, 200, 600, 1080, 0.9))
    b = Person(Box(1300, 200, 1800, 1080, 0.9))
    dets = [frame(i, persons=[a, b]) for i in range(10)]
    assert select_main_user(dets, cfg).warnings


def test_compute_signals_end_to_end(cfg):
    dets = []
    for i in range(30):
        if 10 <= i < 15:
            dets.append(frame(i))  # absent
        elif 20 <= i < 25:
            dets.append(
                frame(i, persons=[USER, ROOMMATE_RIGHT], faces=[Face(FACE.box, yaw=45)])
            )
        else:
            dets.append(frame(i, persons=[USER], faces=[Face(FACE.box, yaw=5 + (i % 3))]))
    res = compute_signals(dets, cfg)
    states = [f.state for f in res.frames]
    assert res.baseline_yaw is not None and 5 <= res.baseline_yaw <= 7
    assert states[10:15] == [State.ABSENT] * 5
    assert states[20:25] == [State.POSSIBLE_CONVERSATION] * 5
    assert states[:10] == [State.WORKING] * 10


def test_baseline_needs_enough_faces(cfg):
    dets = [frame(i, persons=[USER]) for i in range(10)]
    res = compute_signals(dets, cfg)
    assert res.baseline_yaw is None
    assert any("baseline" in w for w in res.warnings)


# --------------------------------------------------------------- head direction from pose


def head_kpts(turn, wrists=((800, 800), (1100, 800))):
    """USER keypoints with the nose shifted by ``turn`` (eye half-widths) toward image-right."""
    k = list(kpts(*wrists))
    k[0] = (950 + 30 * turn, 330, 0.9)  # nose
    k[1] = (920, 310, 0.9)  # left eye
    k[2] = (980, 310, 0.9)  # right eye
    k[3] = (900, 320, 0.9)  # left ear
    k[4] = (1000, 320, 0.9)  # right ear
    k[5] = (820, 500, 0.9)  # left shoulder
    k[6] = (1080, 500, 0.9)  # right shoulder
    return tuple(k)


def user(turn):
    return Person(USER.box, head_kpts(turn))


def test_pose_features_positive_for_image_right_turn():
    f = pose_head_features(user(0.5), 0.5)
    assert f["eye"] == pytest.approx(0.5)
    assert f["ear"] > 0 and f["shoulder"] > 0
    assert all(v < 0 for v in pose_head_features(user(-0.5), 0.5).values())


def test_pose_features_need_nose():
    k = list(head_kpts(0.5))
    k[0] = (0.0, 0.0, 0.0)
    assert pose_head_features(Person(USER.box, tuple(k)), 0.5) == {}


def _pairs(slope, n=40):
    return [(5 + slope * t, {"eye": t}) for t in [((i % 9) - 4) / 8 for i in range(n)]]


def test_fit_auto_sign_positive(cfg):
    head, warnings = fit_head_model(_pairs(40), cfg)
    assert head.pos_is_right and head.sign_source == "auto"
    assert head.fits[0].name == "eye"
    assert head.fits[0].slope == pytest.approx(40)
    assert head.pose_yaw(user(0.5), 0.5) == pytest.approx(25)
    assert warnings == []


def test_fit_auto_sign_negative_mirrored_camera(cfg):
    head, _ = fit_head_model(_pairs(-40), cfg)
    assert head.pos_is_right is False
    # Pose yaw stays in face-yaw units, whatever the sign.
    assert head.pose_yaw(user(0.5), 0.5) == pytest.approx(5 - 20)


def test_fit_forced_sign(cfg):
    cfg.conversation.yaw_positive_is_image_right = False
    head, _ = fit_head_model(_pairs(40), cfg)
    assert head.pos_is_right is False and head.sign_source == "config"


def test_fit_rejects_uncorrelated_feature(cfg):
    pairs = [(5 + (i % 2) * 30, {"eye": (i // 2 % 2) - 0.5}) for i in range(40)]
    head, warnings = fit_head_model(pairs, cfg)
    assert head.fits == []
    assert head.sign_source == "auto_fallback" and head.pos_is_right
    assert any("no pose measurement" in w for w in warnings)


def test_fit_needs_enough_samples(cfg):
    head, _ = fit_head_model(_pairs(40, n=10), cfg)
    assert head.fits == []


def test_bad_sign_value_rejected(cfg):
    cfg.conversation.yaw_positive_is_image_right = "sideways"
    with pytest.raises(ValueError):
        fit_head_model(_pairs(40), cfg)


EYE_MODEL = HeadModel([FeatureFit("eye", 40.0, 5.0, 0.9, 50)], True, "auto", 1.0)


def test_pose_yaw_used_when_face_missing(cfg):
    det = frame(persons=[user(1.0), ROOMMATE_RIGHT])  # no face; nose turned image-right
    sig = compute_frame_signals(det, user(1.0), 5.0, cfg, EYE_MODEL)
    assert sig.yaw_source == "pose"
    assert sig.yaw_dev == pytest.approx(40)
    assert sig.state is State.POSSIBLE_CONVERSATION
    # pose factor 0.8 x unknown-mutual factor 0.85 x roommate conf 0.85
    assert sig.confidence == pytest.approx(0.85 * 0.85 * 0.8)


def test_face_yaw_preferred_over_pose(cfg):
    det = frame(persons=[user(1.0)], faces=[FACE])
    sig = compute_frame_signals(det, user(1.0), 5.0, cfg, EYE_MODEL)
    assert sig.yaw_source == "face" and sig.yaw == 5.0


# --------------------------------------------------------------- is the other person facing back


def roommate_face(yaw):
    return Face(Box(1620, 200, 1730, 340, 0.9), yaw=yaw)


def test_other_facing_back_boosts_confidence(cfg):
    det = frame(persons=[USER, ROOMMATE_RIGHT], faces=[Face(FACE.box, yaw=40), roommate_face(-30)])
    sig = compute_frame_signals(det, USER, 5.0, cfg)
    assert sig.other_facing is True
    assert sig.state is State.POSSIBLE_CONVERSATION
    assert sig.confidence == pytest.approx(0.85)


def test_other_facing_away_lowers_confidence(cfg):
    det = frame(persons=[USER, ROOMMATE_RIGHT], faces=[Face(FACE.box, yaw=40), roommate_face(30)])
    sig = compute_frame_signals(det, USER, 5.0, cfg)
    assert sig.other_facing is False
    assert sig.state is State.POSSIBLE_CONVERSATION
    assert sig.confidence == pytest.approx(0.85 * 0.7)


def test_other_facing_from_pose(cfg):
    # Roommate's nose shifted toward image-left (toward the user), no face found.
    k = list(head_kpts(0))
    shift = 800
    k = [(x + shift, y, c) for x, y, c in k]
    k[0] = (950 + shift - 30, 330, 0.9)
    roommate = Person(Box(1500, 150, 1850, 1080, 0.85), tuple(k))
    det = frame(persons=[USER, roommate], faces=[Face(FACE.box, yaw=40)])
    sig = compute_frame_signals(det, USER, 5.0, cfg, EYE_MODEL)
    assert sig.other_facing is True


def test_require_mutual(cfg):
    cfg.conversation.require_mutual = True
    det = frame(persons=[USER, ROOMMATE_RIGHT], faces=[Face(FACE.box, yaw=40)])
    assert compute_frame_signals(det, USER, 5.0, cfg).state is State.OTHER_PERSON_PRESENT
    det = frame(persons=[USER, ROOMMATE_RIGHT], faces=[Face(FACE.box, yaw=40), roommate_face(-30)])
    assert compute_frame_signals(det, USER, 5.0, cfg).state is State.POSSIBLE_CONVERSATION


def test_other_gap_logged(cfg):
    det = frame(persons=[USER, ROOMMATE_RIGHT], faces=[FACE])
    sig = compute_frame_signals(det, USER, 5.0, cfg)
    assert sig.other_gap == pytest.approx(300 / 880)


# --------------------------------------------------------------- turned away / work directions


def test_turned_away_alone(cfg):
    det = frame(persons=[USER], faces=[Face(FACE.box, yaw=50)])  # +45, nobody there
    sig = compute_frame_signals(det, USER, 5.0, cfg)
    assert sig.turned_away and sig.state is State.TURNED_AWAY
    assert sig.confidence == pytest.approx(45 / 70)


def test_small_turn_alone_is_working(cfg):
    det = frame(persons=[USER], faces=[Face(FACE.box, yaw=35)])  # +30 < 35
    assert compute_frame_signals(det, USER, 5.0, cfg).state is State.WORKING


def test_secondary_work_direction_not_turned_away(cfg):
    det = frame(persons=[USER], faces=[Face(FACE.box, yaw=55)])
    sig = compute_frame_signals(det, USER, 5.0, cfg, work_dirs=[5.0, 55.0])
    assert sig.work_dir_dev == 0
    assert sig.state is State.WORKING


def test_phone_beats_turned_away(cfg):
    phone = Box(780, 760, 840, 870, 0.7)
    det = frame(persons=[USER], phones=[phone], faces=[Face(FACE.box, yaw=60)])
    assert compute_frame_signals(det, USER, 5.0, cfg).state is State.ON_PHONE


def test_find_work_directions_single_mode():
    yaws = [5 + (i % 7) - 3 for i in range(100)] + [60, 61]
    assert find_work_directions(yaws, 10, 0.15, 35) == [pytest.approx(5, abs=1)]


def test_find_work_directions_second_monitor():
    yaws = [5 + (i % 5) - 2 for i in range(70)] + [55 + (i % 5) - 2 for i in range(30)]
    dirs = find_work_directions(yaws, 10, 0.15, 35)
    assert dirs == [pytest.approx(5, abs=1), pytest.approx(55, abs=1)]


def test_find_work_directions_empty():
    assert find_work_directions([], 10, 0.15, 35) == []


def test_compute_signals_pose_fallback_end_to_end(cfg):
    dets = []
    for i in range(28):  # calibration: face + pose agree, natural head motion
        t = ((i % 7) - 3) / 5  # 4 full cycles -> symmetric around yaw 5
        dets.append(frame(i, persons=[user(t)], faces=[Face(FACE.box, yaw=5 + 40 * t)]))
    for i in range(28, 32):  # face lost while turned hard toward the roommate
        dets.append(frame(i, persons=[user(1.0), ROOMMATE_RIGHT]))
    res = compute_signals(dets, cfg)
    assert res.head.sign_source == "auto" and res.head.pos_is_right
    assert res.baseline_yaw == pytest.approx(5, abs=3)
    assert len(res.work_directions) == 1
    assert [f.yaw_source for f in res.frames[28:]] == ["pose"] * 4
    assert [f.state for f in res.frames[28:]] == [State.POSSIBLE_CONVERSATION] * 4
    d = res.diagnostics()
    assert d["yaw_from_pose_frames"] == 4 and d["pose_fits"]


def test_pose_features_skip_sideways_person():
    # Camera rotated 90°: shoulders stacked vertically.
    k = list(head_kpts(0.5))
    k[5] = (900, 300, 0.9)
    k[6] = (920, 600, 0.9)
    assert pose_head_features(Person(USER.box, tuple(k)), 0.5) == {}


def test_pose_yaw_rejects_values_far_outside_calibration(cfg):
    fit = FeatureFit("eye", 40.0, 5.0, 0.9, 50, lo=-0.5, hi=0.5)
    head = HeadModel([fit], True, "auto", 1.0)
    assert head.pose_yaw(user(0.9), 0.5) == pytest.approx(41)  # inside range + 50% margin
    assert head.pose_yaw(user(3.0), 0.5) is None
