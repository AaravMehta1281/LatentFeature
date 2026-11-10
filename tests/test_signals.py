"""Signal logic tests on hand-made detections (no models)."""

import pytest

from focus_analyzer.config import Config
from focus_analyzer.schema import Box, Face, FrameDetections, Person, State
from focus_analyzer.signals import (
    check_phone,
    compute_frame_signals,
    compute_signals,
    is_turned_toward,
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


def test_turned_away_is_only_other_present(cfg):
    face = Face(FACE.box, yaw=-40)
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
