from pathlib import Path

import pytest

from focus_analyzer.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_defaults():
    cfg = load_config()
    assert cfg.temporal.min_duration_s["absent"] == 30
    assert cfg.temporal.other_person_counts_against_focus is False


def test_repo_config_yaml_matches_defaults():
    assert load_config(ROOT / "config.yaml").to_dict() == Config().to_dict()


def test_yaml_and_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("phone:\n  max_hand_dist: 0.2\ntemporal:\n  min_duration_s:\n    absent: 60\n")
    cfg = load_config(p, ["conversation.turn_angle_deg=30", "detection.device=mps"])
    assert cfg.phone.max_hand_dist == 0.2
    assert cfg.temporal.min_duration_s["absent"] == 60
    assert cfg.temporal.min_duration_s["on_phone"] == 10  # merged, not replaced
    assert cfg.conversation.turn_angle_deg == 30
    assert cfg.detection.device == "mps"


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        load_config(overrides=["phone.nope=1"])


def test_bad_override_format():
    with pytest.raises(ValueError):
        load_config(overrides=["phone.max_hand_dist"])
