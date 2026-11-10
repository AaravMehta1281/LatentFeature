"""End-to-end pipeline on a tiny synthetic video with a fake detector (no models)."""

import json

import cv2
import numpy as np
import pytest

from focus_analyzer.config import Config, TimingConfig
from focus_analyzer.detectors import det_from_json, det_to_json, load_cache, yaw_pitch_from_matrix
from focus_analyzer.pipeline import analyze
from focus_analyzer.schema import Box, Face, FrameDetections, Person
from focus_analyzer.video_io import find_duplicates, scan_video

W, H = 320, 240
USER = Person(Box(100, 40, 220, 240, 0.9), tuple([(0.0, 0.0, 0.0)] * 17))
FACE = Face(Box(140, 50, 180, 100, 1.0), yaw=3.0, pitch=0.0)


def make_video(path, n, fps=30.0, dup_every=None):
    """Each frame has a unique brightness pattern so frames are distinct;
    the absent stretch (frames 20-39) is encoded in the red channel."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    rng = np.random.default_rng(0)
    for i in range(n):
        img = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
        img[:, :, 2] = 255 if 20 <= i < 40 else 0
        vw.write(img)
        if dup_every and i % dup_every == 0:
            vw.write(img)
    vw.release()


class FakeDetector:
    """Reads the 'absent' flag back out of the frame's red channel."""

    name = "fake"

    def __init__(self):
        self.calls = 0

    def detect(self, frame, idx):
        self.calls += 1
        absent = frame[:, :, 2].mean() > 128
        persons = [] if absent else [USER]
        faces = [] if absent else [FACE]
        return FrameDetections(idx, frame.shape[1], frame.shape[0], persons, [], [], faces)


def test_find_duplicates():
    assert find_duplicates([5.0, 0.1, 3.0, 0.0], 0.5) == [2, 4]


def test_scan_counts_frames(tmp_path):
    v = tmp_path / "v.mp4"
    make_video(v, 60)
    info = scan_video(v, TimingConfig())
    assert info.decoded_frames == 60
    assert info.frame_count == 60
    assert not info.deduplicated


def test_scan_removes_reencode_duplicates(tmp_path):
    v = tmp_path / "v.mp4"
    make_video(v, 60, fps=60.0, dup_every=1)  # every frame doubled, fps 60
    info = scan_video(v, TimingConfig(duplicate_diff_threshold=2.0))
    assert info.decoded_frames == 120
    assert info.deduplicated
    assert info.frame_count == 60
    assert any("fps" in w for w in info.warnings)


def test_cache_roundtrip():
    d = FrameDetections(3, W, H, [USER], [Box(1, 2, 3, 4, 0.5)], [], [FACE])
    back = det_from_json(json.loads(json.dumps(det_to_json(d))))
    assert back == d


def test_yaw_from_matrix():
    t = np.radians(30)
    m = np.eye(4)
    m[:3, :3] = [[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]]
    yaw, pitch = yaw_pitch_from_matrix(m)
    assert yaw == pytest.approx(30)
    assert pitch == pytest.approx(0, abs=1e-6)


def test_analyze_end_to_end(tmp_path):
    v = tmp_path / "session.mp4"
    make_video(v, 100)
    cfg = Config()
    det = FakeDetector()
    out = tmp_path / "out" / "result.json"
    dbg = tmp_path / "dbg"
    # 100 frames at 0.5s (inferred short); absent frames 20-39 = 10s < 30s min -> filtered.
    r = analyze(v, cfg, out_json=out, debug_dir=dbg, cache_dir=tmp_path / "cache", detector=det)
    assert r["interval_source"] == "inferred_short"
    assert r["frame_count"] == 100
    assert r["focus_percent"] == 100.0
    assert out.exists() and (dbg / "frames.csv").exists() and (dbg / "timeline.png").exists()
    assert len(list((dbg / "frames").glob("*.jpg"))) >= 20  # every flagged raw frame

    # Shorter min duration -> the absence becomes an event at 10s-20s real time.
    cfg.temporal.min_duration_s["absent"] = 5
    r2 = analyze(v, cfg, cache_dir=tmp_path / "cache", detector=det)
    assert det.calls == 100  # second run served from cache
    assert [(e["type"], e["start_s"], e["end_s"]) for e in r2["events"]] == [("absent", 10.0, 20.0)]
    assert r2["breakdown_percent"]["absent"] == 20.0
