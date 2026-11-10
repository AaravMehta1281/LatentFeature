"""Decoding, frame counting, metadata, and duplicate-frame detection.

Frames are decoded twice (once here to count/dedup using tiny thumbnails, once
by the detector), so full-resolution frames are never all held in memory.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .config import TimingConfig

log = logging.getLogger(__name__)

THUMB = 64


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    playback_fps: float | None
    decoded_frames: int
    # Source frame indices kept after dedup; analysis frame i == source frame keep[i].
    keep: list[int]
    duplicate_count: int
    deduplicated: bool
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def frame_count(self) -> int:
        return len(self.keep)


def open_capture(path: str | Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    # Apply rotation metadata (portrait iPhone videos are stored landscape + rotation flag).
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def iter_frames(path: str | Path, only: set[int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (source_index, BGR frame). With ``only``, frames not in it are grabbed
    but not decoded to full images (cheap skip)."""
    cap = open_capture(path)
    try:
        i = 0
        last = max(only) if only else None
        while True:
            if only is not None and i not in only:
                if last is not None and i > last:
                    break
                if not cap.grab():
                    break
                i += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
            i += 1
    finally:
        cap.release()


def probe_metadata(path: str | Path) -> dict:
    """Best-effort ffprobe: fps, rotation, creation date. Never raises."""
    if shutil.which("ffprobe") is None:
        return {"error": "ffprobe not found"}
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        data = json.loads(out)
    except (subprocess.SubprocessError, json.JSONDecodeError) as e:
        return {"error": f"ffprobe failed: {e}"}

    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    tags = {**data.get("format", {}).get("tags", {}), **video.get("tags", {})}
    rotation = None
    for sd in video.get("side_data_list", []):
        if "rotation" in sd:
            rotation = sd["rotation"]
    if rotation is None and "rotate" in tags:
        rotation = tags["rotate"]

    def _rate(s: str | None) -> float | None:
        if not s or s in ("0/0",):
            return None
        num, _, den = s.partition("/")
        try:
            return float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            return None

    return {
        "codec": video.get("codec_name"),
        "width": video.get("width"),
        "height": video.get("height"),
        "avg_frame_rate": _rate(video.get("avg_frame_rate")),
        "r_frame_rate": _rate(video.get("r_frame_rate")),
        "nb_frames_container": int(video["nb_frames"]) if str(video.get("nb_frames", "")).isdigit() else None,
        "duration_container_s": float(data.get("format", {}).get("duration", 0) or 0) or None,
        "rotation": rotation,
        "creation_date": tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time"),
        "apple_model": tags.get("com.apple.quicktime.model"),
        "apple_software": tags.get("com.apple.quicktime.software"),
    }


def _thumb(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.int16)


def find_duplicates(diffs: list[float], threshold: float) -> list[int]:
    """Indices i (>=1) whose diff from frame i-1 is below threshold."""
    return [i + 1 for i, d in enumerate(diffs) if d < threshold]


def scan_video(path: str | Path, cfg: TimingConfig) -> VideoInfo:
    """Decode every frame once: count frames, measure consecutive diffs, decide dedup."""
    meta = probe_metadata(path)
    if "error" in meta:
        log.warning("metadata: %s", meta["error"])
    else:
        log.info("metadata: %s", meta)

    cap = open_capture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or None
    cap.release()

    diffs: list[float] = []
    prev = None
    n = 0
    width = height = 0
    for _, frame in iter_frames(path):
        height, width = frame.shape[:2]
        t = _thumb(frame)
        if prev is not None:
            diffs.append(float(np.abs(t - prev).mean()))
        prev = t
        n += 1

    warnings: list[str] = []
    if n == 0:
        raise ValueError(f"No frames decoded from {path}")

    dups = find_duplicates(diffs, cfg.duplicate_diff_threshold)
    fps_off = fps is not None and abs(fps - cfg.expected_playback_fps) > cfg.playback_fps_tolerance
    # Only remove when BOTH the playback fps is off (a re-encode happened) and a large
    # share of frames are copies. A still desk scene can legitimately produce many
    # near-identical frames at 30 fps; those must never be dropped (it would corrupt timing).
    dedup = fps_off and len(dups) >= 0.2 * n
    if fps_off:
        warnings.append(f"playback fps {fps:.2f} is far from {cfg.expected_playback_fps:g}; video may have been re-encoded")
    if dups:
        warnings.append(
            f"{len(dups)} near-identical consecutive frames"
            + (" removed as re-encoding duplicates" if dedup else " (kept; likely a still scene)")
        )
    dup_set = set(dups) if dedup else set()
    keep = [i for i in range(n) if i not in dup_set]

    if (rot := meta.get("rotation")) not in (None, 0, "0") and width > 0:
        log.info("rotation metadata %s; decoded frames are %dx%d", rot, width, height)

    return VideoInfo(
        path=str(path), width=width, height=height, playback_fps=fps, decoded_frames=n,
        keep=keep, duplicate_count=len(dups), deduplicated=dedup, metadata=meta, warnings=warnings,
    )
