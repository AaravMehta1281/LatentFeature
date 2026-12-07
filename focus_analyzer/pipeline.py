"""Connects the three passes: detect (cached) -> signals -> temporal -> reports."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .config import Config
from .detectors import Detector, ModelDetector, cache_key, load_cache, write_cache
from .report import build_result, write_debug_images, write_frame_csv, write_json, write_timeline
from .schema import FrameDetections
from .signals import compute_signals, second_persons
from .temporal import process_states
from .timing import resolve_interval
from .video_io import VideoInfo, iter_frames, scan_video

log = logging.getLogger(__name__)


def detector_name(cfg: Config) -> str:
    d = cfg.detection
    return f"{Path(d.pose_model).name}+{Path(d.detect_model).name}+{Path(d.face_model).name}"


def run_detection(
    video: Path, info: VideoInfo, cfg: Config, cache_dir: Path | None, detector: Detector | None = None
) -> list[FrameDetections]:
    name = detector.name if detector else detector_name(cfg)
    key = cache_key(video, name, cfg.detection, info.keep)
    cache_path = cache_dir / f"{video.stem}.{key}.detections.jsonl" if cache_dir else None
    if cache_path and (cached := load_cache(cache_path, key)) is not None:
        log.info("loaded cached detections from %s", cache_path)
        return cached

    detector = detector or ModelDetector(cfg.detection)
    index_of = {src: i for i, src in enumerate(info.keep)}
    dets: list[FrameDetections] = []
    t0 = time.time()
    for src, frame in iter_frames(video, only=set(info.keep)):
        dets.append(detector.detect(frame, index_of[src]))
        n = len(dets)
        if n % 50 == 0 or n == info.frame_count:
            rate = n / max(1e-6, time.time() - t0)
            log.info("detected %d/%d frames (%.1f fps)", n, info.frame_count, rate)
    if len(dets) != info.frame_count:
        raise RuntimeError(f"decoded {len(dets)} frames on second pass, expected {info.frame_count}")
    if cache_path:
        write_cache(cache_path, key, dets, {"video": str(video), "detector": name})
        log.info("cached detections to %s", cache_path)
    return dets


def analyze(
    video: str | Path,
    cfg: Config,
    *,
    session_minutes: float | None = None,
    interval_seconds: float | None = None,
    out_json: Path | None = None,
    debug_dir: Path | None = None,
    cache_dir: Path | None = Path(".focus_cache"),
    detector: Detector | None = None,
) -> dict:
    video = Path(video)
    info = scan_video(video, cfg.timing)
    log.info("%d frames (%d decoded), %dx%d", info.frame_count, info.decoded_frames, info.width, info.height)

    tc = cfg.timing
    timing = resolve_interval(
        info.frame_count,
        session_seconds=session_minutes * 60 if session_minutes is not None else None,
        override_interval=interval_seconds,
        tier_tolerance=tc.tier_tolerance,
        boundary_slack=tc.boundary_slack,
        unknown_interval_assumption=tc.unknown_interval_assumption,
    )

    dets = run_detection(video, info, cfg, cache_dir, detector)
    sig = compute_signals(dets, cfg)
    temporal = process_states(
        [f.state for f in sig.frames], [f.confidence for f in sig.frames], timing, cfg.temporal
    )

    warnings = info.warnings + timing.warnings + sig.warnings + temporal.warnings
    result = build_result(video, info, timing, temporal, sig.baseline_yaw, warnings, sig.diagnostics())

    if out_json:
        write_json(result, out_json)
    if debug_dir:
        write_frame_csv(debug_dir / "frames.csv", sig.frames, temporal, info, timing)
        write_timeline(debug_dir / "timeline.png", [f.state for f in sig.frames], temporal.final, timing)
        others = [second_persons(d, f.main_user, cfg) for d, f in zip(dets, sig.frames)]
        n = write_debug_images(
            video, info, sig.frames, temporal, timing, debug_dir / "frames",
            cfg.report.working_sample_every, cfg.report.jpeg_quality, others,
            sig.head.pos_is_right if sig.head else True,
        )
        log.info("wrote %d debug frames, frames.csv and timeline.png to %s", n, debug_dir)
    return result
