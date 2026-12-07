"""JSON result, per-frame CSV, annotated debug frames, and timeline PNG."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .schema import Box, FrameSignals, State
from .temporal import TemporalResult, extract_runs
from .timing import TimingResult
from .video_io import VideoInfo, iter_frames

# Validated categorical slots (dataviz reference palette, light mode); working = neutral.
STATE_HEX = {
    State.WORKING: "#dddcd6",
    State.ABSENT: "#2a78d6",
    State.ON_PHONE: "#eb6834",
    State.POSSIBLE_CONVERSATION: "#1baf7a",
    State.TURNED_AWAY: "#ee7fac",  # palette slot 5 (magenta)
    State.OTHER_PERSON_PRESENT: "#eda100",
}


def _bgr(hex_: str) -> tuple[int, int, int]:
    h = hex_.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def _r(x: float | None, nd: int = 1) -> float | None:
    return None if x is None else round(x, nd)


def build_result(
    video: str | Path,
    info: VideoInfo,
    timing: TimingResult,
    temporal: TemporalResult,
    baseline_yaw: float | None,
    warnings: Sequence[str],
    head_diagnostics: dict | None = None,
) -> dict:
    s = temporal.summary
    return {
        "video": Path(video).name,
        "frame_count": info.frame_count,
        "interval_seconds": timing.interval_seconds,
        "interval_source": timing.source,
        "durations_reliable": timing.reliable,
        "real_duration_seconds": _r(timing.real_duration_seconds),
        "focus_percent": _r(s.focus_percent),
        "breakdown_percent": {st.value: _r(p) for st, p in s.breakdown_percent.items()},
        "events": [e.to_dict() for e in temporal.events],
        "warnings": list(dict.fromkeys(warnings)),
        "diagnostics": {
            "frames_decoded": info.decoded_frames,
            "duplicates_found": info.duplicate_count,
            "duplicates_removed": info.deduplicated,
            "playback_fps": _r(info.playback_fps, 3),
            "baseline_yaw_deg": _r(baseline_yaw),
            "head_direction": head_diagnostics or {},
            "creation_date": info.metadata.get("creation_date"),
            "rotation": info.metadata.get("rotation"),
            "resolution": [info.width, info.height],
        },
    }


def write_json(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))


def write_frame_csv(
    path: Path, frames: Sequence[FrameSignals], temporal: TemporalResult, info: VideoInfo, timing: TimingResult
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for f, sm, fin in zip(frames, temporal.smoothed, temporal.final):
        row = {"frame": f.idx, "source_frame": info.keep[f.idx], "t_s": timing.frame_to_seconds(f.idx)}
        row.update(f.to_row())
        row["raw_state"] = row.pop("state")
        row["smoothed_state"] = sm.value
        row["final_state"] = fin.value
        rows.append(row)
    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def select_debug_frames(frames: Sequence[FrameSignals], final: Sequence[State], every: int) -> list[int]:
    """Every frame flagged at any stage, plus every Nth working frame."""
    out = []
    n_working = 0
    for f, fin in zip(frames, final):
        if f.state is not State.WORKING or fin is not State.WORKING:
            out.append(f.idx)
        else:
            if n_working % max(1, every) == 0:
                out.append(f.idx)
            n_working += 1
    return out


def _rect(img: np.ndarray, b: Box, color, label: str | None, thick: int) -> None:
    p1, p2 = (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2))
    cv2.rectangle(img, p1, p2, color, thick)
    if label:
        cv2.putText(img, label, (p1[0], max(12, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, thick * 0.3, color, max(1, thick // 2), cv2.LINE_AA)


def _head_arrow(img: np.ndarray, sig: FrameSignals, pos_is_right: bool, t: int) -> None:
    """Horizontal arrow from the head showing turn direction and size (yaw vs baseline),
    labeled with its source: white from the face, cyan estimated from pose keypoints."""
    if sig.main_face is not None:
        cx, cy = sig.main_face.box.center
    else:
        b = sig.main_user.box
        cx, cy = b.center[0], b.y1 + 0.12 * b.height
    dev = sig.yaw_dev if pos_is_right else -sig.yaw_dev
    length = max(-1.0, min(1.0, dev / 60.0)) * 0.25 * img.shape[1]
    color = (255, 255, 255) if sig.yaw_source == "face" else (200, 200, 0)
    cv2.arrowedLine(img, (int(cx), int(cy)), (int(cx + length), int(cy)), color, t, cv2.LINE_AA, tipLength=0.25)
    cv2.putText(img, sig.yaw_source or "", (int(cx + length), int(cy) - 4 * t),
                cv2.FONT_HERSHEY_SIMPLEX, t * 0.3, color, max(1, t // 2), cv2.LINE_AA)


def annotate(
    frame: np.ndarray, sig: FrameSignals, final: State, timing: TimingResult, others: Sequence = (),
    pos_is_right: bool = True,
) -> np.ndarray:
    img = frame.copy()
    t = max(2, round(max(img.shape[:2]) / 600))
    green, orange, red, gray, blue = (60, 180, 60), (0, 140, 255), (40, 40, 220), (150, 150, 150), (220, 120, 40)
    for o in others:
        _rect(img, o.box, orange, f"other {o.box.conf:.2f}", t)
    if sig.main_user:
        _rect(img, sig.main_user.box, green, f"user {sig.main_user.box.conf:.2f}", t)
        for x, y in sig.main_user.wrists(0.3):
            cv2.circle(img, (int(x), int(y)), 3 * t, green, -1)
    if sig.main_face:
        _rect(img, sig.main_face.box, blue, None, t)
    if sig.phone_box:
        _rect(img, sig.phone_box, red if sig.phone_held else gray,
              f"phone {'HELD' if sig.phone_held else 'not held'} r={sig.phone_size_ratio:.2f}", t)

    secs = timing.frame_to_seconds(sig.idx)
    if sig.yaw_dev is not None and sig.main_user is not None:
        _head_arrow(img, sig, pos_is_right, t)

    yaw_txt = "n/a"
    if sig.yaw is not None:
        yaw_txt = f"{sig.yaw:.0f}" + (f" (dev {sig.yaw_dev:+.0f})" if sig.yaw_dev is not None else "")
        yaw_txt += f" [{sig.yaw_source}]"
    flags = ""
    if sig.turned_toward:
        flags += "  TURNED"
    if sig.second_person_count:
        flags += {True: "  facing-back", False: "  not-facing", None: "  facing?"}[sig.other_facing]
    if sig.turned_away:
        flags += "  AWAY"
    lines = [
        f"frame {sig.idx}" + (f"  t={secs / 60:.1f}min" if secs is not None else ""),
        f"raw: {sig.state.value}   final: {final.value}",
        f"yaw {yaw_txt}   others: {sig.second_person_count}{flags}",
    ]
    if sig.phone_box:
        hd = "n/a" if sig.phone_hand_dist is None else f"{sig.phone_hand_dist:.2f}"
        lines.append(f"phone ratio {sig.phone_size_ratio:.2f} ({sig.phone_size_basis})  hand {hd}")
    scale = t * 0.35
    lh = int(28 * scale * 1.4)
    cv2.rectangle(img, (0, 0), (int(img.shape[1] * 0.55), lh * len(lines) + 10), (0, 0, 0), -1)
    cv2.rectangle(img, (0, 0), (12 * t, lh * len(lines) + 10), _bgr(STATE_HEX[final]), -1)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (16 * t, lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), max(1, t // 2), cv2.LINE_AA)
    return img


def write_debug_images(
    video: str | Path, info: VideoInfo, frames: Sequence[FrameSignals], temporal: TemporalResult,
    timing: TimingResult, out_dir: Path, every: int, quality: int,
    others_by_frame: Sequence[Sequence] | None = None,
    pos_is_right: bool = True,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):  # don't mix frames from a previous run
        old.unlink()
    wanted = select_debug_frames(frames, temporal.final, every)
    by_source = {info.keep[i]: i for i in wanted}
    n = 0
    for src, frame in iter_frames(video, only=set(by_source)):
        i = by_source[src]
        others = others_by_frame[i] if others_by_frame else ()
        img = annotate(frame, frames[i], temporal.final[i], timing, others, pos_is_right)
        cv2.imwrite(str(out_dir / f"{i:05d}_{temporal.final[i].value}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        n += 1
    return n


def write_timeline(path: Path, raw: Sequence[State], final: Sequence[State], timing: TimingResult) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    interval = timing.interval_seconds if timing.reliable else None
    scale = (interval / 60) if interval else 1.0
    xlabel = "minutes" if interval else "frame index (real duration unknown)"

    fig, ax = plt.subplots(figsize=(12, 2.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    rows = [("final", final, 1.0), ("per-frame", raw, 0.0)]
    for _, states, y in rows:
        for run in extract_runs(states):
            ax.broken_barh([(run.start * scale, run.length * scale)], (y + 0.1, 0.7),
                           facecolors=STATE_HEX[run.state], edgecolor="#fcfcfb", linewidth=0.5)
    ax.set_yticks([0.45, 1.45], ["per-frame", "final"], color="#3d3d3a")
    ax.set_ylim(0, 2)
    ax.set_xlim(0, max(1, len(final)) * scale)
    ax.set_xlabel(xlabel, color="#3d3d3a")
    ax.tick_params(colors="#6b6a64", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(
        handles=[Patch(color=STATE_HEX[s], label=s.value.replace("_", " ")) for s in State],
        loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=6, frameon=False, fontsize=8, labelcolor="#3d3d3a",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
