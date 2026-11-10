"""Detector interface + YOLO/MediaPipe implementation + JSONL detection cache.

Swap in another backend (Core ML, a VLM, ...) by implementing ``Detector``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from .config import DetectionConfig
from .schema import Box, Face, FrameDetections, Person

log = logging.getLogger(__name__)

COCO_PERSON, COCO_LAPTOP, COCO_PHONE = 0, 63, 67
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Detector(Protocol):
    name: str

    def detect(self, frame_bgr: np.ndarray, idx: int) -> FrameDetections: ...


def resolve_model_path(p: str) -> str:
    """Relative paths: cwd first, then project root; otherwise return as-is so
    Ultralytics can auto-download by name."""
    path = Path(p)
    if path.is_absolute() or path.exists():
        return str(path)
    if (PROJECT_ROOT / path).exists():
        return str(PROJECT_ROOT / path)
    return p


def yaw_pitch_from_matrix(m: np.ndarray) -> tuple[float, float]:
    """Yaw/pitch (degrees) from MediaPipe's 4x4 facial transformation matrix.
    Canonical face: +x right, +y up, +z toward camera. Sign vs image direction is
    calibrated via config (conversation.yaw_positive_is_image_right)."""
    r = np.asarray(m)[:3, :3]
    yaw = math.degrees(math.atan2(r[0, 2], r[2, 2]))
    pitch = math.degrees(math.atan2(-r[1, 2], math.hypot(r[0, 2], r[2, 2])))
    return yaw, pitch


class ModelDetector:
    """YOLO-pose (persons + wrists) + YOLO detect (phones, laptops) + MediaPipe
    FaceLandmarker run on a crop of each person's upper body (far more reliable than
    full-frame for small, distant faces), with a full-frame fallback."""

    def __init__(self, cfg: DetectionConfig):
        from ultralytics import YOLO
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.cfg = cfg
        self.name = f"{Path(cfg.pose_model).name}+{Path(cfg.detect_model).name}+{Path(cfg.face_model).name}"
        self.pose = YOLO(resolve_model_path(cfg.pose_model))
        self.det = YOLO(resolve_model_path(cfg.detect_model))

        face_path = resolve_model_path(cfg.face_model)
        if not Path(face_path).exists():
            raise FileNotFoundError(
                f"MediaPipe face model not found at {cfg.face_model}. Download it with:\n"
                "  mkdir -p models && curl -L -o models/face_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
            )
        self._mp = mp
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=face_path),
                num_faces=cfg.max_faces,
                min_face_detection_confidence=0.3,
                min_face_presence_confidence=0.3,
                output_facial_transformation_matrixes=True,
            )
        )

    def _yolo(self, model, frame, classes):
        kw = dict(conf=self.cfg.cache_conf_floor, classes=classes, verbose=False)
        if self.cfg.device:
            kw["device"] = self.cfg.device
        return model(frame, **kw)[0]

    def _faces_in(self, rgb: np.ndarray, x0: int, y0: int) -> list[Face]:
        h, w = rgb.shape[:2]
        if h < 32 or w < 32:
            return []
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.face.detect(img)
        faces = []
        mats = res.facial_transformation_matrixes or [None] * len(res.face_landmarks)
        for lms, mat in zip(res.face_landmarks, mats):
            xs = [lm.x * w for lm in lms]
            ys = [lm.y * h for lm in lms]
            box = Box(x0 + min(xs), y0 + min(ys), x0 + max(xs), y0 + max(ys), 1.0)
            yaw, pitch = yaw_pitch_from_matrix(mat) if mat is not None else (None, None)
            faces.append(Face(box, yaw, pitch))
        return faces

    def detect(self, frame_bgr: np.ndarray, idx: int) -> FrameDetections:
        h, w = frame_bgr.shape[:2]
        out = FrameDetections(idx, w, h)

        pr = self._yolo(self.pose, frame_bgr, [COCO_PERSON])
        if pr.boxes is not None and len(pr.boxes):
            xyxy = pr.boxes.xyxy.cpu().numpy()
            conf = pr.boxes.conf.cpu().numpy()
            kp = pr.keypoints.data.cpu().numpy() if pr.keypoints is not None else None
            for i in range(len(xyxy)):
                k = tuple(tuple(map(float, p)) for p in kp[i]) if kp is not None else None
                out.persons.append(Person(Box(*map(float, xyxy[i]), float(conf[i])), k))

        dr = self._yolo(self.det, frame_bgr, [COCO_LAPTOP, COCO_PHONE])
        if dr.boxes is not None:
            for b, c, cls in zip(dr.boxes.xyxy.cpu().numpy(), dr.boxes.conf.cpu().numpy(), dr.boxes.cls.cpu().numpy()):
                box = Box(*map(float, b), float(c))
                (out.phones if int(cls) == COCO_PHONE else out.laptops).append(box)

        rgb = frame_bgr[:, :, ::-1]
        faces: list[Face] = []
        for p in out.persons:
            if p.box.conf < max(0.25, self.cfg.cache_conf_floor):
                continue
            # Upper ~60% of the person box, padded; that's where the head is.
            b = p.box
            pad = 0.1 * b.width
            x0, x1 = int(max(0, b.x1 - pad)), int(min(w, b.x2 + pad))
            y0, y1 = int(max(0, b.y1 - pad)), int(min(h, b.y1 + 0.6 * b.height))
            faces.extend(self._faces_in(rgb[y0:y1, x0:x1], x0, y0))
        if not out.persons:
            faces.extend(self._faces_in(rgb, 0, 0))
        out.faces = _dedupe_faces(faces)
        return out


def _dedupe_faces(faces: list[Face], iou: float = 0.5) -> list[Face]:
    kept: list[Face] = []
    for f in sorted(faces, key=lambda f: f.box.area, reverse=True):
        if all(f.box.iou(k.box) < iou for k in kept):
            kept.append(f)
    return kept


# --------------------------------------------------------------------------- cache


def det_to_json(d: FrameDetections) -> dict:
    return {
        "idx": d.idx, "w": d.width, "h": d.height,
        "persons": [{"box": p.box.to_list(), "kpts": p.keypoints} for p in d.persons],
        "phones": [b.to_list() for b in d.phones],
        "laptops": [b.to_list() for b in d.laptops],
        "faces": [{"box": f.box.to_list(), "yaw": f.yaw, "pitch": f.pitch} for f in d.faces],
    }


def det_from_json(j: dict) -> FrameDetections:
    return FrameDetections(
        idx=j["idx"], width=j["w"], height=j["h"],
        persons=[
            Person(Box.from_list(p["box"]), tuple(tuple(k) for k in p["kpts"]) if p["kpts"] else None)
            for p in j["persons"]
        ],
        phones=[Box.from_list(b) for b in j["phones"]],
        laptops=[Box.from_list(b) for b in j["laptops"]],
        faces=[Face(Box.from_list(f["box"]), f["yaw"], f["pitch"]) for f in j["faces"]],
    )


def cache_key(video: Path, detector_name: str, cfg: DetectionConfig, keep: list[int]) -> str:
    st = video.stat()
    h = hashlib.sha256()
    h.update(json.dumps(
        [str(video.resolve()), st.st_size, st.st_mtime_ns, detector_name, cfg.cache_conf_floor, cfg.max_faces, keep]
    ).encode())
    return h.hexdigest()[:16]


def load_cache(path: Path, key: str) -> list[FrameDetections] | None:
    if not path.exists():
        return None
    with path.open() as f:
        header = json.loads(f.readline() or "{}")
        if header.get("key") != key:
            return None
        dets = [det_from_json(json.loads(line)) for line in f if line.strip()]
    if len(dets) != header.get("frames"):
        return None  # incomplete (interrupted run)
    return dets


def write_cache(path: Path, key: str, dets: Iterable[FrameDetections], meta: dict) -> None:
    dets = list(dets)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        f.write(json.dumps({"key": key, "frames": len(dets), **meta}) + "\n")
        for d in dets:
            f.write(json.dumps(det_to_json(d)) + "\n")
    tmp.replace(path)
