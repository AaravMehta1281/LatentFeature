# Focus Analyzer

Takes an iPhone time-lapse of someone working at a desk and estimates how much of the
session they were **not working**: absent, on their phone, or possibly in conversation
with someone in frame. Runs fully locally.

## Status

| Step | Module | State |
|---|---|---|
| 1 | `schema.py`, `config.py`, `config.yaml` | done |
| 2 | `timing.py` (frame → real-time interval) | done |
| 3 | `temporal.py` (smoothing, events, summary) | done |
| 4 | `signals.py` (main user, phone vs tablet, conversation) | done |
| 5 | `video_io.py` (decode, rotation, metadata, duplicates) | done |
| 6 | `detectors.py` + detection cache | done |
| 7 | CLI + `report.py` (JSON, CSV, debug frames, timeline) | done |
| 8–10 | calibration footage, labeling/eval, docs | todo |

## Usage

```bash
.venv/bin/python -m focus_analyzer analyze session.mov --session-minutes 45 \
    --out results.json --debug-frames debug/
```

| Option | What it does |
|---|---|
| `--session-minutes N` | Real length of the session. **Needed for real times** on videos over 10 min. |
| `--interval-seconds S` | Override seconds per frame (0.5/1/2/4/8 for iPhone). |
| `--debug-frames DIR` | Writes annotated frames, `frames.csv` (every raw signal), and `timeline.png`. |
| `--set section.key=value` | Override any `config.yaml` value, e.g. `--set phone.max_hand_dist=0.2`. |
| `--config FILE` | Use a different YAML config. |
| `--device mps` | Run YOLO on the Apple GPU. |
| `--no-cache` | Re-run the models instead of reusing cached detections. |

Detections are cached in `.focus_cache/`, so re-running with different thresholds takes
seconds instead of re-running the models.

## Pipeline

```
Pass 1 (slow, cached):  video -> frames -> raw detections  -> detections.jsonl
Pass 2 (fast):          detections -> main user, baseline yaw -> per-frame state
Pass 3 (fast):          states -> smooth -> merge gaps -> min-duration -> events/summary
```

Detections are cached at a low confidence floor, so every threshold in `config.yaml`
can be retuned without re-running the models.

## Setup

```bash
brew install ffmpeg python@3.12
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p models && curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
.venv/bin/pytest
```

YOLO weights (`yolo11n.pt`, `yolo11n-pose.pt`) download automatically on first use;
put them in `models/` to keep the repo root clean.

The core logic (steps 1–4) only needs `numpy`, `pyyaml`, `pytest`. The model stack
(MediaPipe, PyTorch) currently needs **Python 3.11/3.12** and `ffmpeg` (`brew install ffmpeg`).

## Notes

- **Known limitation, head turns:** MediaPipe loses faces in near-full profile. If the user
  turns fully toward someone, the face (and yaw) can drop out, so the frame reads
  `other_person_present` instead of `possible_conversation`. Planned fallback: estimate head
  direction from the pose model's nose/ear keypoints when no face is found.
- **Duplicate frames** are only removed when playback fps is far from 30 *and* many
  frames are copies. A still desk scene at 30 fps keeps every frame (dropping them would
  corrupt the timing).

- **Timing:** iPhone time-lapse intervals (0.5/1/2/4/8 s per frame) can't be determined
  from frame count alone for recordings over 10 min. Pass `--session-minutes` or
  `--interval-seconds`; otherwise only percentages are reported.
- **Order of temporal ops:** gap merging runs *before* the min-duration filter, so a
  fragmented event (two short phone runs split by a brief gap) is kept as one event.
- **License:** Ultralytics YOLO is **AGPL-3.0**. Fine for prototyping; it matters if this
  ships inside a closed-source commercial app.
- **Privacy:** no frames leave the machine; debug images are only written with `--debug-frames`.
