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
| 5 | `video_io.py` | todo |
| 6 | `detectors.py` + detection cache | todo |
| 7 | CLI + `report.py` | todo |
| 8–10 | calibration footage, labeling/eval, docs | todo |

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
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```

The core logic (steps 1–4) only needs `numpy`, `pyyaml`, `pytest`. The model stack
(MediaPipe, PyTorch) currently needs **Python 3.11/3.12** and `ffmpeg` (`brew install ffmpeg`).

## Notes

- **Timing:** iPhone time-lapse intervals (0.5/1/2/4/8 s per frame) can't be determined
  from frame count alone for recordings over 10 min. Pass `--session-minutes` or
  `--interval-seconds`; otherwise only percentages are reported.
- **Order of temporal ops:** gap merging runs *before* the min-duration filter, so a
  fragmented event (two short phone runs split by a brief gap) is kept as one event.
- **License:** Ultralytics YOLO is **AGPL-3.0**. Fine for prototyping; it matters if this
  ships inside a closed-source commercial app.
- **Privacy:** no frames leave the machine; debug images are only written with `--debug-frames`.
