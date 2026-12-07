# Focus Analyzer

Takes an iPhone time-lapse of someone working at a desk and estimates how much of the
session they were **not working**: absent, on their phone, possibly in conversation
with someone in frame, or turned away from their work. Runs fully locally.

## Why

Focus apps like Latent time a session and record a time-lapse of it, but the timer
counts every minute, including the ones spent away from the desk, on the phone, or
chatting. A 1.5-hour session can look like 1.5 hours of deep work when it wasn't.
The time-lapse already holds the evidence, so this project reads it back and estimates
how much of the logged time was actually focused.

## Results on three real sessions

Run on three of my own Latent sessions (exported share videos):

| Session | Logged | Focused | Main finding |
|---|---|---|---|
| Session 1 | 1h 31m | **69.8%** | ~26% away from the desk, mostly one ~15 min break |
| Session 2 | 2h 54m | **89.1%** | Short breaks, mostly in the last hour |
| Session 3 | 1h 8m | **98.4%** | Almost entirely working |

What session 1 (1h 31m) looked like, minute by minute. The top row is the final result
after smoothing; the bottom row is each frame's raw reading:

![Timeline of a 1h 31m session](docs/timeline-session.png)

**How it works, briefly:** a person/phone detector, a body-pose model and a face model
look at every frame. Simple rules turn what they see into a state per frame (absent, on
phone, talking to someone, turned away, working), then a smoothing pass removes
one-frame blips before totaling. Head direction comes from the face when it's visible,
and from body keypoints (nose vs. eyes, ears, shoulders) when it isn't; that mapping is
calibrated per session, so it adapts to wherever the phone was propped up.

**Honest limits:** this is an early prototype checked by spot-checking frames, not
against a labeled dataset. In those checks most calls were right, and I found two wrong
ones: someone working in near-profile briefly read as "turned away," and once the tool
mixed up the user with a person sitting behind them. Details are in [Notes](#notes).

## Status

| Step | Module | State |
|---|---|---|
| 1 | `schema.py`, `config.py`, `config.yaml` | done |
| 2 | `timing.py` (frame → real-time interval) | done |
| 3 | `temporal.py` (smoothing, events, summary) | done |
| 4 | `signals.py` (main user, phone vs tablet, head direction, conversation, turned away) | done |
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
Pass 2 (fast):          detections -> main user, head-direction calibration,
                        work directions -> per-frame state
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

- **Head direction** comes from the face (MediaPipe yaw) when it's found. When it isn't
  (near-full profile, backlight), it's estimated from pose keypoints: nose position relative
  to the eyes, ears or shoulders. Each session fits that mapping against face yaw on frames
  that have both and keeps only measurements that track it (`pose_fit_min_corr`). Readings
  far outside the calibration range, or from a sideways body (rotated phone), are ignored.
  `diagnostics.head_direction` in the JSON shows the fits and how many frames used each source.
- **Left/right sign** (`yaw_positive_is_image_right`) defaults to `auto`: the same fit shows
  whether positive yaw means image-right, so mirrored cameras are handled.
- **Conversation** needs the user's head turned past `turn_angle_deg` toward another person.
  If that person visibly faces back, confidence is full; unknown or facing away lowers it.
  `require_mutual: true` makes facing back mandatory.
- **Turned away** fires when the head is more than `away_angle_deg` from every *work
  direction* and not toward anyone. Work directions are the most common head direction plus
  any other holding `work_direction_min_share` of the session (a second screen, or the camera
  moving to a new spot mid-session). Counts against focus unless
  `temporal.turned_away_counts_against_focus: false`.
- **Known limitation, pose in profile:** pose-estimated yaw is noisiest in near-profile, so a
  user working in profile can briefly read as turned away. The camera moving mid-session is
  handled only approximately (as extra work directions), not as separate segments.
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
