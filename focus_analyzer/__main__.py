"""CLI: python -m focus_analyzer analyze VIDEO.mov [options]"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config


def _print_summary(r: dict) -> None:
    print(f"\n{r['video']}: {r['frame_count']} frames", end="")
    if r["durations_reliable"]:
        print(f", {r['interval_seconds']:g}s/frame ({r['interval_source']}), {r['real_duration_seconds'] / 60:.1f} min")
    else:
        print(" — real duration unknown (pass --session-minutes); percentages only")
    print(f"\n  Focus: {r['focus_percent']}%")
    for state, pct in r["breakdown_percent"].items():
        print(f"    {state:<22} {pct:5.1f}%")
    if r["events"]:
        print("\n  Events:")
        for e in r["events"]:
            if e["start_s"] is not None:
                span = f"{e['start_s'] / 60:6.1f}–{e['end_s'] / 60:.1f} min"
            else:
                span = f"frames {e['start_frame']}–{e['end_frame']}"
            print(f"    {e['type']:<22} {span}   conf {e['confidence']}")
    if r["warnings"]:
        print("\n  Warnings:")
        for w in r["warnings"]:
            print(f"    - {w}")
    print()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="focus_analyzer", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyze a time-lapse video")
    a.add_argument("video", type=Path)
    a.add_argument("--session-minutes", type=float, help="real length of the recording session")
    a.add_argument("--interval-seconds", type=float, help="override real seconds per frame")
    a.add_argument("--config", type=Path, help="YAML config (default: built-in defaults)")
    a.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override a config value, e.g. --set phone.max_hand_dist=0.2 (repeatable)")
    a.add_argument("--out", type=Path, help="write JSON result here")
    a.add_argument("--debug-frames", type=Path, metavar="DIR",
                   help="write annotated frames, frames.csv and timeline.png here")
    a.add_argument("--cache-dir", type=Path, default=Path(".focus_cache"),
                   help="where cached detections live (default: .focus_cache)")
    a.add_argument("--no-cache", action="store_true", help="always re-run the models")
    a.add_argument("--device", help="torch device for YOLO: mps, cpu, cuda")
    a.add_argument("--json", action="store_true", help="print JSON instead of a summary")
    a.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    for noisy in ("ultralytics", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if not args.video.exists():
        p.error(f"video not found: {args.video}")
    overrides = list(args.overrides)
    if args.device:
        overrides.append(f"detection.device={args.device}")
    cfg = load_config(args.config, overrides)

    from .pipeline import analyze  # heavy imports only when actually analyzing

    result = analyze(
        args.video, cfg,
        session_minutes=args.session_minutes,
        interval_seconds=args.interval_seconds,
        out_json=args.out,
        debug_dir=args.debug_frames,
        cache_dir=None if args.no_cache else args.cache_dir,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
