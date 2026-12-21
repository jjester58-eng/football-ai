"""Extract review frames from football video for human annotation.

This script deliberately does not auto-label footage. Human-reviewed labels
are required before the images can be used for training.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def extract_frames(video: Path, output: Path, every_seconds: float, max_frames: int) -> int:
    if every_seconds <= 0:
        raise ValueError("--every-seconds must be greater than zero")
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")

    output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        cap.release()
        raise RuntimeError("Video does not report a usable frame rate.")

    interval = max(1, round(fps * every_seconds))
    frame_index = 0
    saved = 0
    try:
        while max_frames <= 0 or saved < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % interval == 0:
                target = output / f"{video.stem}_frame_{frame_index:08d}.jpg"
                if not cv2.imwrite(str(target), frame):
                    raise RuntimeError(f"Could not write frame: {target}")
                saved += 1
            frame_index += 1
    finally:
        cap.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input .mp4/.mov/.avi video")
    parser.add_argument("--output", type=Path, required=True, help="Review-frame output folder")
    parser.add_argument("--every-seconds", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means no limit")
    args = parser.parse_args()
    count = extract_frames(args.video, args.output, args.every_seconds, args.max_frames)
    print(f"Extracted {count} frames to {args.output}")


if __name__ == "__main__":
    main()
