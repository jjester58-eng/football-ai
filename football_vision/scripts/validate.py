"""Validate a trained football YOLO model on the held-out dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("football_vision/dataset.yaml"))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default="0")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    if not args.weights.is_file():
        raise FileNotFoundError(f"Weights not found: {args.weights}")
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")
    config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    root = Path(config.get("path", args.data.parent))
    if not root.is_absolute():
        root = args.data.parent / root
    split_path = root / config[args.split]
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    split_images = [p for p in split_path.iterdir() if p.is_file() and p.suffix.lower() in image_suffixes] if split_path.is_dir() else []
    if not split_images:
        raise RuntimeError(f"No {args.split} images found in {split_path}")

    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data),
        imgsz=args.imgsz,
        device=args.device,
        split=args.split,
        plots=True,
    )
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print("Review per-class metrics and the generated confusion matrix/PR curves.")


if __name__ == "__main__":
    main()
