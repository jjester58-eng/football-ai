"""Validate a trained football YOLO model on the held-out dataset."""
from __future__ import annotations

import argparse
import tempfile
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
        root = args.data.resolve().parent / root
    root = root.resolve()
    if args.split not in config:
        raise ValueError(f"Dataset YAML does not define the requested '{args.split}' split.")
    split_path = root / config[args.split]
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    split_images = [p for p in split_path.iterdir() if p.is_file() and p.suffix.lower() in image_suffixes] if split_path.is_dir() else []
    if not split_images:
        raise RuntimeError(f"No {args.split} images found in {split_path}")

    model = YOLO(str(args.weights))
    # Pass an absolute dataset root to avoid machine-specific Ultralytics paths.
    config["path"] = str(root)
    with tempfile.TemporaryDirectory(prefix="football-vision-data-") as temp_dir:
        runtime_yaml = Path(temp_dir) / "dataset.yaml"
        runtime_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        metrics = model.val(
            data=str(runtime_yaml),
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
