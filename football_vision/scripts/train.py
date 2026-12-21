"""Train a football-specific YOLO detector using a labeled YOLO dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("football_vision/dataset.yaml"))
    parser.add_argument("--model", default="yolov8m.pt", help="Pretrained checkpoint or local .pt file")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=-1, help="-1 lets Ultralytics estimate an auto batch")
    parser.add_argument("--device", default="0", help="GPU index such as 0, or cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="football_v1")
    parser.add_argument("--patience", type=int, default=25)
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")
    config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    dataset_root = Path(config.get("path", args.data.parent))
    if not dataset_root.is_absolute():
        dataset_root = args.data.parent / dataset_root
    train_dir = dataset_root / config["train"]
    val_dir = dataset_root / config["val"]
    if not train_dir.is_dir() or not any(train_dir.iterdir()):
        raise RuntimeError(f"Training images are missing. Expected images in: {train_dir}")
    if not val_dir.is_dir() or not any(val_dir.iterdir()):
        raise RuntimeError(f"Validation images are missing. Expected images in: {val_dir}")

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        pretrained=True,
        plots=True,
        save=True,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
