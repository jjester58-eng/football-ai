"""Train a football-specific YOLO detector using a labeled YOLO dataset."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO


def load_dataset_config(data_file: Path) -> tuple[dict, Path]:
    if not data_file.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_file}")
    config = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    root = Path(config.get("path", data_file.parent))
    if not root.is_absolute():
        root = data_file.resolve().parent / root
    root = root.resolve()
    config["path"] = str(root)
    return config, root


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

    config, dataset_root = load_dataset_config(args.data)
    for split in ("train", "val"):
        if split not in config:
            raise ValueError(f"Dataset YAML is missing the required '{split}' entry.")
    train_dir = dataset_root / config["train"]
    val_dir = dataset_root / config["val"]
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    train_images = [p for p in train_dir.iterdir() if p.is_file() and p.suffix.lower() in image_suffixes] if train_dir.is_dir() else []
    val_images = [p for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in image_suffixes] if val_dir.is_dir() else []
    if not train_images:
        raise RuntimeError(f"Training images are missing. Expected .jpg/.png images in: {train_dir}")
    if not val_images:
        raise RuntimeError(f"Validation images are missing. Expected .jpg/.png images in: {val_dir}")

    model = YOLO(args.model)
    # Ultralytics resolves relative dataset paths from its configured datasets
    # directory. Write an ephemeral YAML with an absolute path so this repo's
    # local dataset is used regardless of the machine's Ultralytics settings.
    with tempfile.TemporaryDirectory(prefix="football-vision-data-") as temp_dir:
        runtime_yaml = Path(temp_dir) / "dataset.yaml"
        runtime_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        model.train(
            data=str(runtime_yaml),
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
