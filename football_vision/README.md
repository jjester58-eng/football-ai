# Football Vision Foundation

This is an isolated development area for the next-generation football vision pipeline. It does not replace or alter the existing Video Studio analyzer.

## Goals

- Build a repeatable, coach-owned football video dataset.
- Train and validate a football-specific YOLO detector.
- Support small players in elevated and overhead drone footage.
- Keep detection, tracking, field calibration, and coaching analytics as separate stages.
- Never treat a model prediction as a confirmed player identity or coaching fact without sufficient evidence.

## Initial detection classes

The first custom dataset uses three classes:

| ID | Class | Labeling guidance |
|---:|---|---|
| 0 | player | Every visible player, offense or defense. Do not split by team yet. |
| 1 | official | Referees and other on-field officials. |
| 2 | football | The ball only when visually distinguishable. |


**Important:** Start by labeling players consistently. The football is small and often occluded; do not invent boxes when it cannot be seen. Field geometry is handled by a separate calibration stage; do not label yard lines or hash marks as objects in this detector dataset.

Team, position group, formation, and jersey number are not detection classes in this first dataset. They are downstream estimates/coach-confirmed metadata.

## Dataset layout

Create this structure locally; do not commit game video or large image datasets to Git:

```
football_vision/datasets/football_v1/
  images/
    train/
    val/
  labels/
    train/
    val/
```

Each image needs a matching YOLO label text file. Each line is:

```
class_id x_center y_center width height
```

Coordinates are normalized to 0–1. Use the same image and label base filename.

Split by **game/practice session**, not by randomly mixing frames from the same clip between train and validation. This prevents near-identical frames from inflating validation results.

## Install

Use a dedicated Python environment. The existing application dependencies are not changed by this toolkit.

```powershell
py -3.11 -m venv .venv-football-vision
.\.venv-football-vision\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install ultralytics opencv-python pyyaml
```

Install the PyTorch build appropriate for the machine/GPU from the official PyTorch selector before training if CUDA acceleration is available. CPU training is supported but may be slow.

## 1. Extract review frames

```powershell
python football_vision/scripts/extract_frames.py path\to\practice.mp4 --output football_vision/datasets/football_v1/review_frames --every-seconds 1.0
```

This creates images for human review/annotation. It does not create labels or train a model. Review frames and choose representative samples across camera angles, lighting, distances, formations, and motion.

## 2. Annotate and build the dataset in the Lab

The local Football Vision Lab includes a bounding-box editor. Select a review frame, draw boxes for visible players (class 0), officials (class 1), and footballs (class 2), then click **Save labels**.

In the **04 / DATASET** panel, choose whether the complete uploaded video session belongs to **Training** or **Validation**, then click **Add saved labels to dataset**. The builder copies only frames that have saved annotation files and their matching YOLO labels into the appropriate local folders. Frames without a saved label file are skipped.

**Important:** Assign all frames from one complete practice/game session to only one split. For a meaningful first dataset, use at least two different sessions: assign one session to Training and a separate session to Validation. Do not put adjacent frames from the same clip in both splits. Refresh the readiness panel after adding sessions; training is enabled only when both splits contain images with matching labels.

The review ZIP is only an export of review frames and labels. It is not the same as adding images to the local training dataset.

## 3. Train

```powershell
python football_vision/scripts/train.py --data football_vision/dataset.yaml --model yolov8m.pt --epochs 100 --imgsz 1280 --device 0
```

Use `--device cpu` for CPU-only training. Start with a small pilot dataset and confirm memory usage before increasing image size or batch size. Large image sizes help small distant players but require more GPU memory.

## 4. Validate

```powershell
python football_vision/scripts/validate.py --weights runs/detect/football_v1/weights/best.pt --data football_vision/dataset.yaml --imgsz 1280 --device 0
```

Record mAP50, mAP50-95, per-class precision/recall, and qualitative misses. Pay particular attention to player recall at long distance, false detections on field markings, and ball detection. Compare results against the unmodified pretrained baseline on the exact same held-out validation set.

## Quality gates before integration

Do not replace the current analyzer's model until:
1. Validation includes footage from sessions not used for training.
2. Player detection is measurably better on our actual camera footage.
3. False positives and missed players have been reviewed visually.
4. Tracking IDs remain stable enough for the intended drill.
5. Model weights and dataset versions are documented.

The first deliverable is a reproducible training/evaluation workflow, not a claim that a custom model is already trained. No Weatherford footage or labels are included in this repository.
