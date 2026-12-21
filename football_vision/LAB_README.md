# Football Vision Lab — local companion

The Lab page can be hosted as a static page, but this companion service runs on the coach's PC. It receives video uploads, extracts frames, checks the dataset, and launches YOLO training locally. It is intentionally bound to 127.0.0.1; do not expose this development service to the public internet.

## Start on Windows

1. Install Python 3.11 (64-bit).
2. Double-click start_football_vision_lab.bat in the repository folder.
3. The first launch creates .venv-football-vision and installs packages. Keep the terminal window open.
4. The Lab opens at http://127.0.0.1:8766/football-lab.html.
5. For the Vercel preview UI, set Local PC Service to http://127.0.0.1:8766 and press Connect.

Install the PyTorch build appropriate to the PC before training if using CUDA. The default model checkpoint may need to download on first use.

## First workflow

1. Connect to the local service.
2. Upload a practice clip. It is saved under football_vision/workspace/videos/.
3. Extract review frames. These are saved under football_vision/workspace/review_frames/.
4. Download the frame ZIP and annotate it in a YOLO-compatible annotation tool.
5. Export matching image/label pairs into:
   - football_vision/datasets/football_v1/images/train and labels/train
   - football_vision/datasets/football_v1/images/val and labels/val
6. Split by entire practice/game session. Do not put adjacent frames from the same clip in both train and validation.
7. Confirm the dataset panel reports matching image and label counts, then launch training.

Initial classes: player, official, football. Label every visible player regardless of team. Do not guess at an occluded football. Team, defensive position, and jersey number are downstream coach-confirmed metadata, not detector classes.

## Important limits

- This is a local workflow, not a hosted training service. Vercel does not train YOLO.
- Frame extraction is not annotation. The system does not create labels automatically.
- No model is trained until labeled footage is added and training is started.
- Tracking review, field calibration, and effort grading are not included yet. The built-in annotation editor is an initial manual labeling tool; it does not auto-detect or auto-label players.
- Uploaded video and extracted frames remain on the PC in the workspace folder. They are not committed to Git.
