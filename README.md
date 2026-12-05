# AISE 3350A FW26 Project: AI-Assisted Rock-Paper-Scissors-Minus-One

A camera photographs the four Stage-1 hands. MediaPipe finds each hand and its 21 keypoints. A geometric rule assigns hands to players (upright = you, upside down = opponent), a small classifier on 3D joint-angle features labels each shape, and a zero-sum game solver samples which of your hands to keep from the optimal mixed strategy. Everything, including the written report, is in `RPS1_Project_Report.ipynb`.

## Quick start

```
git clone https://github.com/Shounak251/RPS-Project.git
cd RPS-Project
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab RPS1_Project_Report.ipynb
```

Then run Kernel > Restart & Run All. A full run takes about 10 to 15 minutes on a laptop CPU because of the robustness benchmarks. Set `QUICK_RUN = True` in the first code cell for a faster run.

Tested with Python 3.13 + mediapipe 0.10.32 and Python 3.12 + mediapipe 1.2.3. Python 3.10 to 3.13 should work.

## Running in Google Colab

From GitHub: open `https://colab.research.google.com/github/Shounak251/RPS-Project/blob/main/RPS1_Project_Report.ipynb`, then Runtime > Run all and allow Google Drive access. If `RPS1_Project` is not already in your Drive, the first cell clones this repository into `MyDrive/RPS1_Project` (this works only while the repository is public; otherwise use the zip steps below).

From a zip:

1. Unzip `RPS1_Project.zip` and drag the `RPS1_Project` folder into My Drive (or upload the zip itself to My Drive; the notebook unzips it there on first run).
2. In Drive, open `RPS1_Project/RPS1_Project_Report.ipynb` with Google Colaboratory.
3. Runtime > Run all, and allow Google Drive access. The first cell installs MediaPipe and switches into the project folder. If Colab asks to restart the session after the install, restart and Run all again.
4. Add your own photos to the Drive folder (`sample_images/`, `data/real_test/images/`); they persist between sessions.
5. The live demo uses the browser camera in Colab (press Capture). `tools/capture_images.py` needs a local Python install.
6. To submit, use File > Download > Download .ipynb, and include it with the rest of the folder.

## Using the system on your own photo

After running the notebook once:

```python
scene, rec = run_on_image("path/to/stage1_photo.jpg")          # shows probabilities + which hand to keep
scene, rec = run_on_image("photo.jpg", private=True); reveal()  # keep the choice hidden until both commit
judge_image("path/to/stage2_photo.jpg")                         # winner of the round
```

Live webcam play: set `USE_WEBCAM = True` at the top and run Section 4.9.

Camera setup: camera above your side of the table, looking down and forward, top of the image toward the opponent, image not mirrored, all four hands fully in view and apart. If your camera app saves mirrored images, set `CAMERA_MIRRORED = True`.

## Folder layout

| Path | Contents |
|---|---|
| `RPS1_Project_Report.ipynb` | the report and all executable code |
| `requirements.txt` | dependencies |
| `models/hand_landmarker.task` | MediaPipe hand model (Google, Apache 2.0); re-downloaded and hash-checked automatically if missing |
| `sample_images/` | five demonstration images + `expected_labels.csv` |
| `data/rps_test_hands/` | held-out real hand photos (never used for training) |
| `data/cache/` | cached training landmarks and thumbnails |
| `data/real_test/` | the team's 32 labelled Stage-1 photos (`images/` + `labels.csv`, cropped to hands and table, metadata removed) |
| `tools/capture_images.py` | webcam helper that saves photos and adds rows to `labels.csv` |
| `src/` | development sources the notebook was assembled from (not needed to run the notebook) |

## Data and model credits

Hand images: J. de la Bruère-Terreault, "Rock-Paper-Scissors Images", Kaggle 2018, CC BY-SA 4.0 (see `data/README.md`).
Hand model: Google MediaPipe Hand Landmarker, `hand_landmarker.task` (float16, v1), SHA-256 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open camera 0` | try `WebcamCapture(1)` / `live_round(1)`; close other apps using the camera |
| Left and right hands swapped | your camera mirrors the image: set `CAMERA_MIRRORED = True` |
| "Expected 4 hands but detected 3" | keep all hands fully inside the frame, improve lighting, avoid busy backgrounds |
| Phone photo appears sideways | handled automatically through the EXIF orientation flag in `load_rgb` |
| `mediapipe` fails to install | use Python 3.10 to 3.12 in a fresh virtual environment |
