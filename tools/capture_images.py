"""Webcam helper for collecting labelled Stage-1 test photos.

Run from the project folder:
    python tools/capture_images.py            (camera 0)
    python tools/capture_images.py --camera 1

Keys in the preview window:
    SPACE  save the current frame to data/real_test/images/img_###.jpg
    q      quit

Every saved photo also gets a new row in data/real_test/labels.csv with the
shape columns left blank. Fill them in afterwards with R, P or S:
    self_left / self_right = your hands, left to right in the image
    opp_left  / opp_right  = opponent's hands, left to right in the image
The guide line marks the middle of the frame: opponent above, you below.
"""
import argparse
import csv
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "real_test" / "images"
LABELS = ROOT / "data" / "real_test" / "labels.csv"
FIELDS = ["filename", "self_left", "self_right", "opp_left", "opp_right",
          "lighting", "background", "distance", "notes"]


def next_index() -> int:
    existing = sorted(IMG_DIR.glob("img_*.jpg"))
    return 1 + max([int(p.stem.split("_")[1]) for p in existing] or [0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--lighting", default="")
    ap.add_argument("--background", default="")
    ap.add_argument("--distance", default="")
    args = ap.parse_args()

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not LABELS.exists() or LABELS.stat().st_size == 0
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    k = next_index()
    with open(LABELS, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            view = frame.copy()
            h, w = view.shape[:2]
            cv2.line(view, (0, h // 2), (w, h // 2), (255, 255, 255), 1)
            cv2.putText(view, "OPPONENT side (fingers point down)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(view, "YOUR side (fingers point up)", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(view, f"SPACE = save img_{k:03d}.jpg   q = quit", (10, h // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("RPS-1 capture", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                name = f"img_{k:03d}.jpg"
                cv2.imwrite(str(IMG_DIR / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                writer.writerow({"filename": name, "lighting": args.lighting,
                                 "background": args.background, "distance": args.distance})
                f.flush()
                print("saved", name)
                k += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
