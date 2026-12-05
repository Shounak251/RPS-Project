# Data folder

| Path | Contents |
|---|---|
| `rps_test_hands/{rock,paper,scissors}/` | Held-out test split (20 %) of the Rock-Paper-Scissors image set by Julien de la Bruère-Terreault, saved as JPEG. Never used for training. Used for every classifier test and as the hand source for the synthetic four-hand scenes. |
| `drgfreeman_split.csv` | The fixed train/test split (seed 3350) of the 2,136-image balanced selection. |
| `cache/drgfreeman_train_landmarks.npz` | MediaPipe landmarks of the training split at four rotations (used to train the classifier). |
| `cache/drgfreeman_train_thumbs.npz` | 64 x 64 grey thumbnails of the training split (used only by the HOG pixel baseline). |
| `real_test/images/`, `real_test/labels.csv` | The team's 32 labelled Stage-1 photos (cropped to hands and table, metadata removed); see Section 4.6 of the notebook. |

## Attribution and licence

Hand images: J. de la Bruère-Terreault, "Rock-Paper-Scissors Images", Kaggle (2018),
https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors, licensed CC BY-SA 4.0.
Original project: https://github.com/DrGFreeman/rps-cv. The files here are a subset converted to JPEG.
Derived files in this folder are shared under the same licence.

## Rebuilding the cache

Download the dataset and place the class folders in `data/rps-cv-images/{rock,paper,scissors}/`.
Delete `cache/drgfreeman_train_landmarks.npz` and rerun the notebook. It is rebuilt from the images
listed as `train` in `drgfreeman_split.csv`.
