# Fish Object Tracking (YOLOv8 + DeepSORT/ByteTrack)

This project trains a fish detector with YOLOv8 and runs multi-object tracking on videos using DeepSORT/ByteTrack-style tracking.

## Project Summary

- Detection model: YOLOv8 (`yolov8m.pt` as base model)
- Tracking: YOLO `track(...)` with ByteTrack configuration
- Dataset format: YOLOv8 detection dataset (`images` and `labels`)
- Included outputs: sample tracking result videos

## Main Scripts

- `merge_datasets.py`: merges multiple YOLO datasets into one unified dataset under `merged_fish_dataset/`
- `train_model.py`: trains YOLOv8 on merged dataset
- `fish_tracking.py`: runs detection and tracking on videos

## Folder Overview

- `configs/bytetrack.yaml`: tracker config file
- `merged_fish_dataset/`: merged train/valid/test dataset + `data.yaml`
- `runs/detect/fish_detection/`: training artifacts (`best.pt`, `last.pt`, plots)
- `videos/`: input videos for inference/tracking
- `tracking_results/fish_tracking/`: tracking output videos

## Quick Start

1. Install dependencies.

```bash
pip install ultralytics opencv-python pyyaml torch
```

2. Merge datasets.

```bash
python merge_datasets.py
```

3. Train model.

```bash
python train_model.py
```

4. Run tracking.

```bash
python fish_tracking.py
```

## Training Notes

- `train_model.py` expects merged dataset at:
	`D:/Erkba/Fish_Object_Trackig/merged_fish_dataset/data.yaml`
- Training output is written to:
	`runs/detect/fish_detection/`
- Best weights are saved at:
	`runs/detect/fish_detection/weights/best.pt`

## Tracking Notes

- `fish_tracking.py` searches a video automatically in `videos/`.
- Tracking output directory:
	`tracking_results/fish_tracking/`
- Detection output directory:
	`tracking_results/fish_detection/`

## Included Result Videos

Tracking output videos are included in:

- `tracking_results/fish_tracking/`

This lets viewers inspect final tracking quality directly from repository content.

## Git LFS

Large video files are tracked with Git LFS (`*.avi`, `*.mp4`, `*.mov`, `*.mkv`).

If you clone this repository and need media files:

```bash
git lfs install
git lfs pull
```