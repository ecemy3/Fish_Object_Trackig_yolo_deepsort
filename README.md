# Fish Object Tracking (YOLOv8 + DeepSORT)

This repository contains a fish object detection and tracking project built with:

- YOLOv8 for detection
- DeepSORT/ByteTrack-style tracking configuration

## Main scripts

- `train_model.py`: model training flow
- `fish_tracking.py`: detection + tracking inference pipeline
- `merge_datasets.py`: merges multiple datasets into one unified YOLO dataset

## Datasets

The repository includes multiple YOLO-format datasets and a merged dataset directory used for training.

## Tracking outputs

Tracking result videos are included so outputs can be reviewed directly.

- `tracking_results/fish_tracking/`

## Notes

- Large video files are stored using Git LFS.