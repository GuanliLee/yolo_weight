Main-shelf target refinement candidate,2026-11-24

python shelf_sku_refiner.py --model-dir . --source /absolute/image_or_directory --output /absolute/predictions

Run in a CUDA-enabled Python3.10/PyTorch2.10/TorchVision0.25/Ultralytics8.4.90 environment.
The full folder is required. Base YOLO and104-SKU classifier are unchanged.
Duplicate geometry uses predicted boxes and detector scores, without shelf positions or expected SKU counts.
Optional Fanta/Coke/other recovery is a separately trained model on TRAIN crops only; thresholds selected on validation.
All user images remain fixed regression examples, not blind tests or training samples.
Main-shelf scores cover top3 clear front48 targets; bottom row is not labeled/scored.
Inspect MODEL_PROVENANCE.json for actual old/user/heldout retention; do not claim universal no-regression.
No old model overwritten, no live robot service activated.
