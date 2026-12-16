Head104 recent-focus candidate, 2026-11-22
Selected: neck_new_best_q35_weak0
Newer video validation: 142/161 -> 143/161
Whole-image validation: 1106/1169 -> 1107/1169
Extra false detections: 46 -> 42
All104 per-class correct counts/precision and both cohorts passed nonregression on the fixed development set.
Not an independent field acceptance test. This does not establish98% field accuracy.
Run complete pipeline (bare YOLO alone has different metrics):
python infer_head104_recent.py --model-dir . --source /absolute/images --output /absolute/predictions --device cuda:0
Dependencies: use base/runtime_versions.json and base/requirements.txt when provided; Python3.10, PyTorch2.10.0, TorchVision0.25.0, Ultralytics8.4.90, OpenCV.
No online API is needed for inference. Do not remove the base subfolder.
If selected previous_delivery: the newly trained candidates did not pass all gates; this package deliberately retains the previous baseline.
