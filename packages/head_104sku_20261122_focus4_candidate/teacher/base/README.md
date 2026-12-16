# Head104 precision candidate20261122

Image-only pipeline: YOLO26m104 detector + EfficientNet-B0 SKU recognition + learned box-quality filtering.
Selected pipeline kind: teacher_supported_recovery. All104 canonical SKU IDs unchanged. WhiteVita Extra Coconut95 and blueVita Coconut9 remain separate. Classifier has104 SKU + background, not105 SKU.

## Development validation (not fresh field acceptance)
129 original images,1169 confirmed clear products. IoU>=.50 AND correct SKU required. Same labels/ignore policy and denominator as previous versions.
Correct1106, wrong21, miss42, extra false detections46.
SKU recall94.610778%, precision94.288150%, F194.449189%.
All104 per-class correct counts and per-class precision checked against previous quality-filter baseline; no decline in selected development result.
Validation has been reused for checkpoint and global-policy selection; do not claim fresh field accuracy or98% without new testing. Labels are API-reviewed with assistant sampling, not human gold.

## Data and training
PhysicalGPU6 of100 server only. Native YOLO:8epochs freeze19 then8epochs freeze10, low LR with all104 replay and frozen featureBN running statistics.
Actual full-head train frames: 2603. New accepted real head images: 295 from186 fresh TRAIN episodes and43 scenes. Unique train files including104 reference crops and32 empty-wall patches: 2739.
Classifier train crops: 15048, including1742 new reviewed GT crops and3308 real TRAIN detector-ROI crops. They are crops, not new full images.
Classifier8epochs, old-teacher distillation, mild bbox jitter, no mirroring/center crop. Box-quality model10epochs on TRAIN-only synthetic boundary variants with source-episode internal holdout. Selected release may reuse an earlier detector/classifier if a new checkpoint regressed; exact chosen sources are in release_receipt.json.

## Run
Install/use the tested environment listed in environment_versions.json. No API key or network inference is needed.
python infer_head104_precision.py --model-dir . --source /path/to/head_images --output /path/to/predictions --device cuda:0
Keep this entire directory together. It is not a single replacement YOLO.pt file. JSON detections and annotated JPEG images are written for each input image.
This reports head-camera recognition only, not wrist empty-gripper accuracy or mechanical grasp success.
Existing weights and live robot/model services are not overwritten.

Additional trial:4epochs adapting late featureBN statistics with momentum0.01, recent-head training-cohort extra replay. Its checkpoints were compared but only a passing selected pipeline is delivered.
