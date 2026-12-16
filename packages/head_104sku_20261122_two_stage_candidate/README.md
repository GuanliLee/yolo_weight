# Head104 two-stage candidate, 2026-11-22

This is a complete image-only inference package, not a new single YOLO checkpoint.
Detector: native Ultralytics YOLO26m104; second stage: torchvision EfficientNet-B0,104 SKU + background.
SKU IDs0..103 are unchanged. WhiteVita Extra Coconut95 and blueVita Coconut9 remain separate.

## Measured development validation
129 original images,1169 known clear GT instances. Same fixed labels and ignore rules as before.
Correct: 1103; wrong SKU: 21; misses: 45; extra false detections: 54.
SKU recall: 94.354149%; precision: 93.633277%; F1: 93.992331%.
GT-crop-only classifier accuracy: 98.203593%; this is NOT whole-image accuracy.
This validation set was used for training selection and bounded global policy selection. It is NOT a fresh field acceptance test.
Labels were independently API-reviewed with assistant visual sampling; not a human gold standard.
Background classifier training uses640 verified empty-wall patches. Real closed-empty-gripper performance requires separate wrist-camera testing.

## Inference
Dependencies: Python3.10, torch2.10.0, torchvision0.25.0, ultralytics8.4.90, opencv-python, numpy.
The training machine uses CUDA12.8. GPU recommended. No online/API credentials required.
python infer_pipeline.py --model-dir . --source /path/to/head_images --output /path/to/predictions --device cuda:0

Optional recall-priority mode: recall 95.722840%, precision 90.754258%; more false detections than balanced default.
python infer_pipeline.py --model-dir . --config inference_config_recall_priority.json --source /path/to/head_images --output /path/to/predictions --device cuda:0

Training:100 server physicalGPU6.9998 crop samples (9358 product +640 background), capped at3 examples per SKU/source episode;14 epochs (2 classifier warmup,12 full fine-tuning). Crop padding preserves whole packaging; no mirror/center crop.
Do not load classifier.pth through YOLO. Use infer_pipeline.py and both supplied weights.
The original headV1, headfocus candidate, wristR and live services have not been overwritten.
