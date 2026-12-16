91.30% recall candidate,2026-11-22
This is the candidate specifically requested for testing, not a production replacement.
Original validation labels: newer cohort147/161=91.30%; overall1111/1169=95.04%; extra false detections52.
The original4 regression classes are Aojiru,FoldCup,Panda Toy,Dr Pepper Soda.
These metrics refer to the COMPLETE YOLO+SKU-classifier+quality-filter pipeline. Running the bare.pt produces different results.
Run from this folder:
python infer_head104_91_candidate.py --model-dir . --source /absolute/images --output /absolute/predictions --device cuda:0
Python3.10,PyTorch2.10.0,TorchVision0.25.0,Ultralytics8.4.90,OpenCV. No online API required.
Source100 checkpoint:
/home/liguanli/wrist104_20261109/head104_recent_focus_20261122/runs/recent_neck/weights/reviewed_epoch04.pt
Source classifier:
/home/liguanli/wrist104_20261109/head104_recent_focus_20261122/classifier_runs/last.pth
