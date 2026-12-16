Isaac simulation adaptation of the existing104-SKU YOLO26m,2026-11-24
Weight: yolo26m_isaac_104sku_20261124_finetune_best.pt
Run:
yolo predict model=yolo26m_isaac_104sku_20261124_finetune_best.pt source=/absolute/images imgsz=1280 conf=0.25 iou=0.45 end2end=False max_det=200 device=0
Class IDs/names remain the original104-SKU map. The simulation dataset contains24 of104 classes. Fine-tuning uses old104-class image replay and frozen-teacher consistency on old images; no API or teacher is needed at inference.
Simulation evaluation uses original full images and scores clear foreground objects in the main shelf top3 rows only. Adjacent right shelves and deeply occluded rear stock are outside this scoring scope. Original104-class validation is scored separately.
Labels: gpt-6.1-sol API, assistant-reviewed ambiguous front/rear cases, and geometric transfer between nearby training views; not human-gold ground truth.
Simulation train/val/test are split by layout; held-out test is evaluated only after checkpoint selection. Refer to metric JSON files for measured retention and errors;104 outputs do not imply104 categories have simulation training examples.
Environment: Python3.10,PyTorch2.10.0+cu128,Ultralytics8.4.90.

Simulation inference size was selected on validation between960 and1280. Original104-class retention validation is always at960 for both weights.
