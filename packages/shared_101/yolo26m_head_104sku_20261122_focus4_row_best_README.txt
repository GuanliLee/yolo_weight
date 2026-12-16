Head-camera 104-SKU focus4 candidate, 2026-11-22
New main YOLO weight: yolo26m_head_104sku_20261122_focus4_row_best.pt
Main detector was trained on physical GPU6, server100. Only Aojiru, FoldCup, Panda Toy and Dr Pepper class-output rows were trainable; all remaining parameters and the other100 class rows stayed bitwise unchanged.
Full pipeline adds SKU classification, box-quality filtering, and confirmed legacy proposals for Aojiru/FoldCup/Panda Toy only. Full-pipeline metrics are NOT the metrics of the bare .pt.
Run complete pipeline:
python infer_head104_retention.py --model-dir . --source /absolute/images --output /absolute/predictions --device cuda:0
Bare YOLO example:
yolo predict model=yolo26m_head_104sku_20261122_focus4_row_best.pt source=/absolute/images imgsz=960 conf=0.25 iou=0.45 end2end=False device=0
Keep the teacher subfolder for complete-pipeline inference. No online API is required.
Environment: Python3.10,PyTorch2.10.0,TorchVision0.25.0,Ultralytics8.4.90,OpenCV.
Validation reuses129 development images/1169 objects. All models are rescored on identical reviewed v2 labels. Label corrections are reported separately from model gains; this is not independent field98% acceptance.
