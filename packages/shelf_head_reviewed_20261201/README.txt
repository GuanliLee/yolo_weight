104-SKU real head YOLO candidate, 2026-12-01
Pure YOLO26m. No extra classifier or API needed at inference.
Checkpoint: blend_e01_a025
Server weight: /opt/shared_assets/ligl/yolo_shelf104_reviewed_20261201/models/yolo26m_head_104sku_20261201_reviewed_candidate.pt
SHA256: 3d39b2721ddfe1bd9684809f1020ca769286f855e7a2513fb2413801418aa9d5
Eligible to replace old according to validation gates: True
Old source weight was backed up and remains unchanged.
Use training_report.html and evaluation_summary.json for measured results and limitations.
Environment: Ultralytics 8.4.90, PyTorch 2.10.0+cu128.
Run: python predict.py --weights yolo26m_head_104sku_20261201_reviewed_candidate.pt --source image.jpg --output prediction --device 0
The annotated photo is TRAIN only, excluded from all reported accuracy denominators.
