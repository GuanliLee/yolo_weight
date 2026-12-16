# Wrist YOLO 104 SKU Candidate

Model: `yolo26m_wrist_held_104sku_20261113_e3_candidate.pt`

Path: `/srv/projects/shared/yolo_weight/yolo26m_wrist_held_104sku_20261113_e3_candidate.pt`

Purpose: 104-class wrist-camera recognition after the gripper closes and lifts a product. This is an evaluation candidate, not an approved production replacement.

SHA-256: `1e04714b7632f2415004ac48a33d6eecf629f2af985bc4c1a68dc839fa56a9ad`

Evaluation: fixed 1,657-image development set; 1,404/1,463 held-object images correct (95.97%), 37 wrong-class, 22 missed; 2/194 empty-gripper false positives (1.03%). Labels were model-assisted reviewed, not human gold labels. Full report: `wrist104_delivery_report_20261113.md` in the local delivery bundle.

Basic single-image inference (requires a compatible Ultralytics environment):

```bash
yolo predict model=/srv/projects/shared/yolo_weight/yolo26m_wrist_held_104sku_20261113_e3_candidate.pt source=/path/to/test.jpg imgsz=640 conf=0.25
```

Use the existing wrist inference pipeline for robot deployment so its camera crop, timing, confidence policy, and class mapping stay consistent. Focused remaining cases: white Vita Extra Coconut confusion and empty-gripper false positives. Keep the previous approved weight available for rollback.

