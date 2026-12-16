R_quarter / YOLO26m / 104 SKU wrist recognition
Uploaded: 2026-11-20
Weight on 101: /srv/projects/shared/yolo_weight/yolo26m_wrist_104sku_20261120_itoen_ginger_r_best.pt
Support directory: /srv/projects/shared/yolo_weight/wrist_104sku_20261120_itoen_ginger_r
Source on 100: /home/liguanli/wrist104_20261109/v7_clear104_20261111/round_p_itoen_ginger_20261120/release_itoen_ginger_r_20261120/yolo26m_wrist_104sku_20261120_itoen_ginger_r_best.pt

Purpose: wrist close-range SKU detection, including the object held by the gripper.
104 training classes; 8984 actual training images; 1759 fixed validation images.
White box: Vita Extra Coconut. Blue box: Vita Coconut.

Recorded validation: 1475/1549 positive images correct (95.22%).
Recorded field replay: 448/510 target-hand cases correct (87.84%), original 7-frame policy.
Empty validation false positives: 15/210. Itoen validation: 19/23. Ginger Ale: 14/18.
Compared with P4_mix, one Itoen validation miss is fixed, at confidence 0.258,
close to the 0.25 threshold. No new formerly correct examples become incorrect
in the fixed validation and field checks. Main Itoen-to-Ginger errors remain.
This is a small incremental test candidate, not an independent acceptance result.
Validation covers 103 classes (no Schweppes C); replay covers 84 and has no Ginger target.
API labels: gpt-6.1-sol plus assistant review, not human gold.

Use an existing compatible environment: ultralytics==8.4.90.
Image inference:
python /srv/projects/shared/yolo_weight/wrist_104sku_20261120_itoen_ginger_r/infer.py --source /path/to/test.jpg --device 0
Video inference:
python /srv/projects/shared/yolo_weight/wrist_104sku_20261120_itoen_ginger_r/infer.py --source /path/to/test.mp4 --device 0
CPU: change --device 0 to --device cpu.
Settings: imgsz=640 conf=0.25 iou=0.45 rect=False end2end=False max_det=100.
The script runs frame-by-frame YOLO; the 7-frame field fusion policy is not included.
Results are saved under ./runs/wrist104_r/predict (incremented if it exists).

Open wrist_itoen_ginger_r_20261120.html directly; it is self-contained and needs no login.
The report contains original detections, new training examples and evaluation limitations.
No service is activated and no existing weight is replaced by this upload.
