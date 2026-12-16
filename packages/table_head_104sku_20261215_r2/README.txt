104-SKU tabletop head-camera inference
=======================================
Original 40 frames: 106/116 correct, 3 wrong, 7 missed, 3 extra predictions.
Additional 19 frames: 59/63 correct, 1 wrong, 3 missed, 5 extra predictions.

The configuration loads both weights from this directory and preserves the
evaluated thresholds. Bounding boxes are in original-image pixel coordinates.
The included sample was taken from the fixed tabletop test.

Run on server 101:
  cd /srv/projects/shared/yolo_weight/table_head_104sku_20261215_r2 && ./.venv/bin/python infer_tabletop.py sample.jpg

Replace sample.jpg with another tabletop head-camera image for inference.
