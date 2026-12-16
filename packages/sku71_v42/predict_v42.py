#!/usr/bin/env python3
"""Run the SKU71 v42 detector and apply its required box post-processing."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT.parent / "best71_v42.pt"
CLASSES = ROOT / "classes.json"
POSTPROCESS = ROOT / "postprocess.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def transform_box(
    box: list[float], class_id: int, camera: str, config: dict[str, Any], width: int, height: int
) -> list[float]:
    x1, y1, x2, y2 = box
    box_width, box_height = x2 - x1, y2 - y1
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2

    scale = float(config.get("class_box_scale", {}).get(str(class_id), 1.0))
    box_width *= scale
    box_height *= scale

    geometry = config.get("class_camera_geometry", {}).get(f"{class_id}:{camera}")
    if geometry:
        center_x += float(geometry["shift_x_widths"]) * box_width
        center_y += float(geometry["shift_y_heights"]) * box_height
        box_width *= float(geometry["scale_x"])
        box_height *= float(geometry["scale_y"])

    return [
        max(0.0, center_x - box_width / 2),
        max(0.0, center_y - box_height / 2),
        min(float(width), center_x + box_width / 2),
        min(float(height), center_y + box_height / 2),
    ]


def requested_classes(values: list[str], names: dict[int, str]) -> list[int] | None:
    if not values:
        return None
    by_name = {name.casefold(): class_id for class_id, name in names.items()}
    selected: list[int] = []
    for value in values:
        if value.isdigit() and int(value) in names:
            class_id = int(value)
        else:
            class_id = by_name.get(value.casefold(), -1)
        if class_id not in names:
            raise ValueError(f"unknown target {value!r}; see classes.json or classes.csv")
        if class_id not in selected:
            selected.append(class_id)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument(
        "--camera", required=True, choices=("head", "left", "right"),
        help="Camera/view name. Required by the calibrated post-processing.",
    )
    parser.add_argument(
        "--target", action="append", default=[],
        help="English product name or class ID; repeat for multiple products. Omit to detect all 71 classes.",
    )
    parser.add_argument("--device", default=None, help="Ultralytics device, for example 0 or cpu; default is automatic")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=100)
    parser.add_argument("--output", help="Optional output JSON path")
    parser.add_argument("--overlay", help="Optional output image path with boxes drawn")
    args = parser.parse_args()

    from PIL import Image, ImageDraw
    import torch
    from ultralytics import YOLO

    names = {int(key): value for key, value in json.loads(CLASSES.read_text(encoding="utf-8")).items()}
    config = json.loads(POSTPROCESS.read_text(encoding="utf-8"))
    actual_hash = sha256(WEIGHTS)
    expected_hash = str(config["base_weights_sha256"])
    if actual_hash != expected_hash:
        raise RuntimeError(f"weight hash mismatch: expected {expected_hash}, got {actual_hash}")

    selected = requested_classes(args.target, names)
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(WEIGHTS))
    results = model.predict(
        source=args.image,
        device=device,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        classes=selected,
        max_det=args.max_det,
        end2end=False,
        rect=False,
        verbose=False,
    )
    if len(results) != 1:
        raise RuntimeError("predict_v42.py accepts one image per invocation")

    result = results[0]
    height, width = map(int, result.orig_shape)
    detections: list[dict[str, Any]] = []
    if result.boxes is not None:
        boxes = result.boxes.xyxy.detach().cpu().tolist()
        classes = result.boxes.cls.detach().cpu().tolist()
        confidences = result.boxes.conf.detach().cpu().tolist()
        for detection_id, (box, raw_class_id, confidence) in enumerate(zip(boxes, classes, confidences)):
            class_id = int(raw_class_id)
            calibrated = transform_box(box, class_id, args.camera, config, width, height)
            x1, y1, x2, y2 = calibrated
            detections.append({
                "detection_id": detection_id,
                "class_id": class_id,
                "class_name": names[class_id],
                "confidence": round(float(confidence), 6),
                "bbox": {
                    "x_min": round(x1, 2), "y_min": round(y1, 2),
                    "x_max": round(x2, 2), "y_max": round(y2, 2),
                    "width": round(x2 - x1, 2), "height": round(y2 - y1, 2),
                },
                "center": {"x": round((x1 + x2) / 2, 2), "y": round((y1 + y2) / 2, 2)},
            })

    payload = {
        "ok": True,
        "model": "sku71_best_v42",
        "weights_sha256": actual_hash,
        "camera": args.camera,
        "image": {"path": str(Path(args.image).resolve()), "width": width, "height": height},
        "targets": [names[class_id] for class_id in selected] if selected is not None else "all",
        "count": len(detections),
        "detections": detections,
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)

    if args.overlay:
        image = Image.open(args.image).convert("RGB")
        draw = ImageDraw.Draw(image)
        for row in detections:
            box = row["bbox"]
            xyxy = [box["x_min"], box["y_min"], box["x_max"], box["y_max"]]
            draw.rectangle(xyxy, outline=(0, 255, 80), width=3)
            draw.text(
                (box["x_min"] + 2, max(0, box["y_min"] - 14)),
                f"{row['class_id']} {row['class_name']} {row['confidence']:.2f}",
                fill=(0, 255, 80),
            )
        image.save(args.overlay)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
