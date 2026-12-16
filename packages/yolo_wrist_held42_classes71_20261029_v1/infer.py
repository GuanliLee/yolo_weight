#!/usr/bin/env python3
"""Run image-only, instantaneous held-object selection for wrist images or videos."""
import argparse
import json
from pathlib import Path

from box_filter import filter_boxes
from held_selector import select_held

ROOT = Path(__file__).resolve().parent
WEIGHT_NAME = "yolo_wrist_held42_classes71_20261029_v1.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Image, image directory, or video path")
    parser.add_argument("--weights", default=str(ROOT.parent / WEIGHT_NAME))
    parser.add_argument("--device", default="cpu", help="cpu or an allocated GPU index")
    parser.add_argument("--output", default="predictions_wrist_held42")
    args = parser.parse_args()

    import cv2
    from ultralytics import YOLO

    model = YOLO(args.weights)
    expected = {int(k): v for k, v in json.loads((ROOT / "classes.json").read_text(encoding="utf-8")).items()}
    active = {int(k): v for k, v in json.loads((ROOT / "sku42.json").read_text(encoding="utf-8")).items()}
    if model.task != "detect" or model.names != expected:
        raise RuntimeError("Weight task/class mapping does not match this package")
    if len(active) != 42 or any(expected.get(k) != v for k, v in active.items()):
        raise RuntimeError("Active SKU mapping does not match the 71-class model")
    config = json.loads((ROOT / "inference_config.json").read_text(encoding="utf-8"))
    box_config = json.loads((ROOT / "box_filter_config.json").read_text(encoding="utf-8"))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = model.predict(source=args.source, device=args.device, classes=sorted(active),
                            stream=True, verbose=False, **config)
    for index, result in enumerate(results):
        height, width = result.orig_shape
        raw = [{"class_id": int(b.cls.item()), "confidence": float(b.conf.item()),
                "xyxy": b.xyxy[0].cpu().tolist()} for b in result.boxes]
        filtered, _ = filter_boxes(raw, {**box_config, "image_size": [width, height]})
        chosen = select_held(filtered, width, height)
        if chosen is not None:
            chosen = {**chosen, "name": active[chosen["class_id"]]}
        record = {"source": str(result.path), "result_index": index,
                  "mode": "instantaneous_image_only", "instantaneous": chosen,
                  "raw_detection_count": len(raw), "filtered_detections": filtered}
        stem = f"{Path(result.path).stem}_{index:06d}"
        (output / (stem + ".json")).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        overlay = result.orig_img.copy()
        if chosen is not None:
            x1, y1, x2, y2 = map(round, chosen["xyxy"])
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(overlay, f"{chosen['name']} {chosen['confidence']:.2f}",
                        (max(0, x1), max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 220, 0), 2)
        if not cv2.imwrite(str(output / (stem + ".jpg")), overlay):
            raise RuntimeError("Failed to write prediction image")
        print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
