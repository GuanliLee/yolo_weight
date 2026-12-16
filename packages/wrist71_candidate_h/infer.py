#!/usr/bin/env python3
"""Run the 71-class Candidate H wrist detector with the deployed API defaults."""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    config = json.loads((ROOT / 'inference_config.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='Image, image directory, or video path')
    parser.add_argument('--weights', default=str(ROOT.parent / 'wrist71_candidate_h_20261020_best.pt'))
    parser.add_argument('--device', default='0', help='GPU index or cpu')
    parser.add_argument('--conf', type=float, default=config['conf'])
    parser.add_argument('--iou', type=float, default=config['iou'])
    parser.add_argument('--imgsz', type=int, default=config['imgsz'])
    parser.add_argument('--output', default='predictions_candidate_h')
    args = parser.parse_args()

    model = YOLO(args.weights)
    expected = {int(k): v for k, v in json.loads((ROOT / 'classes.json').read_text(encoding='utf-8')).items()}
    if model.task != 'detect' or model.names != expected:
        raise RuntimeError('Weight task/class mapping does not match this handoff package')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = model.predict(source=args.source, imgsz=args.imgsz, conf=args.conf,
                            iou=args.iou, device=args.device, stream=True, verbose=False)
    for index, result in enumerate(results):
        stem = f'{Path(result.path).stem}_{index:06d}'
        result.save(filename=str(output / (stem + '.jpg')))
        raw = result.to_json()
        (output / (stem + '.json')).write_text(raw + '\n', encoding='utf-8')
        print(raw)


if __name__ == '__main__':
    main()
