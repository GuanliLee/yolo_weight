"""Run the wrist R detector using the weight inventory packaged with this repo."""
import argparse
import json
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
DEFAULT_WEIGHT = PACKAGE.parents[1] / 'weights' / 'wrist' / 'yolo26m_wrist_104sku_20261120_itoen_ginger_r.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHT)
    parser.add_argument('--device', default='0')
    parser.add_argument('--output', default='./runs/wrist104_r')
    args = parser.parse_args()

    from ultralytics import YOLO

    settings = json.loads((PACKAGE / 'inference_config.json').read_text(encoding='utf-8'))
    detector = YOLO(str(args.weights))
    results = detector.predict(source=args.source, device=args.device, **settings,
                               save=True, save_txt=True, save_conf=True, project=args.output,
                               name='predict', exist_ok=False, stream=True)
    for result in results:
        detections = [
            {'class_id': int(category), 'name': result.names[int(category)],
             'confidence': round(float(score), 4)}
            for category, score in zip(result.boxes.cls.cpu(), result.boxes.conf.cpu())
        ]
        print(json.dumps({'source': result.path, 'detections': detections}, ensure_ascii=False))


if __name__ == '__main__':
    main()
