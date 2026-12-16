"""Single-pass YOLO detection, with optional tabletop YOLO crop verification."""
from pathlib import Path

import cv2
from ultralytics import YOLO


def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1]);return inter/max(1e-9,area(a)+area(b)-inter)

PAIRS = {
    'Danisa Cookies': ['Fruit Roll-ups'], 'Fruit Roll-ups': ['Danisa Cookies'],
    'Ganten': ['Spindrift Lemon', 'Vita Extra Coconut', 'Cestbon', 'Nongfu Spring'],
    'Cestbon': ['Ganten', 'Nongfu Spring'], 'Lays Barbecue': ['Tropicana', 'Lays Original', 'Lays Cucumber'],
    'Lays Cucumber': ['Tropicana', 'Lays Original', 'Lays Barbecue'],
    'Arizona Mango': ['Monster Blue', 'Arizona Raspberry Tea', 'Arizona Watermelon'],
    'Arizona Watermelon': ['Arizona Raspberry Tea', 'Arizona Fruit Punch', 'Arizona Mango'],
    'Pocky Chocolate': ['MM Red', 'LOT100 Mixed Fruit'], 'LOT100 Mixed Fruit': ['Pocky Chocolate', 'MM Red'],
    'Minute Maid Peach': ['Izze Orange', 'Tropicana'], 'Arizona Fruit Punch': ['Arizona Watermelon'],
}

def crop(image, bbox, padding, dx=0., dy=0.):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox
    w, h = x2-x1, y2-y1
    x1 = max(0, int((x1 - padding*w + dx*w) * width))
    y1 = max(0, int((y1 - padding*h + dy*h) * height))
    x2 = min(width, int((x2 + padding*w + dx*w) * width))
    y2 = min(height, int((y2 + padding*h + dy*h) * height))
    return image[y1:y2, x1:x2], (x1/width, y1/height, x2/width, y2/height)


DETECTION_ARGS = dict(conf=.015, iou=.45, rect=False, end2end=False,
                      agnostic_nms=True, max_det=180, verbose=False)


def unpack(result, x0=0, y0=0):
    return [
        dict(bbox=[p[0]+x0,p[1]+y0,p[2]+x0,p[3]+y0], class_id=int(p[-1]), confidence=p[-2])
        for p in result.boxes.data.cpu().tolist()
    ]


def full_frames(detector, rows, device=0):
    results = {}
    for start in range(0, len(rows), 10):
        batch = rows[start:start+10]
        raw = detector.predict([row['original_image'] for row in batch], imgsz=960, device=device, **DETECTION_ARGS)
        results.update({row['id']: unpack(pred) for row, pred in zip(batch, raw)})
    return results


def tile_frames(detector, rows, device=0):
    results = {}
    for row in rows:
        frame = cv2.imread(row['original_image'])
        height, width = frame.shape[:2]
        ymin = int(height*.20)
        windows = [(0, int(width*.66)), (int(width*.34), width)]
        images = [frame[ymin:, left:right] for left, right in windows]
        raw = detector.predict(images, imgsz=832, device=device, **DETECTION_ARGS)
        outputs = []
        for (left, right), prediction in zip(windows, raw):
            for box in unpack(prediction, left, ymin):
                x1, y1, x2, _ = box['bbox']
                # Internal tile seams can produce a clipped second copy of a whole product.
                if (left > 0 and x1-left < 5) or (right < width and right-x2 < 5) or y1-ymin < 4:
                    continue
                outputs.append(box)
        results[row['id']] = outputs
    return results


def overlap(a, b):
    return iou(a['bbox'], b['bbox'])


def proposals(primary, tiles):
    pool = [{**row, 'tiled': False} for row in primary]
    for row in sorted(tiles, key=lambda p: -p['confidence']):
        hit = next((p for p in pool if overlap(p, row) >= .53), None)
        if hit is not None:
            hit['tile_support'] = max(row['confidence'], hit.get('tile_support', 0.))
        elif row['confidence'] >= .045:
            pool.append({**row, 'tiled': True})
    return pool


def verification(classifier, rows, main, tiles, device=0):
    patches, lookup = [], []
    answer = {}
    for row in rows:
        picture = cv2.imread(row['original_image'])
        h, w = picture.shape[:2]
        detections = proposals(main[row['id']], tiles.get(row['id'], []))
        answer[row['id']] = detections
        for box in detections:
            x1, y1, x2, y2 = box['bbox']
            if min(x2-x1, y2-y1) < 17:
                continue
            patch, _ = crop(picture, (x1/w,y1/h,x2/w,y2/h), .16)
            if min(patch.shape[:2]) < 16:
                continue
            patches.append(patch)
            lookup.append(box)
    for start in range(0, len(patches), 64):
        outputs = classifier.predict(patches[start:start+64], imgsz=224, device=device, verbose=False)
        for box, result in zip(lookup[start:start+64], outputs):
            probs = result.probs.top5
            box['refined'] = [
                [int(result.names[i].split('_')[-1]) if result.names[i].startswith('sku_') else -1,
                 float(result.probs.data[i])]
                for i in probs
            ]
    return answer


def suppress_nested(a, b, limit):
    if limit is None:
        return False
    x1, y1, x2, y2 = a['bbox']
    p1, q1, p2, q2 = b['bbox']
    area = max(0., min(x2,p2)-max(x1,p1)) * max(0.,min(y2,q2)-max(y1,q1))
    smaller = min((x2-x1)*(y2-y1),(p2-p1)*(q2-q1))
    if smaller <= 0 or area/smaller < limit:
        return False
    # Two output boxes containing nearly the same item should not both count.
    # Keep different plausible SKUs unless the weaker box is very low-confidence.
    return a['class_id']==b['class_id'] or (
        a['detector_confidence'] < .30 and b['detector_confidence'] >= .40
    )


def apply_policy(predictions, names, *, main_conf, switch_conf, rescue_conf, tiles,
                 containment=None, min_rescue_raw=.035):
    accepted = []
    for p in predictions:
        raw = p['confidence']
        tiled = p['tiled']
        if tiled and not tiles:
            continue
        category = p['class_id']
        top = p.get('refined', [])
        can_switch = False
        recover = False
        if top:
            alternative, probability = top[0]
            difference = probability - top[1][1] if len(top) > 1 else probability
            known_pair = (
                alternative in names and names[category] in PAIRS.get(names[alternative], [])
            )
            can_switch = alternative != category and alternative >= 0 and difference >= .20 and (
                (known_pair and probability >= switch_conf)
                or (raw < .22 and probability >= max(.92, switch_conf+.08))
            )
            recover = alternative >= 0 and difference >= .34 and probability >= rescue_conf and (
                raw >= min_rescue_raw or (tiles and p.get('tile_support', 0) >= .07)
            )
            if can_switch:
                category = alternative
            if (tiled or raw < main_conf) and recover:
                category = alternative
        if (tiled or raw < main_conf) and not recover:
            continue
        score = top[0][1] if top and (can_switch or tiled or raw < main_conf) else raw
        accepted.append({
            'class_id': category, 'bbox': p['bbox'], 'confidence': score,
            'detector_confidence': raw, 'tiled': tiled, 'verified': can_switch or recover,
        })
    # Strong whole-frame proposals keep priority over 2nd-view rescues.
    accepted.sort(key=lambda p: (not p['tiled'], p['detector_confidence'] >= main_conf, p['confidence']),
                  reverse=True)
    kept = []
    for p in accepted:
        if any(overlap(p, q) >= (.47 if p['class_id'] == q['class_id'] else .61)
               or suppress_nested(p, q, containment) for q in kept):
            continue
        kept.append(p)
    return kept


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description='Recognize the tabletop SKUs in one head-camera image.')
    parser.add_argument('image', type=Path)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parent/'tabletop_inference_config.json')
    parser.add_argument("--device", default="cpu", help="CPU or a visible CUDA device")
    args = parser.parse_args()
    config_path = args.config.resolve(strict=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if args.device == "cpu":
        import torch
        torch.set_num_threads(4)
    path = args.image.resolve(strict=True)
    row = {'id':'image', 'original_image':str(path)}
    detector = YOLO(str(config_path.parent / config['recommended_detector']))
    result = full_frames(detector,[row],device=args.device)
    policy = config['winner']['policy']
    if policy:
        verifier = YOLO(str(config_path.parent / config['classification_weight']))
        tiled = tile_frames(detector,[row],device=args.device) if policy['tiles'] else {}
        review = verification(verifier,[row],result,tiled,device=args.device)
        detections = apply_policy(review['image'], detector.names, **policy)
    else:
        detections = [item for item in result['image'] if item['confidence'] >= .10]
    print(json.dumps([
        {**item,'sku':detector.names[item['class_id']]} for item in detections
    ],ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
