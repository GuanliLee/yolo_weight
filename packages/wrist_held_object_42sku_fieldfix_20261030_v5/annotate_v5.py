"""Reuse the project's configured vision annotator, without task hints or detector predictions."""
import base64
import collections
import concurrent.futures
import json
import os
from pathlib import Path
import time
import urllib.request
from urllib.parse import urlsplit

ROOT = Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v5')
BASE = Path('/opt/shared_assets/ligl/wrist42_held_20261029')
CONFIG = Path('/opt/shared_assets/ligl/wrist42_training_20261027/source/api_config.json')
RULES = '''Annotate the ACTUAL item physically held by the gripper in each CURRENT wrist image.
This is ground-truth preparation for held-object recognition, not shelf inventory. The source task/requested SKU and all detector predictions are withheld. Never infer class from intended task, shelf position or background objects.
Judge PHYSICAL HOLD separately at every current frame. An object still on the shelf between widely OPEN fingers, before physical contact, is NOT held, even if a later image shows a successful grasp. Do not project later grasp success backward in time. For an empty open gripper return presence=empty, class_id=-1, bbox=[]; if contact cannot be established return presence=uncertain, identity_reliable=false. Merely being centered between the fingers does not establish a grasp.
Use visible text, packaging, the reference atlas, and physical continuity in this same-grasp bundle. The earlier context images can show the package front before rotation; identity may transfer only when the same physical object is unambiguously continuous. If uncertain, class_id=-1, identity_reliable=false. An empty gripper is presence=empty; never label a shelf/background product as held.
Ontology uses the original 71-class IDs; only the supplied 42 active IDs are allowed. Reference panels marked TRAIN are appearance examples, not perfect catalog proof. Pay particular attention to Tropicana (use the reference package and visible brand text; do not infer flavour from an orange cap alone), Daily C Orange Juice (a different SKU), PandaTowel (green panda gift box), LuckyTowel (orange/red 大吉 gift package with a white towel), KeyCleanTool (tall white Multifunctional Cleaning Brush carton), ClipLight (white MINI CLIP LIGHT carton with curved lamp drawing), Lays Original (yellow/orange tube), Lays Cucumber (green cucumber tube). Also distinguish AD Calcium Milk (white bottle with green Wahaha label) from Sprite; WeatherClock green box from PandaTowel; KeyCleanTool product diagram from RoseSachet; HandFan from FoldCup; LOT100 candy bag from Pocky. A single-frame view of only a generic can top or shared brand logo is identity-unreliable unless the same object is unambiguously continuous from earlier context. White carton backs alone are not sufficient to tell KeyCleanTool from ClipLight unless continuity is clear. PandaTowel and LuckyTowel must not be confused with toys, rose sachet or other gift boxes.
Distinguish Nongfu Spring bottled-water package variants from Cestbon and Ganten using readable branding in current or continuous earlier views; a generic white cap alone is not a reliable brand label. Distinguish Minute Maid Peach pink/yellow packaging from Daily C Orange Juice, Robuk coffee and Tropicana. A crushed ClipLight carton can still be physically held. Never label a visibly empty gripper with a product on the shelf. Return one tight box around the VISIBLE held product in each CURRENT original image; exclude fingers and background. Normalized coordinates 0..1000 [xmin,ymin,xmax,ymax], never invent off-image extent. Partial image truncation is normal, but severe blur or tiny unidentifiable patches must be marked severe_visibility_problem=true. If visible held extent is known but identity is uncertain, return its box and class_id=-1. Provide concise visual evidence and describe the view. Do not annotate the reference or context images. Do not invent confident labels merely to complete a class quota.'''


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def image(path):
    return {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,'+base64.b64encode(path.read_bytes()).decode(), 'detail': 'high'}


def call(job):
    vid, anchors = job
    outpath = ROOT/'review/annotations'/(vid+'.json')
    if outpath.exists():
        return {'view_id': vid, 'cached': True, 'anchors': len(anchors)}
    keys = [f'current_{i}' for i in range(len(anchors))]
    schema = {'type': 'object', 'properties': {k: ITEM for k in keys}, 'required': keys, 'additionalProperties': False}
    content = [{'type': 'input_text', 'text': RULES+'\nActive SKU ontology: '+json.dumps(NAMES)+'\nReference atlas follows.'}]
    content.extend(image(p) for p in ATLAS)
    for context in CONTEXTS[vid]:
        content.extend([{'type': 'input_text', 'text': 'PRECEDING context, frame '+str(context['frame_index'])+'; do not label this image.'}, image(ROOT/context['image_rel'])])
    for key, row in zip(keys, anchors):
        content.extend([{'type': 'input_text', 'text': key+' CURRENT, frame '+str(row['frame_index'])+'. Return a box on this image only. No requested SKU or prediction is supplied.'}, image(ROOT/row['image_rel'])])
    payload = {'model': CFG['model'], 'store': False, 'input': [{'role': 'user', 'content': content}],
               'reasoning': {'effort': 'low'}, 'max_output_tokens': 4500,
               'text': {'format': {'type': 'json_schema', 'name': 'held_focus_ground_truth', 'strict': True, 'schema': schema}}}
    request = urllib.request.Request(CFG['base_url'].rstrip('/')+'/responses', data=json.dumps(payload).encode(),
                                     headers={'Authorization': 'Bearer '+KEY, 'Content-Type': 'application/json'})
    for attempt in range(3):
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=180) as f:
                response = json.load(f)
            if response.get('status') not in [None, 'completed']:
                raise RuntimeError('Incomplete annotation response')
            text = '\n'.join(c.get('text', '') for o in response.get('output', []) for c in o.get('content', []) if c.get('type') == 'output_text')
            values = json.loads(text)
            assert set(values) == set(keys)
            records = []
            for key, row in zip(keys, anchors):
                q = values[key]
                box = q['bbox']
                assert len(box) in [0, 4]
                if box:
                    assert 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000
                if q['presence'] == 'empty':
                    assert not box and q['class_id'] == -1
                if q['identity_reliable'] and q['presence']=='held':
                    assert q['class_id'] in NAMES
                records.append({'frame_id': row['frame_id'], 'image_rel': row['image_rel'], 'split': row['split'],
                                'source_group': row['source_group'], 'frame_index': row['frame_index'],
                                'image_sha256': row['sha256'], 'annotation': q})
            write(outpath, {'view_id': vid, 'records': records, 'annotation_method': 'independent_vision_model_with_same_grasp_context',
                            'model': response.get('model', CFG['model']), 'usage': response.get('usage'),
                            'expected_sku_supplied': False, 'detector_predictions_supplied': False,
                            'human_gold_standard': False})
            return {'view_id': vid, 'anchors': len(anchors), 'reliable': sum(q['annotation']['identity_reliable'] and not q['annotation']['severe_visibility_problem'] for q in records)}
        except Exception as exc:
            if attempt == 2:
                raise
            time.sleep(30*(attempt+1) if getattr(exc, "code", None)==429 else 2+attempt*3)


if __name__ == '__main__':
    import fcntl
    _lock = (ROOT/'runtime/annotation_worker.lock').open('a')
    fcntl.flock(_lock, fcntl.LOCK_EX)
    CFG = json.loads(CONFIG.read_text())
    if os.environ.get('FOCUS_ANNOTATION_PROXY_ORIGIN'):
        CFG['base_url'] = os.environ['FOCUS_ANNOTATION_PROXY_ORIGIN'].rstrip('/')+urlsplit(CFG['base_url']).path
    KEY = Path(CFG['key_file']).read_text().strip()
    NAMES = {int(k): v for k, v in json.loads((BASE/'source/sku42.json').read_text()).items()}
    ATLAS = sorted((ROOT/'review/reference_atlas').glob('compact_atlas_*.jpg'))
    assert len(ATLAS) == 2
    CONTEXTS = json.loads((ROOT/'manifests/context.json').read_text())
    ITEM = {'type': 'object', 'properties': {
        'presence': {'type': 'string', 'enum': ['held', 'empty', 'uncertain']},
        'class_id': {'type': 'integer', 'enum': [-1]+sorted(NAMES)},
        'bbox': {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 0, 'maxItems': 4},
        'identity_reliable': {'type': 'boolean'}, 'extent_reliable': {'type': 'boolean'},
        'severe_visibility_problem': {'type': 'boolean'}, 'view': {'type': 'string'}, 'evidence': {'type': 'string'}},
        'required': ['presence', 'class_id', 'bbox', 'identity_reliable', 'extent_reliable', 'severe_visibility_problem', 'view', 'evidence'],
        'additionalProperties': False}
    groups = collections.defaultdict(list)
    for row in json.loads((ROOT/'manifests/candidates.json').read_text()):
        groups[row['view_id']].append(row)
    jobs = []
    for vid, rows in groups.items():
        rows.sort(key=lambda r: r['frame_index'])
        indices = list(range(len(rows)))
        jobs.append((vid, [rows[i] for i in indices]))
    write(ROOT/'manifests/annotation_plan.json', {'views': len(jobs), 'anchors': sum(len(r) for _, r in jobs),
          'selection': 'Three predeclared transport slots 0/4/8 per selected source, independent of model predictions; earlier grasp context only.'})
    started = time.time()
    errors = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(os.environ.get('FOCUS_ANNOTATION_WORKERS', '4')), int(CFG.get('max_workers', 4)))) as pool:
        futures = {pool.submit(call, job): job[0] for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                done += 1
            except Exception as exc:
                result = {'view_id': futures[future], 'error_type': type(exc).__name__}
                if hasattr(exc, 'code'):
                    result['http_status'] = exc.code
                errors.append(result)
            state = {'completed_views': done, 'planned_views': len(jobs), 'failed_views': errors,
                     'elapsed_seconds': round(time.time()-started), 'last': result}
            write(ROOT/'runtime/annotation_progress.json', state)
            print(json.dumps(state), flush=True)
    if not errors:
        write(ROOT/'runtime/ANNOTATION_COMPLETE.json', state)
