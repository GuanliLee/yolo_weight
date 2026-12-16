"""Select on validation only; assess untouched holdout once after selection."""
import collections, gc, json, pathlib, shutil, sys, time, traceback
import cv2
import torch
from ultralytics import YOLO

R = pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v2')
B = pathlib.Path('/opt/shared_assets/ligl/wrist42_held_20261029')
sys.path.insert(0, str(B/'source'))
from held_selector import select_held, area, overlap
from box_filter import filter_boxes

FOCUS = {2,10,39,40,41,44,48,49}
NAMES = {int(k):v for k,v in json.loads((B/'source/sku42.json').read_text()).items()}
CONFIG = json.loads((B/'source/box_filter_config.json').read_text())
BASELINE = B/'models/wrist71_held42_native_v1.pt'
PROTOCOL = ('Original full image, 640, conf=.25, IoU NMS=.45, rect=False, end2end=False, '
            'active 42 original IDs, fixed duplicate filter and gripper ROI selector. '
            'Correct requires held class AND visible-box IoU>=.50. '
            'No class hint, expected task SKU or reference box supplied to inference. '
            'Single-frame evaluation, not a live temporal-vote test.')

def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))

def summary(cases):
    c = collections.Counter(x['outcome'] for x in cases)
    positive = sum(c[k] for k in ['correct','wrong_class','wrong_target_or_localization','no_detection'])
    emitted = positive-c['no_detection']+c['false_positive_empty']
    return dict(frames=len(cases), source_groups=len({x['source_group'] for x in cases}),
        positive_targets=positive, correct=c['correct'], wrong_class=c['wrong_class'],
        wrong_target_or_localization=c['wrong_target_or_localization'], no_detection=c['no_detection'],
        empty_frames=c['correct_empty']+c['false_positive_empty'],
        correct_empty=c['correct_empty'], empty_false_positives=c['false_positive_empty'],
        held_recognition_recall=c['correct']/positive if positive else None,
        reported_label_precision=c['correct']/emitted if emitted else None,
        sku_only_correct=sum(bool(x.get('sku_only_correct')) for x in cases),
        outcomes=dict(c))

def evaluate(weight, rows, tag):
    y = YOLO(str(weight)); assert len(y.names) == 71
    cases = []
    for start in range(0, len(rows), 8):
        batch = rows[start:start+8]
        results = y.predict([str(x['image']) for x in batch], imgsz=640, batch=8,
            device=0, conf=.05, iou=.45, max_det=100, rect=False, end2end=False,
            classes=sorted(NAMES), agnostic_nms=False, verbose=False)
        for row,res in zip(batch, results):
            h,w = res.orig_shape
            raw = [dict(class_id=int(b.cls.item()), confidence=float(b.conf.item()),
                        xyxy=b.xyxy[0].cpu().tolist()) for b in res.boxes if float(b.conf.item())>=.25]
            filtered,_ = filter_boxes(raw, {**CONFIG, 'image_size':[w,h]})
            chosen = select_held(filtered,w,h)
            cid = row['class_id']; iou=None
            if cid is None or cid<0:
                outcome = 'correct_empty' if chosen is None else 'false_positive_empty'
            elif chosen is None: outcome='no_detection'
            else:
                bb=row['bbox_xyxy']; inter=overlap(bb,chosen['xyxy'])
                iou=inter/max(1e-9,area(bb)+area(chosen['xyxy'])-inter)
                outcome=('wrong_target_or_localization' if iou<.5 else
                         'correct' if chosen['class_id']==cid else 'wrong_class')
            cases.append(dict(frame_id=row['frame_id'], image=str(row['image']),
                source_group=row['source_group'], origin=row.get('origin'),
                class_id=cid, reference_box=row['bbox_xyxy'], prediction=chosen,
                outcome=outcome, iou=iou,
                sku_only_correct=bool(cid is not None and cid>=0 and chosen and chosen['class_id']==cid)))
    result = dict(tag=tag, weights=str(weight), protocol=PROTOCOL, overall=summary(cases),
        focus=summary([c for c in cases if c['class_id'] in FOCUS]),
        other_classes=summary([c for c in cases if c['class_id'] is not None and c['class_id']>=0 and c['class_id'] not in FOCUS]),
        original_validation=summary([c for c in cases if c['origin']=='baseline_dataset_v1']),
        added_validation=summary([c for c in cases if c['origin']!='baseline_dataset_v1']),
        per_class=[dict(class_id=cid,name=name,**summary([c for c in cases if c['class_id']==cid])) for cid,name in sorted(NAMES.items())],
        cases=cases)
    save(R/'reports'/f'{tag}.json', result)
    print(json.dumps(dict(tag=tag,overall=result['overall'],focus=result['focus'],old=result['original_validation']),ensure_ascii=False),flush=True)
    del y,results; gc.collect(); torch.cuda.empty_cache()
    return result

def compact(result):
    return {k:v for k,v in result.items() if k not in ('cases','per_class','protocol')}

def main():
    state=json.loads((R/'runtime/training_status.json').read_text())
    assert state['state']=='training_completed_evaluation_pending', state
    torch.set_num_threads(4); cv2.setNumThreads(2); torch.cuda.set_per_process_memory_fraction(.12)
    allrows=json.loads((R/'dataset_v2/manifest.json').read_text())
    val=[r for r in allrows if r['split']=='val']; assert len(val)==106
    baseline=evaluate(BASELINE,val,'baseline_validation')
    W=R/'runs/held_focus_v2_e12/weights'
    weights=[W/'best.pt',W/'last.pt']+sorted(W.glob('epoch*.pt'),key=lambda p:int(p.stem[5:]))
    candidates=[evaluate(w,val,'candidate_'+w.stem+'_validation') for w in weights]
    # Fixed regression guards: original validation, non-focus classes, and empty-gripper FPs.
    eligible=[c for c in candidates
        if c['original_validation']['correct']>=baseline['original_validation']['correct']
        and c['other_classes']['correct']>=baseline['other_classes']['correct']
        and c['overall']['empty_false_positives']<=baseline['overall']['empty_false_positives']]
    score=lambda c:(c['overall']['correct'],c['focus']['correct'],
                    -c['overall']['wrong_class'],-c['overall']['empty_false_positives'])
    pool=eligible or candidates
    winner=max(pool,key=score)
    improved=bool(eligible and winner['overall']['correct']>baseline['overall']['correct'])
    selection=dict(selected_unix=time.time(), selected_weights=winner['weights'],
        selection_inputs='106 validation images only; no holdout or test_new',
        criterion='Maximize correct held class+IoU>=.5; tie-break focus correct, wrong class, empty FPs. Require original-val and non-focus correct >= baseline and empty FPs <= baseline.',
        eligible_candidates=len(eligible), validation_improved_with_guards=improved,
        baseline=compact(baseline), winner=compact(winner), candidates=[compact(c) for c in candidates])
    save(R/'reports/checkpoint_selection.json',selection) # freeze BEFORE any holdout access
    holdout=[]; excluded=[]
    refs=json.loads((B/'review/held_reference_frozen.json').read_text())['annotations']
    for r in json.loads((B/'manifests/held_annotation_queue.json').read_text())['rows']:
        if r['evaluation_set'] not in ('holdout','regression'):continue
        a=refs.get(r['frame_id']); cid=None; box=None
        if not a:excluded.append(r['frame_id']);continue
        if a['presence']!='empty':
            if a['presence']!='held' or not a['identity_reliable'] or not a['extent_reliable'] or a['severe_visibility_problem'] or a['class_id']<0 or len(a['bbox'])!=4:
                excluded.append(r['frame_id']);continue
            cid=a['class_id'];box=[v*([r['width'],r['height']][i%2])/1000 for i,v in enumerate(a['bbox'])]
        holdout.append(dict(frame_id=r['frame_id'],image=str(B/r['current_image_rel']),
            source_group=r['source_group'],class_id=cid,bbox_xyxy=box,origin=r['evaluation_set']))
    hb=evaluate(BASELINE,holdout,'baseline_holdout_regression')
    hn=evaluate(pathlib.Path(winner['weights']),holdout,'selected_holdout_regression')
    fresh=[r for r in allrows if r['split']=='test_new']
    tb=evaluate(BASELINE,fresh,'baseline_test_new')
    tn=evaluate(pathlib.Path(winner['weights']),fresh,'selected_test_new')
    approved=(improved and hn['overall']['correct']>=hb['overall']['correct']
              and hn['overall']['empty_false_positives']<=hb['overall']['empty_false_positives'])
    # Audit determines deployment status, never a different checkpoint based on holdout.
    stem='wrist_held_object_42sku_focus_20261029_v2'
    modeldir=R/'models'; modeldir.mkdir(exist_ok=True)
    target=modeldir/(stem+('_best.pt' if approved else '_candidate.pt'))
    shutil.copy2(winner['weights'],target)
    # Export inference-only weights; preserve the selected training checkpoint unchanged.
    from ultralytics.utils.torch_utils import strip_optimizer
    strip_optimizer(str(target))
    release=dict(created_unix=time.time(),model_path=str(target),recommended=approved,
        selection=selection,validation_per_class={'baseline':baseline['per_class'],'selected':winner['per_class']},
        untouched_holdout_and_regression={'baseline':compact(hb),'selected':compact(hn),'excluded_frames':excluded},
        new_date_test={'baseline':compact(tb),'selected':compact(tn)},
        protocol=PROTOCOL,limitations='Model-assisted references with sampled visual review, limited source groups, correlated frames. No live robot test; per-class sample sizes are small. Holdout used once after frozen selection, never for alternate checkpoint selection.')
    save(R/'reports/release_evaluation.json',release)
    save(R/'runtime/EVALUATION_COMPLETE.json',dict(state='evaluation_complete',model_path=str(target),recommended=approved,
         validation_correct=[baseline['overall']['correct'],winner['overall']['correct']],
         validation_targets=baseline['overall']['positive_targets'],
         holdout_correct=[hb['overall']['correct'],hn['overall']['correct']],updated_unix=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save(R/'runtime/evaluation_error.json',dict(error=repr(exc),traceback=traceback.format_exc()))
        raise
