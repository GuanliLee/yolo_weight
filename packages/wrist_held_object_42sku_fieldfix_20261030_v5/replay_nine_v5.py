"""After freeze, replay the same nine transport samples for v4/v5; no target hints."""
import collections,gc,json,pathlib,time
import torch
from ultralytics import YOLO
from ultralytics.utils import LOGGER
LOGGER.setLevel('ERROR')
R=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v5');A=pathlib.Path('/opt/shared_assets/ligl/wrist_v4_field_error_audit_20261030')
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.20)
def normalize(name):return str(name or '').lower().replace('mirinda','miranda')
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
def score_views(rows):
    grouped=collections.defaultdict(list)
    for x in rows:grouped[x['episode']].append(x)
    matrix=collections.Counter()
    for views in grouped.values():
        human=views[0]['human_grade'] in ('A','B');predicted=all(x['target_matches'] for x in views)
        matrix['human_'+('success' if human else 'failure')+'_model_'+('success' if predicted else 'failure')]+=1
    return dict(episodes=len(grouped),hands=len(rows),hand_task_matches=sum(x['target_matches'] for x in rows),
                hand_missing=sum(x['selected'] is None for x in rows),grade_agreement=dict(matrix))
def main():
    frozen=json.loads((R/'reports/frozen_selection.json').read_text());assert frozen['selected']
    plan=json.loads((R/'manifests/field_plan.json').read_text());views={v['view_id']:v for v in plan['views']}
    frames=sorted(json.loads((R/'manifests/phase3_nine.json').read_text()),key=lambda x:(x['view_id'],x['phase3_slot']))
    sources=[('v4','/opt/shared_assets/ligl/wrist42_held_focus_20261030_v4/models/wrist_held_object_42sku_focus_20261030_v4_candidate.pt'),
             ('v5',str(R/'models/wrist_held_object_42sku_fieldfix_20261030_v5_candidate.pt'))]
    result=dict(protocol='Nine uniform samples after trimming first/last 10% of transport. Reconstructed indices match original report examples. Global highest-confidence detection per frame and across nine, conf=.2, imgsz640, FP16, rect=False, NMS. No expected SKU passed to detector.',
                caveat='Task-match/grade comparisons, not independently verified whole-task success. Train and grouped-dev episodes reported separately. Decoded API media may differ from original service inputs; baseline reproduction is reported.',models={})
    for tag,weights in sources:
        y=YOLO(weights);byview=collections.defaultdict(list)
        for offset in range(0,len(frames),16):
            batch=frames[offset:offset+16]
            preds=y.predict([str(R/r['image_rel']) for r in batch],imgsz=640,batch=16,device=0,conf=.2,iou=.45,max_det=100,
                            rect=False,half=True,end2end=False,verbose=False)
            for row,pred in zip(batch,preds):
                detections=[dict(class_id=int(b.cls.item()),name=y.names[int(b.cls.item())],confidence=float(b.conf.item()),xyxy=b.xyxy[0].cpu().tolist()) for b in pred.boxes]
                chosen=max(detections,key=lambda b:b['confidence']) if detections else None
                byview[row['view_id']].append(dict(frame_id=row['frame_id'],slot=row['phase3_slot'],frame_index=row['frame_index'],selected=chosen))
        outputs=[]
        for vid,samples in byview.items():
            v=views[vid];detected=[x for x in samples if x['selected']]
            peak=max(detected,key=lambda x:x['selected']['confidence']) if detected else None
            selected=peak['selected'] if peak else None
            outputs.append(dict(view_id=vid,episode=v['episode'],split=v['split'],human_grade=v['human_grade'],hand=v['hand'],
                task_target=v['task_target'],service_prediction=v['service_prediction'],selected=selected,peak_slot=peak['slot'] if peak else None,
                target_matches=selected is not None and normalize(selected['name'])==normalize(v['task_target']),
                service_class_matches=normalize(selected['name'] if selected else None)==normalize(v['service_prediction']),samples=samples))
        result['models'][tag]=dict(weight=weights,all=score_views(outputs),grouped_dev=score_views([x for x in outputs if x['split']=='dev']),
             training_sources=score_views([x for x in outputs if x['split']=='train']),service_class_reproduction=sum(x['service_class_matches'] for x in outputs),views=outputs)
        write(R/'reports/full_nine_replay.json',result);print(json.dumps(dict(model=tag,grouped_dev=result['models'][tag]['grouped_dev'],all=result['models'][tag]['all'])),flush=True)
        del y;gc.collect();torch.cuda.empty_cache()
    old={v['view_id']:v for v in result['models']['v4']['views']};new={v['view_id']:v for v in result['models']['v5']['views']}
    result['changed_hands']=[dict(view_id=k,episode=v['episode'],split=v['split'],hand=v['hand'],target=v['task_target'],
         v4=v['selected'],v5=new[k]['selected'],v4_matches=v['target_matches'],v5_matches=new[k]['target_matches']) for k,v in old.items() if v['target_matches']!=new[k]['target_matches']]
    write(R/'reports/full_nine_replay.json',result)
if __name__=='__main__':main()
