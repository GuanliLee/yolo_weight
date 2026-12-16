"""Development/observed regression only. Never infer final_offline here."""
import gc,json,pathlib,sys,time
import torch
from ultralytics import YOLO
R=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v4');V=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v3');V2=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v2');sys.path.insert(0,str(V2/'source'));import evaluate_focus_v2 as E
E.R=R;torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.20)
WEIGHTS={'baseline':E.BASELINE,'v2':V2/'models/wrist_held_object_42sku_focus_20261029_v2_guarded_candidate.pt','v3':V/'models/wrist_held_object_42sku_focus_20261029_v3_candidate.pt'}
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def compact(d):return {k:v for k,v in d.items() if k not in ['cases','protocol']}
def datasets():
 rows=json.loads((R/'dataset_v4/manifest.json').read_text());oldrows=json.loads((V/'dataset_v3/manifest.json').read_text());oldids={x['frame_id'] for x in oldrows if x['split']=='val'};v2ids={x['frame_id'] for x in json.loads((V2/'dataset_v2/manifest.json').read_text()) if x['split']=='val'}
 cases=json.loads((V/'reports/v3_legacy_regression.json').read_text())['cases'];legacy=[dict(frame_id=x['frame_id'],image=x['image'],source_group=x['source_group'],class_id=x['class_id'],bbox_xyxy=x['reference_box'],origin='observed_legacy') for x in cases]
 return dict(dev=[x for x in rows if x['split']=='val'],legacy=legacy,observed_v3_test=[x for x in rows if x['split']=='observed_v3_test']),oldids,v2ids
def evaluate(weight,rows,tag,oldids,v2ids):
 p=R/'reports'/(tag+'.json')
 if p.exists():return json.loads(p.read_text())
 d=E.evaluate(weight,rows,tag);d.pop('original_validation',None);d.pop('added_validation',None)
 if tag.endswith('_dev'):
  old=[c for c in d['cases'] if c['frame_id'] in oldids];d['old_v3_dev']=E.summary(old);d['old_validation']=E.summary([c for c in d['cases'] if c['frame_id'] in v2ids]);d['old_other']=E.summary([c for c in old if c['class_id'] is not None and c['class_id']>=0 and c['class_id'] not in E.FOCUS]);d['old_keyboard']=E.summary([c for c in old if c['class_id']==40]);d['added_dev']=E.summary([c for c in d['cases'] if c['frame_id'] not in oldids])
 save(p,d);return d
def assess(packs,baselines):
 d=packs['dev'];o=d['overall'];l=packs['legacy'];test=packs['observed_v3_test']['overall'];basecases={c['frame_id'] for c in baselines['baseline']['legacy']['cases'] if c['outcome']=='correct'};newmiss=[c['frame_id'] for c in l['cases'] if c['frame_id'] in basecases and c['outcome']!='correct']
 gates=dict(old_validation=d['old_validation']['correct']>=84,old_other=d['old_other']['correct']>=31,legacy=l['overall']['correct']>=29,legacy_no_new_errors=not newmiss,keyboard=d['old_keyboard']['correct']>=11,dev_correct=o['correct']>=max(b['dev']['overall']['correct'] for b in baselines.values()),dev_wrong=o['wrong_class']<=min(b['dev']['overall']['wrong_class'] for b in baselines.values()),dev_empty=o['empty_false_positives']<=min(b['dev']['overall']['empty_false_positives'] for b in baselines.values()),observed_v3_test=test['correct']>=42 and test['wrong_class']==0 and test['empty_false_positives']<=6)
 return dict(eligible=all(gates.values()),gates=gates,legacy_new_error_ids=newmiss,score=[o['wrong_class'],o['wrong_target_or_localization']+o['no_detection'],o['empty_false_positives'],-o['correct']],summaries={k:compact(v) for k,v in packs.items()})
def main():
 sets,oldids,v2ids=datasets();baselines={}
 for name,w in WEIGHTS.items():baselines[name]={split:evaluate(w,rows,name+'_'+split,oldids,v2ids) for split,rows in sets.items()}
 base=YOLO(str(E.BASELINE));base.model.float();bs={k:v.detach().cpu().clone() for k,v in base.model.state_dict().items()};candidates=[]
 for run in sorted((R/'runs').glob('head_kd*')):
  status=R/'runtime'/(run.name+'_status.json');assert json.loads(status.read_text())['state']=='completed'
  trainable=set(json.loads((run/'training_audit.json').read_text())['trainable_tensors'])
  paths=[run/'weights/best.pt',run/'weights/last.pt']+sorted((run/'weights').glob('epoch*.pt'),key=lambda p:int(p.stem[5:]))
  for path in paths:
   tag=run.name+'_'+path.stem;out=R/'models/exports'/(tag+'.pt');out.parent.mkdir(parents=True,exist_ok=True)
   if not out.exists():
    y=YOLO(str(path));y.model.float();state=y.model.state_dict()
    for k in state:
     if k not in trainable or '.running_' in k or k.endswith('num_batches_tracked'):state[k]=bs[k]
    y.model.load_state_dict(state);y.model.criterion=None;y.save(str(out));del y,state;gc.collect();torch.cuda.empty_cache()
   packs={split:evaluate(out,rows,tag+'_'+split,oldids,v2ids) for split,rows in sets.items()};item=dict(tag=tag,weights=str(out),**assess(packs,baselines));candidates.append(item);print(json.dumps({k:item[k] for k in ['tag','eligible','gates','score']}),flush=True)
 del base,bs;gc.collect();torch.cuda.empty_cache()
 eligible=[x for x in candidates if x['eligible']];winner=min(eligible or candidates,key=lambda x:((0 if x['eligible'] else sum(not g for g in x['gates'].values())),x['score']))
 result=dict(stage='development_only_final_test_not_run',created_unix=time.time(),eligible_count=len(eligible),selected=winner,candidates=candidates,baselines={name:{split:compact(v) for split,v in packs.items()} for name,packs in baselines.items()},selection_note='Legacy and prior v3 test are explicitly observed regression guards. No final_offline predictions have been made. All thresholds and minimums fixed in this source before training.')
 save(R/'reports/development_comparison.json',result);save(R/'runtime/DEVELOPMENT_COMPLETE.json',dict(eligible_count=len(eligible),selected_tag=winner['tag'],gates=winner['gates']))
if __name__=='__main__':main()
