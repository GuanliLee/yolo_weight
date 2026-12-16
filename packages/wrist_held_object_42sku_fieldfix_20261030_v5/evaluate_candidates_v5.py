"""Select with grouped field dev and fixed observed regressions, then freeze."""
import copy,gc,json,pathlib,sys,time
import torch
from ultralytics import YOLO
R=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v5')
V4=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v4')
V3=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v3')
V2=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v2')
sys.path.insert(0,str(V2/'source'));import evaluate_focus_v2 as E
E.R=R
E.FOCUS=set(json.loads((R/'manifests/split_contract.json').read_text())['focus_classes'])
INITIAL=V4/'models/wrist_held_object_42sku_focus_20261030_v4_candidate.pt'
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.20)
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2))
def evaluate(path,rows,tag):
    out=R/'reports'/(tag+'.json')
    return json.loads(out.read_text()) if out.exists() else E.evaluate(path,rows,tag)
def compact(d):return {k:v for k,v in d.items() if k not in ('cases','protocol')}
def assess(packs,base):
    field=packs['field_dev']['overall'];bf=base['field_dev']['overall'];old=packs['old_dev']['overall'];bo=base['old_dev']['overall']
    legacy=packs['legacy']['overall'];bl=base['legacy']['overall'];prior=packs['observed_v3']['overall'];bp=base['observed_v3']['overall']
    kb=lambda p:sum(c['outcome']=='correct' for c in p['old_dev']['cases'] if c['class_id']==40)
    gates=dict(field_correct_improves=field['correct']>bf['correct'],field_wrong_drops=field['wrong_class']<bf['wrong_class'],
      field_empty_not_worse=field['empty_false_positives']<=bf['empty_false_positives'],
      old_correct_not_worse=old['correct']>=bo['correct'],old_wrong_not_worse=old['wrong_class']<=bo['wrong_class'],
      old_empty_not_worse=old['empty_false_positives']<=bo['empty_false_positives'],
      keyboard_not_worse=kb(packs)>=kb(base),legacy_correct_not_worse=legacy['correct']>=bl['correct'],
      legacy_wrong_not_worse=legacy['wrong_class']<=bl['wrong_class'],
      prior_correct_not_worse=prior['correct']>=bp['correct'],prior_wrong_not_worse=prior['wrong_class']<=bp['wrong_class'],
      prior_empty_not_worse=prior['empty_false_positives']<=bp['empty_false_positives'])
    return dict(eligible=all(gates.values()),gates=gates,score=[field['wrong_class'],field['wrong_target_or_localization']+field['no_detection'],
             field['empty_false_positives'],-field['correct']],summaries={k:compact(v) for k,v in packs.items()})
def main():
    rows=json.loads((R/'dataset_v5/manifest.json').read_text())
    legacy=[dict(frame_id=x['frame_id'],image=x['image'],source_group=x['source_group'],class_id=x['class_id'],bbox_xyxy=x['reference_box'],origin='observed_legacy')
            for x in json.loads((V3/'reports/v3_legacy_regression.json').read_text())['cases']]
    sets=dict(field_dev=[x for x in rows if x['split']=='field_dev'],old_dev=[x for x in rows if x['split']=='val'],
              observed_v3=[x for x in rows if x['split']=='observed_v3_test'],legacy=legacy)
    assert all(sets.values())
    base={split:evaluate(INITIAL,rs,'v4_'+split) for split,rs in sets.items()}
    original=YOLO(str(INITIAL));original.model.float();state0={k:v.detach().cpu().clone() for k,v in original.model.state_dict().items()}
    exports=R/'models/exports';exports.mkdir(parents=True,exist_ok=True);candidates=[]
    for run in sorted((R/'runs').glob('v5_*')):
        audit=json.loads((run/'training_audit.json').read_text());allowed=set(audit['trainable_tensors'])
        assert json.loads((R/'runtime'/(run.name+'_status.json')).read_text())['state']=='completed'
        paths=[run/'weights/best.pt',run/'weights/last.pt']+sorted((run/'weights').glob('epoch*.pt'))
        for source in paths:
            # Fixed alpha alternatives only for best/last; epochs retain the trained update.
            for alpha in ([1.0,.5] if source.stem in ('best','last') else [1.0]):
                tag=run.name+'_'+source.stem+('_blend05' if alpha<1 else '');out=exports/(tag+'.pt')
                if not out.exists():
                    y=YOLO(str(source));y.model.float();sd=y.model.state_dict()
                    for k in sd:
                        if k not in allowed or '.running_' in k or k.endswith('num_batches_tracked'):sd[k]=state0[k]
                        elif alpha<1:sd[k]=sd[k]*alpha+state0[k]*(1-alpha)
                    y.model.load_state_dict(sd);y.model.criterion=None;y.save(str(out));del y,sd;gc.collect();torch.cuda.empty_cache()
                packs={split:evaluate(out,rs,tag+'_'+split) for split,rs in sets.items()}
                item=dict(tag=tag,weights=str(out),run=run.name,blend_alpha=alpha,**assess(packs,base));candidates.append(item)
                print(json.dumps({k:item[k] for k in ['tag','eligible','gates','score']}),flush=True)
    assert candidates
    eligible=[c for c in candidates if c['eligible']]
    selected=min(eligible or candidates,key=lambda x:(0 if x['eligible'] else sum(not v for v in x['gates'].values()),x['score']))
    write(R/'reports/frozen_selection.json',dict(frozen_unix=time.time(),selected=selected,eligible_candidates=len(eligible),
          candidates=candidates,baseline={k:compact(v) for k,v in base.items()},
          rule='Frozen selection on grouped field development plus old dev, observed v3 and legacy only. No observed-v4-final or full-nine-frame outputs used for checkpoint selection.',
          formal_release=False))
    weight=R/'models/wrist_held_object_42sku_fieldfix_20261030_v5_candidate.pt'
    import shutil;shutil.copy2(selected['weights'],weight)
    final_rows=[x for x in rows if x['split']=='observed_v4_final']
    observed={name:evaluate(w,final_rows,name+'_observed_v4_final') for name,w in [('v4',INITIAL),('v5',weight)]}
    result=dict(model_path=str(weight),selection=selected,eligible_candidates=len(eligible),
         baseline={k:compact(v) for k,v in base.items()},observed_v4_final={k:compact(v) for k,v in observed.items()},
         dataset=json.loads((R/'dataset_v5/BUILD_COMPLETE.json').read_text()),formal_release=False,
         limits='Field dev and previous final sets are observed regression evidence. Model-assisted labels, correlated frames and no new independent 42-class field acceptance. No runtime hinting with task SKU.')
    write(R/'reports/release_evaluation.json',result);write(R/'runtime/EVALUATION_COMPLETE.json',dict(model_path=str(weight),eligible_candidates=len(eligible),selected=selected['tag']))
if __name__=='__main__':
    import fcntl
    with (R/'runtime/evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);main()
