"""Validation-only selection; new source test is evaluated once after freezing."""
import gc,json,pathlib,shutil,sys,time
import torch
from ultralytics import YOLO
V2=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v2')
sys.path.insert(0,str(V2/'source'))
import evaluate_focus_v2 as E
R=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v3');E.R=R
OLD=E.BASELINE;V2_WEIGHT=V2/'models/wrist_held_object_42sku_focus_20261029_v2_guarded_candidate.pt'
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.16)
rows=json.loads((R/'dataset_v3/manifest.json').read_text());dev=[r for r in rows if r['split']=='val']
old_ids={r['frame_id'] for r in json.loads((V2/'dataset_v2/manifest.json').read_text()) if r['split']=='val'}
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def run(w,rs,tag):
 d=E.evaluate(w,rs,tag)
 if tag.endswith('_dev'):
  d['old_validation']=E.summary([c for c in d['cases'] if c['frame_id'] in old_ids])
  d['added_dev']=E.summary([c for c in d['cases'] if c['frame_id'] not in old_ids])
 d.pop('original_validation',None);d.pop('added_validation',None)
 save(R/'reports'/(tag+'.json'),d);return d
def compact(d):return {k:v for k,v in d.items() if k not in ('cases','protocol')}
def main():
 assert json.loads((R/'runtime/training_status.json').read_text())['state']=='completed'
 b=run(OLD,dev,'baseline_dev');v=run(V2_WEIGHT,dev,'v2_dev')
 base=YOLO(str(OLD));base.model.float();bs={k:x.detach().cpu().clone() for k,x in base.model.state_dict().items()}
 W=R/'runs/held_focus_v3_head_kd_e16/weights';exports=R/'models/exports';exports.mkdir(parents=True,exist_ok=False)
 candidates=[]
 paths=[W/'best.pt',W/'last.pt']+sorted(W.glob('epoch*.pt'),key=lambda x:int(x.stem[5:]))
 for path in paths:
  y=YOLO(str(path));y.model.float();state=y.model.state_dict()
  for key in state:
   if not (key.startswith('model.23.cv3.') or key.startswith('model.23.one2one_cv3.')):state[key]=bs[key]
  y.model.load_state_dict(state,strict=True);y.model.criterion=None
  out=exports/path.name;y.save(str(out));del y,state;gc.collect();torch.cuda.empty_cache()
  candidates.append(run(out,dev,'v3_'+path.stem+'_dev'))
 del base,bs;gc.collect();torch.cuda.empty_cache()
 eligible=[c for c in candidates if c['old_validation']['correct']>=max(b['old_validation']['correct'],v['old_validation']['correct'])
  and c['other_classes']['correct']>=max(b['other_classes']['correct'],v['other_classes']['correct'])
  and c['overall']['empty_false_positives']<=min(b['overall']['empty_false_positives'],v['overall']['empty_false_positives'])
  and c['overall']['wrong_class']<=v['overall']['wrong_class']]
 score=lambda c:(-(c['overall']['wrong_class']+c['overall']['empty_false_positives']),c['overall']['correct'],c['focus']['correct'])
 winner=max(eligible or candidates,key=score)
 selection=dict(frozen_unix=time.time(),selection_inputs='Original 106 validation frames plus new development groups; NEVER fresh_test or regression',
  criterion='Guard old validation correct and nonfocus correct >= both baselines, empty FPs <= both, wrong classes <= v2; then minimize wrong_class+emptyFP, maximize correct, then focus correct.',
  eligible_candidates=len(eligible),selected_weights=winner['weights'],baseline=compact(b),v2=compact(v),winner=compact(winner),
  candidates=[{k:c[k] for k in ['tag','weights','overall','old_validation','added_dev','focus','other_classes']} for c in candidates])
 save(R/'reports/checkpoint_selection.json',selection)
 # The checkpoint is frozen before reading/evaluating the unseen-source test rows.
 fresh=[r for r in rows if r['split']=='fresh_test']
 test={name:run(weight,fresh,name+'_fresh_test') for name,weight in [('baseline',OLD),('v2',V2_WEIGHT),('v3',pathlib.Path(winner['weights']))]}
 oldhold=json.loads((V2/'reports/baseline_holdout_regression.json').read_text())
 hold=[dict(frame_id=c['frame_id'],image=c['image'],source_group=c['source_group'],class_id=c['class_id'],bbox_xyxy=c['reference_box'],origin='legacy_regression') for c in oldhold['cases']]
 regression={name:run(weight,hold,name+'_legacy_regression') for name,weight in [('baseline',OLD),('v2',V2_WEIGHT),('v3',pathlib.Path(winner['weights']))]}
 test_pass=(test['v3']['overall']['correct']>=max(test['baseline']['overall']['correct'],test['v2']['overall']['correct'])
  and test['v3']['overall']['wrong_class']<=min(test['baseline']['overall']['wrong_class'],test['v2']['overall']['wrong_class'])
  and test['v3']['overall']['empty_false_positives']<=min(test['baseline']['overall']['empty_false_positives'],test['v2']['overall']['empty_false_positives']))
 reg_pass=regression['v3']['overall']['correct']>=regression['baseline']['overall']['correct']
 improved=score(winner)>score(v)
 approved=bool(eligible and improved and test_pass and reg_pass)
 name='wrist_held_object_42sku_focus_20261029_v3'+('_recommended.pt' if approved else '_candidate.pt')
 target=R/'models'/name;shutil.copy2(winner['weights'],target)
 report=dict(created_unix=time.time(),model_path=str(target),recommended=approved,selection=selection,
  dataset=json.loads((R/'dataset_v3/BUILD_COMPLETE.json').read_text()),
  fresh_test={k:compact(x) for k,x in test.items()},legacy_regression={k:compact(x) for k,x in regression.items()},
  gates={'validation_eligible':bool(eligible),'validation_improved_vs_v2':improved,'fresh_test_no_worse_than_both_baselines':test_pass,'legacy_regression_not_below_original':reg_pass},
  protocol=E.PROTOCOL,limitations='Direct model-assisted new references with visual QA; correlated frames within source groups; fresh_test sources absent from known 20261027/round3/V2 manifests, but undocumented older pretraining exposure cannot be excluded. Fresh test evaluated once after frozen checkpoint. Legacy regression has been observed before. No live robot test.')
 save(R/'reports/release_evaluation.json',report);save(R/'runtime/EVALUATION_COMPLETE.json',dict(state='completed',model_path=str(target),recommended=approved,gates=report['gates'],
  old_validation_correct=[b['old_validation']['correct'],v['old_validation']['correct'],winner['old_validation']['correct']],
  fresh_test_correct=[test[k]['overall']['correct'] for k in ['baseline','v2','v3']],
  fresh_test_wrong=[test[k]['overall']['wrong_class'] for k in ['baseline','v2','v3']],
  fresh_test_empty_fp=[test[k]['overall']['empty_false_positives'] for k in ['baseline','v2','v3']],
  regression_correct=[regression[k]['overall']['correct'] for k in ['baseline','v2','v3']]))
if __name__=='__main__':main()
