"""One predeclared conservative pass: 3 blends selected on validation only.

The original holdout has already informed the need for this pass. It is now a
regression set, not an independent final generalization estimate.
"""
import gc,json,pathlib,shutil,time
import torch
from ultralytics import YOLO
import evaluate_focus_v2 as E

R=E.R
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.12)
previous=json.loads((R/'reports/release_evaluation.json').read_text())
shutil.copy2(R/'reports/release_evaluation.json',R/'reports/native_finetune_evaluation.json')
shutil.copy2(R/'reports/checkpoint_selection.json',R/'reports/native_checkpoint_selection.json')
allrows=json.loads((R/'dataset_v2/manifest.json').read_text())
val=[r for r in allrows if r['split']=='val']
baseline=json.loads((R/'reports/baseline_validation.json').read_text())
tuned_path=pathlib.Path(previous['selection']['selected_weights'])
E.save(R/'reports/merge_plan.json',dict(created_unix=time.time(),alphas=[.25,.5,.75],
    baseline=str(E.BASELINE),tuned=str(tuned_path),
    selection='Validation only, original-val/non-focus/empty-FP guards; maximize correct, focus correct, then prefer lower alpha',
    regression_note='Previously observed holdout is a regression check now; no fresh independent final test.'))
base=YOLO(str(E.BASELINE));tuned=YOLO(str(tuned_path))
base.model.float();tuned.model.float()
bs={k:v.detach().cpu().clone() for k,v in base.model.state_dict().items()}
ts={k:v.detach().cpu().clone() for k,v in tuned.model.state_dict().items()}
assert bs.keys()==ts.keys()
del tuned;gc.collect()
results=[]
for alpha in [.25,.5,.75]:
    state={k:(bs[k]*(1-alpha)+ts[k]*alpha if torch.is_floating_point(bs[k]) else bs[k]) for k in bs}
    base.model.load_state_dict(state,strict=True)
    out=R/'models'/f'blend_alpha_{int(alpha*100):03d}.pt';assert not out.exists()
    base.save(str(out))
    result=E.evaluate(out,val,f'blend_{int(alpha*100):03d}_validation');result['blend_alpha']=alpha
    results.append(result)
del base,bs,ts,state;gc.collect();torch.cuda.empty_cache()
eligible=[c for c in results if c['original_validation']['correct']>=baseline['original_validation']['correct']
    and c['other_classes']['correct']>=baseline['other_classes']['correct']
    and c['overall']['empty_false_positives']<=baseline['overall']['empty_false_positives']]
winner=max(eligible or results,key=lambda c:(c['overall']['correct'],c['focus']['correct'],-c['blend_alpha']))
improved=bool(eligible and winner['overall']['correct']>baseline['overall']['correct'])
selection=dict(selected_unix=time.time(),selected_weights=winner['weights'],
    selection_inputs='Same 106 validation images only; regression outcomes not used to choose alpha',
    criterion='Original/non-focus/empty-FP guards, maximize correct held class+IoU>=.5, then focus correct, then lower blend alpha.',
    eligible_candidates=len(eligible),validation_improved_with_guards=improved,
    original_finetuned_weights=str(tuned_path),blend_alpha=winner['blend_alpha'],
    baseline=E.compact(baseline),winner=E.compact(winner),candidates=[E.compact(c) for c in results])
E.save(R/'reports/checkpoint_selection.json',selection)
# Selection frozen. Previously used holdout is explicitly a regression check.
oldhold=json.loads((R/'reports/baseline_holdout_regression.json').read_text())
holdout=[dict(frame_id=c['frame_id'],image=c['image'],source_group=c['source_group'],
              class_id=c['class_id'],bbox_xyxy=c['reference_box'],origin=c['origin']) for c in oldhold['cases']]
hn=E.evaluate(pathlib.Path(winner['weights']),holdout,'merged_regression')
fresh=[r for r in allrows if r['split']=='test_new']
tn=E.evaluate(pathlib.Path(winner['weights']),fresh,'merged_test_new')
tb=json.loads((R/'reports/baseline_test_new.json').read_text())
approved=(improved and hn['overall']['correct']>=oldhold['overall']['correct']
    and hn['overall']['empty_false_positives']<=oldhold['overall']['empty_false_positives'])
target=R/'models'/('wrist_held_object_42sku_focus_20261029_v2'+('_best.pt' if approved else '_blended_candidate.pt'))
shutil.copy2(winner['weights'],target)
report=dict(created_unix=time.time(),model_path=str(target),recommended=approved,
    selection=selection,validation_per_class={'baseline':baseline['per_class'],'selected':winner['per_class']},
    untouched_holdout_and_regression={'baseline':E.compact(oldhold),'selected':E.compact(hn),
        'excluded_frames':previous['untouched_holdout_and_regression']['excluded_frames'],
        'status':'Previously observed holdout reused as regression, NOT untouched for this conservative pass'},
    new_date_test={'baseline':E.compact(tb),'selected':E.compact(tn),
        'status':'Repeated diagnostic on 3 frames / 1 recording, not a new independent test'},
    protocol=E.PROTOCOL,
    limitations='Model-assisted labels with sampled QA and limited correlated frames. The first native run regressed on the old holdout; this motivated ONE predeclared conservative interpolation pass. Alpha selected only on validation. Old holdout now reused as regression; no new independent generalization estimate or live robot test.')
E.save(R/'reports/release_evaluation.json',report)
E.save(R/'runtime/EVALUATION_COMPLETE.json',dict(state='evaluation_complete',model_path=str(target),recommended=approved,
    blend_alpha=winner['blend_alpha'],validation_correct=[baseline['overall']['correct'],winner['overall']['correct']],
    validation_targets=baseline['overall']['positive_targets'],
    regression_correct=[oldhold['overall']['correct'],hn['overall']['correct']],updated_unix=time.time()))
