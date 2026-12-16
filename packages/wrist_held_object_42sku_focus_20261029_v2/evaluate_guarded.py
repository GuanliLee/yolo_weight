"""Export fixed-baseline state plus focus classifier rows; select on validation."""
import gc,json,pathlib,shutil,time
import torch
from ultralytics import YOLO
import evaluate_focus_v2 as E
R=E.R;FOCUS=sorted(E.FOCUS)
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.12)
assert json.loads((R/'runtime/guarded_training_status.json').read_text())['state']=='completed'
shutil.copy2(R/'reports/release_evaluation.json',R/'reports/blended_evaluation.json')
shutil.copy2(R/'reports/checkpoint_selection.json',R/'reports/blended_selection.json')
native=json.loads((R/'reports/native_finetune_evaluation.json').read_text())
baseline=json.loads((R/'reports/baseline_validation.json').read_text())
rows=json.loads((R/'dataset_v2/manifest.json').read_text());val=[x for x in rows if x['split']=='val']
base=YOLO(str(E.BASELINE));base.model.float();bs={k:v.detach().cpu().clone() for k,v in base.model.state_dict().items()}
keys=[]
for name,m in base.model.named_modules():
 if isinstance(m,torch.nn.Conv2d) and m.out_channels==71 and m.kernel_size==(1,1):keys.extend([name+'.weight',name+'.bias'])
assert len(keys)==12
W=R/'runs/held_focus_guarded_e12/weights';exports=R/'models/guarded_exports';exports.mkdir(exist_ok=False)
paths=[W/'best.pt',W/'last.pt']+sorted(W.glob('epoch*.pt'),key=lambda p:int(p.stem[5:]))
results=[]
for path in paths:
 y=YOLO(str(path));y.model.float();ts=y.model.state_dict();state={k:v.clone() for k,v in bs.items()}
 for k in keys:state[k][FOCUS]=ts[k].detach().cpu()[FOCUS]
 y.model.load_state_dict(state,strict=True)
 assert all(torch.equal(state[k],bs[k]) for k in bs if k not in keys)
 other=[i for i in range(71) if i not in FOCUS]
 assert all(torch.equal(state[k][other],bs[k][other]) for k in keys)
 target=exports/(path.stem+'.pt');y.save(str(target));del y,ts,state;gc.collect()
 result=E.evaluate(target,val,'guarded_'+path.stem+'_validation');results.append(result)
del base,bs;gc.collect();torch.cuda.empty_cache()
eligible=[c for c in results if c['original_validation']['correct']>=baseline['original_validation']['correct']
 and c['other_classes']['correct']>=baseline['other_classes']['correct']
 and c['overall']['empty_false_positives']<=baseline['overall']['empty_false_positives']]
winner=max(eligible or results,key=lambda c:(c['overall']['correct'],c['focus']['correct'],-c['overall']['wrong_class']))
improved=bool(eligible and winner['overall']['correct']>baseline['overall']['correct'])
selection=dict(selected_unix=time.time(),selected_weights=winner['weights'],
 selection_inputs='106 validation images only; no regression results used to choose this checkpoint',
 criterion='Original/non-focus/empty-FP guards, maximize correct held class+IoU>=.5, then focus correct, then fewer wrong classes.',
 training_mode='Frozen baseline backbone, geometry, BN and non-focus classifier rows; only eight focus classifier rows adapted',
 fixed_state_audit={'all_non_classifier_state_exactly_baseline':True,'non_focus_classifier_rows_exactly_baseline':True,'focus_ids':FOCUS},
 eligible_candidates=len(eligible),validation_improved_with_guards=improved,
 baseline=E.compact(baseline),winner=E.compact(winner),candidates=[E.compact(c) for c in results])
E.save(R/'reports/checkpoint_selection.json',selection)
oldhold=json.loads((R/'reports/baseline_holdout_regression.json').read_text())
holdout=[dict(frame_id=c['frame_id'],image=c['image'],source_group=c['source_group'],
 class_id=c['class_id'],bbox_xyxy=c['reference_box'],origin=c['origin']) for c in oldhold['cases']]
hn=E.evaluate(pathlib.Path(winner['weights']),holdout,'guarded_regression')
fresh=[r for r in rows if r['split']=='test_new'];tn=E.evaluate(pathlib.Path(winner['weights']),fresh,'guarded_test_new')
tb=json.loads((R/'reports/baseline_test_new.json').read_text())
approved=(improved and hn['overall']['correct']>=oldhold['overall']['correct']
 and hn['overall']['empty_false_positives']<=oldhold['overall']['empty_false_positives'])
target=R/'models'/('wrist_held_object_42sku_focus_20261029_v2'+('_best.pt' if approved else '_guarded_candidate.pt'))
shutil.copy2(winner['weights'],target)
report=dict(created_unix=time.time(),model_path=str(target),recommended=approved,
 selected_training_run=str(R/'runs/held_focus_guarded_e12'),selection=selection,
 validation_per_class={'baseline':baseline['per_class'],'selected':winner['per_class']},
 regression_check={'baseline':E.compact(oldhold),'selected':E.compact(hn),
  'excluded_frames':native['untouched_holdout_and_regression']['excluded_frames'],
  'status':'Previously observed holdout reused as regression, NOT an untouched final test'},
 new_date_test={'baseline':E.compact(tb),'selected':E.compact(tn),'status':'Repeated diagnostic, 3 frames from 1 recording'},
 protocol=E.PROTOCOL,
 limitations='Model-assisted labels with sampled QA and limited correlated frames. Native fine-tuning and one interpolation pass regressed on the old holdout; these informed the guarded training design. This checkpoint was selected using validation only. Previously observed holdout is reused as regression; no new independent generalization estimate or live robot test.')
E.save(R/'reports/release_evaluation.json',report)
E.save(R/'runtime/EVALUATION_COMPLETE.json',dict(state='evaluation_complete',model_path=str(target),recommended=approved,
 training_mode='guarded_focus_classifier_rows',validation_correct=[baseline['overall']['correct'],winner['overall']['correct']],
 validation_targets=baseline['overall']['positive_targets'],regression_correct=[oldhold['overall']['correct'],hn['overall']['correct']],updated_unix=time.time()))
