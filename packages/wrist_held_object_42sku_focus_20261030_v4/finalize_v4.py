"""Freeze selected weights, then assess final_offline once. No tuning after this."""
import json,pathlib,shutil,time
from evaluate_candidates_v4 import R,WEIGHTS,E,save,compact,datasets,evaluate
def main():
 comparison=json.loads((R/'reports/development_comparison.json').read_text());winner=comparison['selected'];selection=R/'reports/frozen_selection.json';assert not selection.exists()
 save(selection,dict(frozen_unix=time.time(),selected=winner,development_eligible=comparison['eligible_count'],final_test_read_for_inference=False,policy='Freeze after all development-only trials. Final results cannot be used to choose another checkpoint.'))
 rows=json.loads((R/'dataset_v4/manifest.json').read_text());final=[x for x in rows if x['split']=='final_offline'];assert final
 _,oldids,v2ids=datasets();packs={}
 for name,w in {**WEIGHTS,'v4':pathlib.Path(winner['weights'])}.items():packs[name]=evaluate(w,final,name+'_final_offline',oldids,v2ids)
 q=packs['v4']['overall'];baseline=[packs[k]['overall'] for k in WEIGHTS]
 testpass=q['correct']>=max(p['correct'] for p in baseline) and q['wrong_class']<=min(p['wrong_class'] for p in baseline) and q['empty_false_positives']<=min(p['empty_false_positives'] for p in baseline)
 covered=[c['class_id'] for c in packs['v4']['per_class'] if c['positive_targets']];coverage=len(covered)==42;offline_pass=winner['eligible'] and testpass and coverage
 target=R/'models/wrist_held_object_42sku_focus_20261030_v4_candidate.pt';shutil.copy2(winner['weights'],target)
 report=dict(created_unix=time.time(),model_path=str(target),formal_release=False,offline_checks_passed=offline_pass,recommended_for_field_trial=offline_pass,release_status='offline_checks_passed_pending_live_acceptance' if offline_pass else 'candidate_offline_gaps_remain',selection=comparison,dataset=json.loads((R/'dataset_v4/BUILD_COMPLETE.json').read_text()),final_offline={k:compact(v) for k,v in packs.items()},gates=dict(development_and_observed_regression=winner['eligible'],final_not_worse_than_all_baselines=testpass,final_positive_coverage_42_classes=coverage,new_live_recordings_available=False,live_robot_acceptance_completed=False),protocol=E.PROTOCOL,limitations='New references are model-assisted with visual QA, not full independent human gold labels. Final source groups absent from known manifests/candidates, but undocumented old pretraining exposure cannot be excluded. Multiple frames within grasp groups are correlated. V3 test and legacy regression are now observed development guards. No new Oct29-30 field recordings or live robot test are available. Empty/held telemetry flags are position proxies, not measured grasp success. This is a candidate weight, not a certified production release.')
 report['training_trials']=[dict(name=p.parent.name,**json.loads(p.read_text())) for p in sorted((R/'runs').glob('*/training_audit.json'))]
 save(R/'reports/release_evaluation.json',report);save(R/'runtime/EVALUATION_COMPLETE.json',dict(model_path=str(target),formal_release=False,offline_checks_passed=offline_pass,development_gates=winner['gates'],final_correct={k:p['overall']['correct'] for k,p in packs.items()},final_positive_targets=q['positive_targets'],final_wrong={k:p['overall']['wrong_class'] for k,p in packs.items()},final_empty_fp={k:p['overall']['empty_false_positives'] for k,p in packs.items()},final_empty_frames=q['empty_frames'],final_covered_classes=len(covered)))
 print(json.dumps(json.loads((R/'runtime/EVALUATION_COMPLETE.json').read_text())),flush=True)
if __name__=='__main__':main()
