import collections,json,os,pathlib,random,shutil,yaml
R=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v4');V=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v3');D=R/'dataset_v4'
HARD={4,15,35,39,40,41,43,2,10,46,47,52,56,59,62,48,49}
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def link(a,b):
 try:os.link(a,b)
 except OSError:shutil.copyfile(a,b)
def main():
 assert (R/'runtime/ANNOTATION_COMPLETE.json').exists();assert (R/'review/visual_qa.json').exists();assert not D.exists()
 for s in ['train','val','observed_v3_test','final_offline']:
  for k in ['images','labels']:(D/k/s).mkdir(parents=True)
 records=[];excluded=[]
 for x in json.loads((V/'dataset_v3/manifest.json').read_text()):
  s='observed_v3_test' if x['split']=='fresh_test' else x['split'];im=D/'images'/s/(x['frame_id']+'.jpg');lb=D/'labels'/s/(x['frame_id']+'.txt');link(x['image'],im);link(x['label'],lb)
  records.append({**x,'split':s,'origin':'v3_'+x['origin'],'image':str(im),'label':str(lb)})
 meta={x['frame_id']:x for x in json.loads((R/'manifests/candidates.json').read_text())};states=json.loads((R/'manifests/video_state_gate.json').read_text())['views'];qa=json.loads((R/'review/visual_qa.json').read_text());reject=set(qa.get('rejected_frame_ids',[]))
 complete=json.loads((R/'runtime/ANNOTATION_COMPLETE.json').read_text());assert complete['completed_views']==len({x['view_id'] for x in meta.values()});assert not complete['failed_views']
 for p in sorted((R/'review/annotations').glob('*.json')):
  rows=json.loads(p.read_text())['records'];identities={x['annotation']['class_id'] for x in rows if x['annotation']['presence']=='held' and x['annotation']['identity_reliable'] and x['annotation']['class_id']>=0}
  for x in rows:
   fid=x['frame_id'];m=meta[fid];a=x['annotation'];reason=None;cid=None;box=None;state=states[m['view_id']]['frames'][str(m['frame_index'])]['near_terminal_gripper_state']
   if fid in reject:reason='visual_QA_rejected'
   elif a['severe_visibility_problem']:reason='severe_visibility'
   elif a['presence']=='empty' and a['identity_reliable']:pass
   elif a['presence']=='held' and a['identity_reliable'] and a['extent_reliable'] and a['class_id']>=0 and len(a['bbox'])==4:
    if len(identities)>1:reason='inconsistent_identity_within_grasp'
    elif state is not True:reason='preterminal_positive_excluded'
    else:cid=a['class_id'];box=[z*([m['width'],m['height']][i%2])/1000 for i,z in enumerate(a['bbox'])]
   else:reason='uncertain_annotation'
   if reason:excluded.append(dict(frame_id=fid,split=m['split'],reason=reason));continue
   s={'dev':'val'}.get(m['split'],m['split']);im=D/'images'/s/(fid+'.jpg');lb=D/'labels'/s/(fid+'.txt');link(R/m['image_rel'],im)
   if cid is None:lb.write_text('')
   else:
    x1,y1,x2,y2=box;w,h=m['width'],m['height'];lb.write_text(f'{cid} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n')
   records.append(dict(frame_id=fid,image=str(im),label=str(lb),split=s,source_group=m['source_group'],class_id=cid,bbox_xyxy=box,origin='v4_direct_annotation',near_terminal_gripper_state=state,source_grade=m['source_grade'],image_sha256=m['sha256']))
 groups=collections.defaultdict(set)
 for x in records:groups[x['source_group']].add(x['split'])
 assert all(len(s)==1 for s in groups.values());assert len({x['frame_id'] for x in records})==len(records)
 hold=json.loads((V/'reports/v3_legacy_regression.json').read_text())['cases'];assert not ({x['source_group'] for x in records if x['split']=='train'}&{c['source_group'] for c in hold})
 names=yaml.safe_load((V/'dataset_v3/data.yaml').read_text())['names'];cfg=dict(path=str(D),train='images/train',val='images/val',test='images/final_offline',names=names);(D/'data.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
 train=[x for x in records if x['split']=='train'];byclass=collections.defaultdict(list)
 for x in train:byclass[x['class_id']].append(x)
 rng=random.Random(20261030)
 def balanced(rows,minimum):
  assert rows;chosen=list(rows);bygroup=collections.defaultdict(list)
  for x in rows:bygroup[x['source_group']].append(x)
  keys=sorted(bygroup)
  while len(chosen)<minimum:
   rng.shuffle(keys)
   for key in keys:
    if len(chosen)>=minimum:break
    chosen.append(rng.choice(bygroup[key]))
  return chosen
 targets={cid:(160 if cid in HARD else 100) for cid in byclass if cid is not None}
 confusion_groups=[[2,10],[4,15],[35,39],[40,41,43],[46,47],[52,56],[17,21,22,59,62],[48,49]]
 for group in confusion_groups:
  existing=[cid for cid in group if cid in targets];target=max([160]+[len(byclass[cid]) for cid in existing])
  for cid in existing:targets[cid]=max(targets[cid],target)
 sampled=[]
 for cid,rows in sorted(byclass.items(),key=lambda x:-1 if x[0] is None else x[0]):
  if cid is not None:sampled.extend(balanced(rows,targets[cid]))
 npos=len(sampled);sampled.extend(balanced(byclass[None],round(npos/9)));rng.shuffle(sampled)
 (D/'train_balanced.txt').write_text('\n'.join(x['image'] for x in sampled)+'\n');cfg['train']=str(D/'train_balanced.txt');(D/'data_balanced.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
 active=sorted(map(int,json.loads(pathlib.Path('/opt/shared_assets/ligl/wrist42_held_20261029/source/sku42.json').read_text())))
 summary=dict(unique_images=len(records),split_counts=dict(collections.Counter(x['split'] for x in records)),new_split_counts=dict(collections.Counter(x['split'] for x in records if x['origin']=='v4_direct_annotation')),training_entries_per_epoch=len(sampled),empty_entries_per_epoch=len(sampled)-npos,training_empty_unique=len(byclass[None]),source_group_leaks=0,final_used_for_training_or_selection=False,per_class=[dict(class_id=cid,name=names[cid],train=sum(x['class_id']==cid and x['split']=='train' for x in records),train_source_groups=len({x['source_group'] for x in records if x['class_id']==cid and x['split']=='train'}),new_train=sum(x['class_id']==cid and x['split']=='train' and x['origin']=='v4_direct_annotation' for x in records),val=sum(x['class_id']==cid and x['split']=='val' for x in records),final_offline=sum(x['class_id']==cid and x['split']=='final_offline' for x in records)) for cid in active],new_empty_state_counts=dict(collections.Counter(str(x['near_terminal_gripper_state']) for x in records if x['origin']=='v4_direct_annotation' and x['class_id'] is None)),annotation_note='Model-assisted references with recorded-state proxy and sampled visual QA, not complete independent human gold standard.',final_source_rule=json.loads((R/'manifests/split_contract.json').read_text())['final_rule'])
 summary['confusion_group_sampling_targets']=targets;summary['confusion_groups']=confusion_groups
 write(D/'manifest.json',records);write(D/'exclusions.json',excluded);write(D/'BUILD_COMPLETE.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
