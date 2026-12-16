import collections,json,os,pathlib,random,shutil,yaml
R=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v3')
V=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v2')
D=R/'dataset_v3';CORE={2,10,40,41};FOCUS={2,10,39,40,41,44,48,49}
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def link(a,b):
 try:os.link(a,b)
 except OSError:shutil.copyfile(a,b)
def main():
 assert (R/'runtime/ANNOTATION_COMPLETE.json').exists()
 assert (R/'review/visual_qa.json').exists()
 assert not D.exists()
 for s in ['train','val','fresh_test']:
  for k in ['images','labels']:(D/k/s).mkdir(parents=True)
 records=[];excluded=[];seen=set()
 for x in json.loads((V/'dataset_v2/manifest.json').read_text()):
  if x['split']=='test_new':continue
  out={**x,'origin':'v2_'+x['origin']};im=D/'images'/x['split']/(x['frame_id']+'.jpg');lb=D/'labels'/x['split']/(x['frame_id']+'.txt');link(x['image'],im);link(x['label'],lb);out.update(image=str(im),label=str(lb));records.append(out);seen.add(x['frame_id'])
 meta={x['frame_id']:x for x in json.loads((R/'manifests/candidates.json').read_text())};states=json.loads((R/'manifests/video_state_gate.json').read_text())['views'];qa=json.loads((R/'review/visual_qa.json').read_text());rejected=set(qa.get('rejected_frame_ids',[]))
 for p in sorted((R/'review/annotations').glob('*.json')):
  bundle=json.loads(p.read_text());classes={x['annotation']['class_id'] for x in bundle['records'] if x['annotation']['presence']=='held' and x['annotation']['identity_reliable']}
  for x in bundle['records']:
   fid=x['frame_id'];m=meta[fid];a=x['annotation'];reason=None;cid=None;box=None
   if fid in rejected:reason='visual_QA_rejected'
   elif a['severe_visibility_problem']:reason='severe_visibility'
   elif a['presence']=='empty' and a['identity_reliable']:
    cid=None;box=None
   elif a['presence']=='held' and a['identity_reliable'] and a['extent_reliable'] and a['class_id']>=0 and len(a['bbox'])==4:
    if len(classes)>1:reason='inconsistent_held_identity'
    elif states[m['view_id']]['frames'][str(m['frame_index'])]['near_terminal_gripper_state'] is not True:reason='precontact_state_positive_excluded'
    else:cid=a['class_id'];box=[v*([m['width'],m['height']][i%2])/1000 for i,v in enumerate(a['bbox'])]
   else:reason='uncertain_annotation'
   if reason:excluded.append(dict(frame_id=fid,reason=reason,split=m['split']));continue
   s={'dev':'val'}.get(m['split'],m['split']);im=D/'images'/s/(fid+'.jpg');lb=D/'labels'/s/(fid+'.txt');link(R/m['image_rel'],im)
   if cid is None:lb.write_text('')
   else:
    x1,y1,x2,y2=box;w,h=m['width'],m['height'];lb.write_text(f'{cid} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n')
   records.append(dict(frame_id=fid,source_group=m['source_group'],split=s,class_id=cid,bbox_xyxy=box,image=str(im),label=str(lb),origin='v3_direct_annotation',annotation_method='independent_vision_with_source_state_and_visual_spotcheck',image_sha256=m['sha256']))
 group_splits=collections.defaultdict(set)
 for x in records:group_splits[x['source_group']].add(x['split'])
 assert all(len(v)==1 for v in group_splits.values())
 names=yaml.safe_load((V/'dataset_v2/data.yaml').read_text())['names'];cfg=dict(path=str(D),train='images/train',val='images/val',test='images/fresh_test',names=names)
 (D/'data.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
 train=[x for x in records if x['split']=='train'];byclass=collections.defaultdict(list)
 for x in train:byclass[x['class_id']].append(x)
 rng=random.Random(20261029);sampled=[]
 def add_balanced(rows,minimum):
  chosen=list(rows);groups=collections.defaultdict(list)
  for row in rows:groups[row['source_group']].append(row)
  keys=sorted(groups)
  while len(chosen)<minimum:
   rng.shuffle(keys)
   for key in keys:
    if len(chosen)>=minimum:break
    chosen.append(rng.choice(groups[key]))
  return chosen
 for cid,rows in sorted(byclass.items(),key=lambda t:-1 if t[0] is None else t[0]):
  if cid is None:continue
  sampled.extend(add_balanced(rows,200 if cid in CORE else 140 if cid in FOCUS else 36))
 positive_entries=len(sampled);neg=byclass[None];assert neg;sampled.extend(add_balanced(neg,round(positive_entries/3)));rng.shuffle(sampled)
 (D/'train_balanced.txt').write_text('\n'.join(x['image'] for x in sampled)+'\n');cfg['train']=str(D/'train_balanced.txt');(D/'data_balanced.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
 summary=dict(unique_images=len(records),split_counts=dict(collections.Counter(x['split'] for x in records)),
  new_split_counts=dict(collections.Counter(x['split'] for x in records if x['origin']=='v3_direct_annotation')),
  new_positives=sum(x['class_id'] is not None and x['origin']=='v3_direct_annotation' for x in records),new_empty=sum(x['class_id'] is None and x['origin']=='v3_direct_annotation' for x in records),
  train_empty_images=len(neg),training_entries_per_epoch=len(sampled),empty_entries_per_epoch=len(sampled)-positive_entries,
  source_group_leaks=0,annotation_method='Direct model-assisted labels plus state and visual QA; no new optical-flow propagation',
  fresh_test_used_for_training_or_selection=False,fresh_test_source_rule=json.loads((R/'manifests/split_contract.json').read_text())['fresh_test_rule'],
  per_focus_class=[dict(class_id=cid,name=names[cid],train=sum(x['split']=='train' and x['class_id']==cid for x in records),new_train=sum(x['split']=='train' and x['class_id']==cid and x['origin']=='v3_direct_annotation' for x in records),val=sum(x['split']=='val' and x['class_id']==cid for x in records),fresh_test=sum(x['split']=='fresh_test' and x['class_id']==cid for x in records)) for cid in sorted(FOCUS)])
 write(D/'manifest.json',records);write(D/'exclusions.json',excluded);write(D/'BUILD_COMPLETE.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
