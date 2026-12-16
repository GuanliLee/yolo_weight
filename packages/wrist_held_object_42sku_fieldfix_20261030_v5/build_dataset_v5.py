import collections,json,os,pathlib,random,shutil,yaml
R=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v5');V4=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v4');D=R/'dataset_v5'
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
def link(source,dest):
    try:os.link(source,dest)
    except OSError:shutil.copyfile(source,dest)
def main():
    assert (R/'runtime/ANNOTATION_COMPLETE.json').exists() and (R/'review/visual_qa.json').exists()
    complete=json.loads((R/'runtime/ANNOTATION_COMPLETE.json').read_text())
    candidate_rows=json.loads((R/'manifests/candidates.json').read_text())
    assert complete['completed_views']==len({x['view_id'] for x in candidate_rows}) and not complete['failed_views']
    assert json.loads((R/'runtime/preparation_status.json').read_text())['state']=='ready_for_visual_qa'
    assert not D.exists()
    qa=json.loads((R/'review/visual_qa.json').read_text());assert qa['completed'];reject=set(qa['rejected_frame_ids']);overrides=qa.get('overrides',{})
    for split in ['train','val','field_dev','observed_v3_test','observed_v4_final']:
        for kind in ['images','labels']:(D/kind/split).mkdir(parents=True)
    required_qa=json.loads((R/'review/visual_qa/index.json').read_text())
    assert {x['frame_id'] for x in required_qa} <= set(qa['inspected_frame_ids'])
    records=[];excluded=[]
    for x in json.loads((V4/'dataset_v4/manifest.json').read_text()):
        split='observed_v4_final' if x['split']=='final_offline' else x['split'];image=D/'images'/split/(x['frame_id']+'.jpg');label=D/'labels'/split/(x['frame_id']+'.txt')
        link(x['image'],image);link(x['label'],label);records.append(dict(x,split=split,image=str(image),label=str(label),origin='retained_v4_'+x['origin']))
    meta={x['frame_id']:x for x in json.loads((R/'manifests/candidates.json').read_text())}
    for p in sorted((R/'review/annotations').glob('*.json')):
        bundle=json.loads(p.read_text())['records']
        for x in bundle:
            if x['frame_id'] in overrides:x['annotation']=dict(x['annotation'],**overrides[x['frame_id']])
        identities={x['annotation']['class_id'] for x in bundle if x['annotation']['presence']=='held' and x['annotation']['identity_reliable'] and x['annotation']['class_id']>=0}
        for row in bundle:
            fid=row['frame_id'];m=meta[fid];a=row['annotation'];reason=None;cid=None;box=None
            if fid in reject:reason='visual_QA_rejected'
            elif a['severe_visibility_problem']:reason='severe_visibility'
            elif a['presence']=='empty':
                if fid not in set(qa['inspected_frame_ids']):reason='unreviewed_empty'
            elif a['presence']=='held' and a['identity_reliable'] and a['extent_reliable'] and a['class_id']>=0 and len(a['bbox'])==4:
                if len(identities)>1:reason='within_grasp_identity_conflict'
                else:cid=a['class_id'];box=[z*([m['width'],m['height']][i%2])/1000 for i,z in enumerate(a['bbox'])]
            else:reason='uncertain_annotation'
            if reason:excluded.append(dict(frame_id=fid,split=m['split'],reason=reason));continue
            split='field_dev' if m['split']=='dev' else 'train';image=D/'images'/split/(fid+'.jpg');label=D/'labels'/split/(fid+'.txt');link(R/m['image_rel'],image)
            if cid is None:label.write_text('')
            else:
                x1,y1,x2,y2=box;w,h=m['width'],m['height'];label.write_text(f'{cid} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n')
            records.append(dict(frame_id=fid,image=str(image),label=str(label),split=split,source_group=m['source_group'],class_id=cid,bbox_xyxy=box,
                origin='v5_field_blind_annotation',source_episode=m['episode'],source_grade=m['source_grade'],phase3_slot=m['phase3_slot']))
    groups=collections.defaultdict(set)
    for x in records:groups[x['source_group']].add(x['split'])
    assert all(not ('train' in s and len(s)>1) for s in groups.values())
    # Canonical episode basename check protects field mirrors with different directory prefixes.
    plan=json.loads((R/'manifests/field_plan.json').read_text());field_ids={pathlib.PurePosixPath(e['id']).name:e['uuid'] for e in plan['episodes']};canonical=collections.defaultdict(set)
    for x in records:
        key=x['source_group'];base=pathlib.PurePosixPath(key).parent.name
        if base in field_ids:key='market2_uuid:'+field_ids[base]
        canonical[key].add(x['split'])
    assert all(not ('train' in s and len(s)>1) for s in canonical.values())
    names=yaml.safe_load((V4/'dataset_v4/data.yaml').read_text())['names'];active=sorted(map(int,json.loads(pathlib.Path('/opt/shared_assets/ligl/wrist42_held_20261029/source/sku42.json').read_text())))
    train=[x for x in records if x['split']=='train'];byclass=collections.defaultdict(list)
    for row in train:byclass[row['class_id']].append(row)
    focus=set(json.loads((R/'manifests/split_contract.json').read_text())['focus_classes']);targets={cid:max(len(byclass[cid]),220 if cid in focus else 120) for cid in active}
    confusion_groups=[[14,60,4,63],[2,10,12,61],[52,56,7],[22,59,3],[64,19,24],[40,41,46],[15,17,11,62],[48,49]]
    for group in confusion_groups:
        ids=[i for i in group if i in targets];n=max([220]+[targets[i] for i in ids])
        for i in ids:targets[i]=n
    rng=random.Random(202610305)
    def sample(rows,n):
        result=list(rows);bygroup=collections.defaultdict(list)
        for x in rows:bygroup[x['source_group']].append(x)
        keys=list(bygroup)
        while len(result)<n:
            rng.shuffle(keys)
            for key in keys:
                if len(result)>=n:break
                result.append(rng.choice(bygroup[key]))
        return result
    sampled=[]
    for cid in active:sampled.extend(sample(byclass[cid],targets[cid]))
    npos=len(sampled);sampled.extend(sample(byclass[None],round(npos/7)));rng.shuffle(sampled)
    (D/'train_balanced.txt').write_text('\n'.join(x['image'] for x in sampled)+'\n');val=[x for x in records if x['split'] in ('val','field_dev')]
    (D/'val.txt').write_text('\n'.join(x['image'] for x in val)+'\n')
    cfg=dict(path=str(D),train=str(D/'train_balanced.txt'),val=str(D/'val.txt'),names=names);(D/'data_balanced.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
    summary=dict(split_counts=dict(collections.Counter(x['split'] for x in records)),new_split_counts=dict(collections.Counter(x['split'] for x in records if x['origin']=='v5_field_blind_annotation')),
        training_entries_per_epoch=len(sampled),empty_entries_per_epoch=len(sampled)-npos,training_empty_unique=len(byclass[None]),excluded=len(excluded),source_group_train_eval_overlap=0,
        annotation_note='Blind model-assisted labels with temporal context and visual QA; not independent human gold standard. Task targets are not labels.',
        per_class=[dict(class_id=cid,name=names[cid],train=sum(x['class_id']==cid and x['split']=='train' for x in records),
            new_train=sum(x['class_id']==cid and x['split']=='train' and x['origin']=='v5_field_blind_annotation' for x in records),
            train_source_groups=len({x['source_group'] for x in records if x['class_id']==cid and x['split']=='train'}),
            field_dev=sum(x['class_id']==cid and x['split']=='field_dev' for x in records)) for cid in active],
        sampler_targets=targets,confusion_groups=confusion_groups,formal_untouched_test_available=False)
    write(D/'manifest.json',records);write(D/'exclusions.json',excluded);write(D/'BUILD_COMPLETE.json',summary);print(json.dumps(summary))
if __name__=='__main__':main()
