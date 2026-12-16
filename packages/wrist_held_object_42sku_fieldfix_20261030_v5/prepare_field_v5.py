"""Freeze grouped development partitions; fetch authorized episode media and sample transport."""
import collections,concurrent.futures,json,pathlib,random,shutil,time,urllib.parse,urllib.request
import cv2,numpy as np

ROOT=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v5')
AUDIT=pathlib.Path('/opt/shared_assets/ligl/wrist_v4_field_error_audit_20261030')
V4=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v4')
BASE='http://INTERNAL_HOST:2889'
FOCUS={2,3,4,7,10,11,12,14,15,17,19,21,22,24,40,41,46,52,56,59,60,61,62,63,64}
cv2.setNumThreads(1)

def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)

def get_json(url):
    with urllib.request.urlopen(url,timeout=30) as response:return json.load(response)

def norm(name):return str(name).lower().replace('mirinda','miranda')

def plan():
    snap=json.loads((AUDIT/'records_snapshot.json').read_text())
    hands=json.loads((AUDIT/'control_frame_index.json').read_text())['rows']
    ids={r['episode'] for r in hands};episodes=[r for r in snap['records'] if r['id'] in ids]
    names=json.loads(pathlib.Path('/opt/shared_assets/ligl/wrist42_held_20261029/source/sku42.json').read_text())
    name_to_id={norm(v):int(k) for k,v in names.items()}
    inherited=collections.defaultdict(set)
    for x in json.loads((V4/'dataset_v4/manifest.json').read_text()):
        inherited[pathlib.PurePosixPath(x['source_group']).parent.name].add(x['split'])
    legacy=json.loads(pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v3/reports/v3_legacy_regression.json').read_text())['cases']
    for x in legacy:inherited[pathlib.PurePosixPath(x['source_group']).parent.name].add('legacy')
    assignment={};locked={};rng=random.Random(202610305);order=list(episodes);rng.shuffle(order)
    for i,r in enumerate(order):
        old=inherited.get(pathlib.PurePosixPath(r['id']).name,set())
        if old:
            assert not ('train' in old and len(old)>1),(r['id'],old)
            assignment[r['id']]='train' if old=={'train'} else 'dev';locked[r['id']]=sorted(old)
        else:assignment[r['id']]='dev' if i%4==0 else 'train'
    byclass=collections.defaultdict(set)
    for h in hands:byclass[name_to_id[norm(h['task_target'])]].add(h['episode'])
    # Add development groups until each sufficiently represented requested SKU has >=2.
    # This uses sampling hints only, before any v5 annotation or inference.
    for cid,groups in sorted(byclass.items(),key=lambda z:(len(z[1]),z[0])):
        target=2 if len(groups)>=4 else 1
        choices=sorted(g for g in groups if g not in locked and assignment[g]=='train');rng.shuffle(choices)
        for g in choices:
            if sum(assignment[x]=='dev' for x in groups)>=target:break
            if all(sum(assignment[x]=='train' for x in gs)>2 for gs in byclass.values() if g in gs and len(gs)>=4):assignment[g]='dev'
    views=[]
    for h in hands:
        cid=name_to_id[norm(h['task_target'])];v=dict(h,view_id=h['uuid']+'_'+h['hand'],source_group='market2_uuid:'+h['uuid'],
             split=assignment[h['episode']],source_task_sku_id=cid,annotate=cid in FOCUS or h['human_grade']=='F')
        views.append(v)
    write(ROOT/'manifests/field_plan.json',dict(directory=snap['directory'],episodes=episodes,views=views))
    write(ROOT/'manifests/split_contract.json',dict(seed=202610305,unit='whole episode UUID, both hands together',
         assignments=assignment,locked_prior_sources=locked,groups=dict(collections.Counter(assignment.values())),
         annotation_views=sum(v['annotate'] for v in views),focus_classes=sorted(FOCUS),
         source_label_rule='Task names select sampling strata only, never ground truth. Blind annotation and visual QA required.',
         test_policy='All221 reports have been observed. New field dev is grouped regression, not an untouched formal-release test. Old v4 holdouts remain excluded from training.'))
    return json.loads((ROOT/'manifests/field_plan.json').read_text())

def collect_episode(job):
    episode,views,directory=job;meta_path=ROOT/'metadata'/(episode['uuid']+'.json')
    deadline=time.time()+600
    while True:
        detail=get_json(BASE+'/api/episode?'+urllib.parse.urlencode(dict(directory=directory,id=episode['id'])))
        write(meta_path,detail)
        videos={v['camera']:v for v in detail.get('videos',[])}
        if all(videos.get('cam_'+v['hand']+'_wrist',{}).get('status')=='ready' for v in views):break
        if time.time()>deadline:raise RuntimeError('media preparation timeout '+episode['id'])
        time.sleep(2)
    phases=detail['phases'];transport=next(p for p in phases if p['phase']=='transport');grasp=next(p for p in phases if p['phase']=='grasp')
    candidates=[];contexts={};nine=[]
    for view in views:
        vid=view['view_id'];video=ROOT/'videos'/(vid+'.mp4')
        if not video.exists():
            if shutil.disk_usage(ROOT).free<9*1024**3:raise RuntimeError('Free space below 9GiB reserve')
            url=urllib.parse.urljoin(BASE,videos['cam_'+view['hand']+'_wrist']['url'])
            assert urllib.parse.urlsplit(url).netloc=='INTERNAL_HOST:2889'
            part=video.with_suffix('.part')
            with urllib.request.urlopen(url,timeout=90) as response,part.open('wb') as out:shutil.copyfileobj(response,out)
            part.replace(video)
        cap=cv2.VideoCapture(str(video));assert cap.isOpened()
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        a=transport['start_frame'];n=transport['frames'];trim=int(n*.1)
        indices=np.linspace(a+trim,a+n-1-trim,9,dtype=int).tolist()
        assert indices[-1]<total and abs(fps-30)<.1,(total,indices,fps)
        for slot,index in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,im=cap.read();assert ok
            fid='v5_'+vid+'_f%06d'%index;rel='images/phase3/'+fid+'.jpg'
            assert cv2.imwrite(str(ROOT/rel),im,[cv2.IMWRITE_JPEG_QUALITY,95])
            row=dict(frame_id=fid,view_id=vid,image_rel=rel,source_group=view['source_group'],episode=episode['id'],
                     uuid=episode['uuid'],split=view['split'],camera_side=view['hand'],frame_index=index,phase3_slot=slot,
                     source_task_sku_id=view['source_task_sku_id'],source_task_sku_name=view['task_target'],
                     source_grade=view['human_grade'],width=im.shape[1],height=im.shape[0],
                     original_video=str(video),sha256=None,label_status='unannotated; task label is not ground truth')
            nine.append(row)
            if view['annotate'] and slot in (0,4,8):candidates.append(row)
        ctx=[]
        for fraction in (.15,.5,.90):
            index=int(grasp['start_frame']+fraction*(grasp['frames']-1));cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,im=cap.read();assert ok
            rel='images/context/'+vid+'_f%06d.jpg'%index;assert cv2.imwrite(str(ROOT/rel),im,[cv2.IMWRITE_JPEG_QUALITY,95]);ctx.append(dict(image_rel=rel,frame_index=index,role='preceding_context_only'))
        contexts[vid]=ctx;cap.release()
    return dict(candidates=candidates,contexts=contexts,nine=nine)

def main():
    plan_path=ROOT/'manifests/field_plan.json';p=json.loads(plan_path.read_text()) if plan_path.exists() else plan()
    byepisode=collections.defaultdict(list)
    for v in p['views']:byepisode[v['episode']].append(v)
    results=[];errors=[]
    jobs=[(e,byepisode[e['id']],p['directory']) for e in p['episodes']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(collect_episode,j):j[0]['id'] for j in jobs}
        for f in concurrent.futures.as_completed(tasks):
            try:results.append(f.result())
            except Exception as e:errors.append(dict(episode=tasks[f],error=repr(e)))
            status=dict(completed=len(results),planned=len(jobs),errors=errors,annotation_frames=sum(len(r['candidates']) for r in results))
            write(ROOT/'runtime/extraction_progress.json',status);print(json.dumps(status),flush=True)
    candidates=[x for r in results for x in r['candidates']];nine=[x for r in results for x in r['nine']];contexts={k:v for r in results for k,v in r['contexts'].items()}
    write(ROOT/'manifests/candidates.json',candidates);write(ROOT/'manifests/phase3_nine.json',nine);write(ROOT/'manifests/context.json',contexts)
    if errors:raise RuntimeError('Some source episodes unavailable; inspect extraction_progress.json')
    write(ROOT/'runtime/EXTRACTION_COMPLETE.json',dict(episodes=len(results),views=len(p['views']),frames=len(nine),annotation_frames=len(candidates)))

if __name__=='__main__':main()
