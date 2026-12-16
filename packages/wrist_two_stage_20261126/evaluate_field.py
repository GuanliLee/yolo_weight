"""Same post-close single-frame replay; no target hint, best-frame choice or voting."""
import json,sys,time,collections,hashlib
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
P=Path('/home/liguanli/wrist104_20261109');W=P/'v7_clear104_20261111';A=W/'audit_replay_20261120';D=Path('/opt/shared_assets/ligl/wrist_two_stage_20261126');S=Path('/opt/shared_assets/ligl/yolo_joint_supplement_20261124/main_shelf_refined_20261124_v2');sys.path.insert(0,str(A));from scripts.inference_viewer.wrist_policy import select_frame
sys.path.insert(0,str(S));from sku_classifier import make_model,preprocess,crop_image
# Load previously declared policies/helpers without executing detector evaluation.
source=(D/'evaluate_wrist.py').read_text();scope={};exec(source[source.index('def iou('):source.index('def gt(')],scope);iou=scope['iou'];scope={'iou':iou};exec(source[source.index('def apply('):source.index('def score(')],scope);apply=scope['apply']
cv2.setNumThreads(0);torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.12)
cfg=json.loads((A/'wrist_yolo.json').read_text());summary=json.loads((D/'summary.json').read_text());names=json.loads((W/'classes104.json').read_text());cases=json.loads((A/'manifest.json').read_text());chosen=[]
for c in cases:
 after=[f for f in c['seven'] if f['stage']=='after'];assert len(after)==3
 chosen.append(dict(key=c['key'],target=c['target'],target_id=c['target_id'],image=str(A/after[-1]['image_file']),uuid=c['uuid'],hand=c['hand']))
def dump(name,value):(D/name).write_text(json.dumps(value,ensure_ascii=False))
model=YOLO(str(W/'round_p_itoen_ginger_20261120/models/R_pair_quarter.pt'));cache=[];start=time.time();param=dict(imgsz=640,iou=.45,rect=False,end2end=False,max_det=100,device=0,verbose=False,save=False)
for at in range(0,len(chosen),12):
 batch=chosen[at:at+12];paths=[r['image'] for r in batch];native=model.predict(paths,conf=.25,**param);low=model.predict(paths,conf=.03,**param)
 for c,a,b in zip(batch,native,low):
  def ds(r):return [dict(class_id=int(cid),confidence=float(q),bbox=list(map(float,bb))) for cid,q,bb in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu(),r.boxes.xyxy.cpu())]
  cache.append(dict(c,width=a.orig_shape[1],height=a.orig_shape[0],native=ds(a),proposals=ds(b)))
 if at%120==0:print('FIELD_PROPOSALS',at,flush=True)
del model;torch.cuda.empty_cache();dump('field_raw_cache.json',cache)
def evaluate(f,rows):
 result=dict(image=dict(width=f['width'],height=f['height']),detections=[dict(r,bbox_xyxy=r['bbox'],center=dict(x=(r['bbox'][0]+r['bbox'][2])/2,y=(r['bbox'][1]+r['bbox'][3])/2)) for r in rows]);top=select_frame(result,cfg);cid=top['class_id'] if top else None
 return dict(predicted_id=cid,status='unknown' if cid is None else 'correct' if cid==f['target_id'] else 'wrong',selection=top)
def metric(frames):
 counts=collections.Counter(f['result']['status'] for f in frames);per={};cm=collections.Counter()
 for f in frames:
  p=per.setdefault(f['target'],dict(n=0,correct=0,wrong=0,unknown=0));p['n']+=1;p[f['result']['status']]+=1
  if f['result']['status']=='wrong':cm[(f['target'],names[str(f['result']['predicted_id'])])]+=1
 return dict(n=len(frames),counts=dict(counts),recognition=counts['correct']/len(frames),per_class=per,confusions=[dict(target=a,prediction=b,count=n) for (a,b),n in cm.most_common()])
baseline=[dict(f,detections=f['native'],result=evaluate(f,f['native'])) for f in cache];out=dict(scope='510 old successful A/B target-hand replay episodes, reused development diagnostic, NOT new blind field acceptance; fixed chronologically last post-close frame, no voting or ground-truth target input',methods={'YOLO_R':metric(baseline)},cases_method='one fixed frame per case');dump('field_YOLO_R_cases.json',baseline)
for tag,file in [('head_original',P/'head104_two_stage_20261122/classifier_runs/best.pth'),('shelf_real',S/'sku104_real_appearance_20261124.pth')]:
 cls=make_model();cls.load_state_dict(torch.load(file,map_location='cpu',weights_only=False)['state_dict']);cls.cuda().eval();reviewed=[]
 for f in cache:
  im=cv2.imread(f['image']);ts=[];valid=[]
  for r in f['proposals']:
   pic=crop_image(im,r['bbox'])
   if pic.size and min(pic.shape[:2])>=4:ts.append(preprocess(pic));valid.append(r)
  rr=[]
  with torch.inference_mode():
   for at in range(0,len(ts),64):
    with torch.autocast('cuda',dtype=torch.bfloat16):ps=cls(torch.stack(ts[at:at+64]).cuda()).float().softmax(1).cpu()
    for r,p in zip(valid[at:at+64],ps):
     v,ids=p.topk(2);rr.append(dict(r,YOLO_confidence=r['confidence'],classifier_id=int(ids[0]),classifier_probability=float(v[0]),classifier_margin=float(v[0]-v[1]),classifier_YOLO_probability=float(p[r['class_id']]),background_probability=float(p[104])))
  reviewed.append(dict(f,reviewed=rr))
 for policy,pc in summary['policies'].items():
  fs=[]
  for f in reviewed:ds=apply(f['reviewed'],pc);fs.append(dict(f,detections=ds,result=evaluate(f,ds)))
  m=metric(fs);m['fixed']=sum(a['result']['status']!='correct' and b['result']['status']=='correct' for a,b in zip(baseline,fs));m['new_regressions']=sum(a['result']['status']=='correct' and b['result']['status']!='correct' for a,b in zip(baseline,fs));key=tag+'_'+policy;out['methods'][key]=m;dump('field_'+key+'_cases.json',fs);print('FIELD_RESULT',key,m['counts'],'fixed',m['fixed'],'regressions',m['new_regressions'],flush=True)
 del cls;torch.cuda.empty_cache()
# Inspect classifier training provenance against the exact wrist-validation paths.
valpaths={r['image'] for r in json.loads((D/'raw_cache.json').read_text())};provenance={}
for label,file in [('original_head',P/'head104_two_stage_20261122/crop_dataset/index.json'),('shelf_real',S.parent/'real_classifier_round/train_index.json')]:
 if file.exists():
  rows=json.loads(file.read_text());train=[r for r in rows if r.get('split','train')=='train'];sources={r.get('source_image',r.get('image')) for r in train};provenance[label]=dict(training_records=len(train),exact_source_path_overlap_with_wrist_validation=sorted(sources&valpaths),note='Exact path comparison only; not a proof of source-episode or pixel-hash independence.')
out['training_provenance_path_check']=provenance;out['seconds']=time.time()-start;dump('field_summary.json',out);(D/'FIELD_COMPLETE').touch();print('FIELD_COMPARISON_COMPLETE',out['methods']['YOLO_R']['counts'],round(out['seconds'],1),flush=True)
