"""Frozen wrist detector + separately trained SKU classifiers, whole-frame validation."""
import os,sys,json,time,hashlib,collections,traceback
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
P=Path('/home/liguanli/wrist104_20261109');W=P/'v7_clear104_20261111';PAIR=W/'round_p_itoen_ginger_20261120';D=Path('/opt/shared_assets/ligl/wrist_two_stage_20261126');D.mkdir(exist_ok=True)
SHELF=Path('/opt/shared_assets/ligl/yolo_joint_supplement_20261124/main_shelf_refined_20261124_v2');sys.path.insert(0,str(SHELF));from sku_classifier import make_model,preprocess,crop_image
cv2.setNumThreads(0);torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.12);torch.manual_seed(261126)
names=json.loads((W/'classes104.json').read_text());assert names==json.loads((SHELF/'classes104.json').read_text())
weight=PAIR/'models/R_pair_quarter.pt';paths=list(dict.fromkeys((PAIR/'dataset_r_pair104/val_merged.txt').read_text().splitlines()));assert len(paths)==1759
BASEPARAM=dict(imgsz=640,iou=.45,rect=False,end2end=False,max_det=100,device=0,verbose=False,save=False)
def dump(file,value):q=D/(file+'.tmp');q.write_text(json.dumps(value,ensure_ascii=False));q.replace(D/file)
def rows(r):return [dict(class_id=int(c),confidence=float(s),bbox=list(map(float,b))) for c,s,b in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu(),r.boxes.xyxy.cpu())]
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
def gt(path):
 im=cv2.imread(path);assert im is not None,path;h,w=im.shape[:2];items=[]
 for line in Path(path.replace('/images/','/labels/')).with_suffix('.txt').read_text().splitlines():
  if not line.strip():continue
  c,x,y,bw,bh=map(float,line.split());items.append(dict(class_id=int(c),bbox=[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
 assert len(items)<=1,path
 return im,items
start=time.time()
if not (D/'raw_cache.json').exists():
 detector=YOLO(str(weight));assert {str(k):v for k,v in detector.names.items()}==names;cache=[]
 for at in range(0,len(paths),12):
  batch=paths[at:at+12];native=detector.predict(batch,conf=.25,**BASEPARAM);low=detector.predict(batch,conf=.03,**BASEPARAM)
  for path,a,b in zip(batch,native,low):im,objects=gt(path);cache.append(dict(image=path,width=im.shape[1],height=im.shape[0],objects=objects,native=rows(a),proposals=rows(b)))
  if at%120==0:print('YOLO_CACHE',at,len(paths),round(time.time()-start,1),flush=True)
 dump('raw_cache.json',cache);del detector;torch.cuda.empty_cache()
else:cache=json.loads((D/'raw_cache.json').read_text())
print('YOLO_CACHE_COMPLETE',len(cache),flush=True)
# Fixed policies declared before evaluating any variant. GT is used only for scoring.
policies={
 'conservative':dict(protect=.9,minimum=.9,margin=.15,recovery=False),
 'recovery':dict(protect=.9,minimum=.9,margin=.15,recovery=True),
 'classifier_strict':dict(protect=2.,minimum=.9,margin=.15,recovery=True),
}
def apply(ds,cfg):
 out=[]
 for r in ds:
  y=r['confidence'];cid=r['classifier_id'];p=r['classifier_probability'];margin=r['classifier_margin']
  if y>=cfg['protect']:out.append(dict(r,decision='protected_YOLO'));continue
  if r['background_probability']>=.9:continue
  if y<.25 and (not cfg['recovery'] or p<.98 or margin<.2):continue
  if cid<104 and p>=cfg['minimum'] and margin>=cfg['margin'] and (cid==r['class_id'] or p-r['classifier_YOLO_probability']>=.15):out.append(dict(r,class_id=cid,confidence=p,decision='classifier'))
  elif y>=.25 and cfg['protect']<2:out.append(dict(r,decision='YOLO_fallback'))
 # Class-agnostic duplicate suppression, ordered by original localization confidence.
 kept=[]
 for r in sorted(out,key=lambda r:r.get('YOLO_confidence',r.get('confidence',0)),reverse=True):
  if not any(iou(r['bbox'],q['bbox'])>.45 for q in kept):kept.append(r)
 return kept

def score(frame,ds):
 objects=frame['objects'];top=None
 if not objects:return dict(status='false_positive' if ds else 'correct_empty',extra=len(ds),accepted=len(ds))
 target=objects[0];matched=[r for r in ds if iou(target['bbox'],r['bbox'])>=.5];top=max(matched,key=lambda r:r['confidence']) if matched else None
 return dict(status='miss' if top is None else ('correct' if top['class_id']==target['class_id'] else 'wrong'),target_id=target['class_id'],predicted_id=top['class_id'] if top else None,extra=len(ds)-(1 if top else 0),accepted=len(ds))
def metrics(frames):
 counts=collections.Counter(f['metric']['status'] for f in frames);per={};conf=collections.Counter()
 for f in frames:
  m=f['metric']
  if 'target_id' not in m:continue
  n=names[str(m['target_id'])];s=per.setdefault(n,dict(n=0,correct=0,wrong=0,miss=0));s['n']+=1;s[m['status']]+=1
  if m['status']=='wrong':conf[(n,names[str(m['predicted_id'])])]+=1
 positive=sum(v['n'] for v in per.values());empty=len(frames)-positive;extra=sum(f['metric']['extra'] for f in frames);correct=counts['correct'];wrong=counts['wrong'];accepted=sum(f['metric']['accepted'] for f in frames)
 return dict(frames=len(frames),positive=positive,empty=empty,classes_evaluated=len(per),counts=dict(counts),positive_recognition=correct/positive,overall_frame_correct=(correct+counts['correct_empty'])/len(frames),empty_false_image_rate=counts['false_positive']/empty,extra_boxes=extra,accepted_boxes=accepted,SKU_precision=correct/max(1,accepted),per_class=per,confusions=[dict(target=a,prediction=b,count=n) for (a,b),n in conf.most_common()])
baseline=[dict(f,detections=f['native'],metric=score(f,f['native'])) for f in cache];summary=dict(scope='Fixed development wrist validation reused for prior tuning, not a new blind test; no temporal voting. All actual predictions originate from YOLO proposals, never GT boxes.',weights=dict(YOLO=str(weight)),inference_parameters=BASEPARAM,policies=policies,models={'YOLO_R':metrics(baseline)},provenance={})
dump('YOLO_R_cases.json',baseline)
classifier_paths={'head_original':P/'head104_two_stage_20261122/classifier_runs/best.pth','shelf_real':SHELF/'sku104_real_appearance_20261124.pth'}
for tag,file in classifier_paths.items():
 if not file.exists():continue
 cp=D/(tag+'_reviewed.json');model=make_model();state=torch.load(file,map_location='cpu',weights_only=False);model.load_state_dict(state['state_dict']);model.cuda().eval();reviewed=[];oracle_correct=oracle_n=0
 if cp.exists():reviewed=json.loads(cp.read_text())
 else:
  for at,f in enumerate(cache):
   im=cv2.imread(f['image']);ds=f['proposals'];tensors=[];valid=[]
   for r in ds:
    pic=crop_image(im,r['bbox'])
    if pic.size and min(pic.shape[:2])>=4:tensors.append(preprocess(pic));valid.append(r)
   rr=[]
   with torch.inference_mode():
    for offset in range(0,len(tensors),64):
     with torch.autocast('cuda',dtype=torch.bfloat16):pr=model(torch.stack(tensors[offset:offset+64]).cuda()).float().softmax(1).cpu()
     for r,p in zip(valid[offset:offset+64],pr):
      vals,ids=p.topk(2);rr.append(dict(r,YOLO_confidence=r['confidence'],classifier_id=int(ids[0]),classifier_probability=float(vals[0]),classifier_margin=float(vals[0]-vals[1]),classifier_YOLO_probability=float(p[r['class_id']]),background_probability=float(p[104])))
   reviewed.append(dict(f,reviewed=rr))
   if at%250==0:print('CLASSIFY',tag,at,round(time.time()-start,1),flush=True)
  dump(tag+'_reviewed.json',reviewed)
 for policy,cfg in policies.items():
  frames=[]
  for f in reviewed:ds=apply(f['reviewed'],cfg);frames.append(dict(f,detections=ds,metric=score(f,ds)))
  m=metrics(frames);reg=[];fix=[]
  for a,b in zip(baseline,frames):
   if a['metric']['status']=='correct' and b['metric']['status']!='correct':reg.append(b['image'])
   if a['metric']['status']!='correct' and b['metric']['status']=='correct':fix.append(b['image'])
  m.update(fixed=len(fix),new_regressions=len(reg),regression_images=reg,classifier=str(file));key=tag+'_'+policy;summary['models'][key]=m;dump(key+'_cases.json',frames);print('RESULT',key,json.dumps({k:v for k,v in m.items() if k not in ['per_class','confusions','regression_images']}),flush=True)
 del model;torch.cuda.empty_cache();dump('summary.json',summary)
summary['seconds']=time.time()-start;summary['weights']['YOLO_SHA256']=hashlib.sha256(weight.read_bytes()).hexdigest();dump('summary.json',summary);(D/'COMPLETE').touch();print('WRIST_COMPARISON_COMPLETE',round(summary['seconds'],1),flush=True)
