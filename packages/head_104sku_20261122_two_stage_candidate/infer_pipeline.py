"""Deployable image-only YOLO26m + optional SKU crop classification, no API/GT."""
import json,time
from pathlib import Path
import cv2,numpy as np,torch
from sku_classifier import make_model,preprocess,crop_image
def nms(detections,threshold=.70,containment=None,fusion=None):
 def overlap(a,b):
  z=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return z/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-z)
 if fusion:
  merged=[]
  for d in sorted(detections,key=lambda r:-r['confidence']):
   match=next((p for p in merged if p['class_id']==d['class_id'] and p.get('source')!=d.get('source') and overlap(p['bbox'],d['bbox'])>fusion),None)
   if match is None:merged.append(dict(d,fusion_weight=d['confidence']));continue
   a=match['fusion_weight'];b=d['confidence'];match['bbox']=[(x*a+y*b)/(a+b) for x,y in zip(match['bbox'],d['bbox'])];match['fusion_weight']+=b
  detections=merged
 if containment:
  area=lambda r:max(1,(r['bbox'][2]-r['bbox'][0])*(r['bbox'][3]-r['bbox'][1]))
  keep=[]
  for d in detections:
   a=area(d);inside=False
   for q in detections:
    if d is q or q['class_id']!=d['class_id'] or a/area(q)>.6 or q.get('detector_confidence',q['confidence'])<.15 or q.get('classifier_probability',0)<.7:continue
    b=d['bbox'];c=q['bbox'];inter=max(0,min(b[2],c[2])-max(b[0],c[0]))*max(0,min(b[3],c[3])-max(b[1],c[1]))
    if inter/a>containment:inside=True;break
   if not inside:keep.append(d)
  detections=keep
 kept=[]
 for d in sorted(detections,key=lambda r:-r['confidence']):
  if not any(overlap(d['bbox'],k['bbox'])>threshold for k in kept):kept.append(d)
 return kept
def recognize_proposals(image,proposals,classifier,device='cuda:0'):
 out=[]
 for i in range(0,len(proposals),128):
  batch=proposals[i:i+128];inputs=torch.stack([preprocess(crop_image(image,r['bbox'])) for r in batch]).to(device)
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=str(device).startswith('cuda')):probs=classifier(inputs).float().softmax(1).cpu().numpy()
  for r,p in zip(batch,probs):
   order=np.argsort(-p);out.append(dict(r,classifier_id=int(order[0]),classifier_probability=float(p[order[0]]),classifier_margin=float(p[order[0]]-p[order[1]]),classifier_original_probability=float(p[r['class_id']]),background_probability=float(p[104])))
 return out
def apply_policy(predictions,policy):
 ds=[];rejected=0
 for r in predictions:
  q=r['confidence'];p=r['classifier_probability'];cid=r['class_id'];c=r['classifier_id'];b=r['bbox'];minimum=policy.get('detector_floor',.25)
  if q<minimum:continue
  if policy.get('reject_background',True) and r['background_probability']>.7 and q<.85:rejected+=1;continue
  if q<.25:
   if c==104 or p<policy.get('recovery_probability',.95) or b[3]-b[1]<16 or b[2]-b[0]<4:rejected+=1;continue
   score=.25+(p-policy.get('recovery_probability',.95))*.5
  else:score=q
  if c!=104 and c!=cid and p>=policy.get('switch_probability',.85) and r['classifier_margin']>=policy.get('switch_margin',.2):cid=c
  if q<.25 and c!=104:cid=c
  ds.append(dict(r,class_id=cid,confidence=score,detector_class_id=r['class_id'],detector_confidence=q))
 return nms(ds,policy.get('nms_iou',.70),policy.get('containment'),policy.get('fusion_iou')),rejected
class Pipeline:
 def __init__(self,folder,device='cuda:0',config_name='inference_config.json'):
  from ultralytics import YOLO
  folder=Path(folder);self.config=json.loads((folder/config_name).read_text());self.names=json.loads((folder/'classes104.json').read_text());self.device=device;self.detector=YOLO(str(folder/self.config['detector_weight']));self.classifier=None
  if self.config.get('use_classifier',True):
   ck=torch.load(folder/self.config['classifier_weight'],map_location='cpu',weights_only=False);self.classifier=make_model(False);self.classifier.load_state_dict(ck['state_dict']);self.classifier.to(device).eval()
 def predict(self,image):
  config=self.config;h,w=image.shape[:2];proposals=[]
  for size in config['full_sizes']:
   r=self.detector.predict(image,imgsz=size,device=self.device,conf=.01,iou=.45,rect=False,end2end=False,max_det=180,verbose=False)[0]
   proposals.extend(dict(class_id=int(c),confidence=float(q),bbox=list(map(float,b)),source='full_'+str(size)) for c,q,b in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu(),r.boxes.xyxy.cpu()))
  if config.get('tile_size'):
   tw=int(w*.65);th=int(h*.70);windows=[(x,y,x+tw,y+th) for y in [0,h-th] for x in [0,w-tw]]
   for box,r in zip(windows,self.detector.predict([image[y1:y2,x1:x2] for x1,y1,x2,y2 in windows],imgsz=config['tile_size'],device=self.device,conf=.01,iou=.45,rect=False,end2end=False,max_det=100,verbose=False)):
    x1,y1,x2,y2=box
    for c,q,b in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu(),r.boxes.xyxy.cpu()):
     b=list(map(float,b));edge=(b[0]<3 and x1>0) or (b[1]<3 and y1>0) or (b[2]>x2-x1-3 and x2<w) or (b[3]>y2-y1-3 and y2<h)
     if not edge:proposals.append(dict(class_id=int(c),confidence=float(q),bbox=[b[0]+x1,b[1]+y1,b[2]+x1,b[3]+y1],source='tile640'))
  # Each proposal is classified independently; policy deduplication follows, matching evaluation.
  if self.classifier is not None:return apply_policy(recognize_proposals(image,proposals,self.classifier,self.device),config['policy'])
  return nms([r for r in proposals if r['confidence']>=config['policy'].get('detector_floor',.25)],config['policy'].get('nms_iou',.7)),0
def main():
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--model-dir',default=str(Path(__file__).resolve().parent));a.add_argument('--source',required=True);a.add_argument('--output',required=True);a.add_argument('--device',default='cuda:0');a.add_argument('--config',default='inference_config.json');args=a.parse_args();torch.set_num_threads(4);pipeline=Pipeline(args.model_dir,args.device,args.config);source=Path(args.source);files=[source] if source.is_file() else [p for p in sorted(source.iterdir()) if p.suffix.lower() in ['.jpg','.jpeg','.png']];out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 for file in files:
  im=cv2.imread(str(file));assert im is not None,str(file);start=time.time();ds,rejected=pipeline.predict(im);payload=dict(image=str(file),seconds=time.time()-start,rejected=rejected,detections=[dict(r,name=pipeline.names[str(r['class_id'])]) for r in ds]);(out/(file.stem+'.json')).write_text(json.dumps(payload,indent=2))
  for r in ds:
   x1,y1,x2,y2=map(round,r['bbox']);cv2.rectangle(im,(x1,y1),(x2,y2),(45,220,75),2);cv2.putText(im,pipeline.names[str(r['class_id'])]+' '+str(round(r['confidence'],2)),(x1,max(12,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,(45,220,75),1)
  cv2.imwrite(str(out/(file.stem+'_pred.jpg')),im);print('PREDICTED',file.name,len(ds),flush=True)
if __name__=='__main__':main()
