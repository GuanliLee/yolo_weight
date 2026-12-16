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
