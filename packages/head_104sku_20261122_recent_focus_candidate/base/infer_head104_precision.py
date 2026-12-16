"""Standalone head-camera SKU detection, classification, and quality filtering; no online API."""
import argparse,json,time
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from sku_classifier import make_model
from box_refiner import BoxRefiner,predict_boxes
from recognition_common import recognize_proposals,apply_policy,nms
from precision_policy import apply_quality
from guarded_fusion import fuse
from teacher_recovery import recover
class Pipeline:
 def __init__(self,folder,device='cuda:0'):
  self.folder=Path(folder);self.device=device;self.config=json.loads((self.folder/'inference_config.json').read_text());self.names=json.loads((self.folder/'classes104.json').read_text());self.quality=BoxRefiner();self.quality.load_state_dict(torch.load(self.folder/self.config['quality_weight'],map_location='cpu',weights_only=False)['state_dict']);self.quality.to(device).eval();self.models={};self.classifiers={}
  for c in self.config['components'].values():
   if c['detector_weight'] not in self.models:self.models[c['detector_weight']]=YOLO(str(self.folder/c['detector_weight']))
   if c['classifier_weight'] not in self.classifiers:
    cls=make_model(False);cls.load_state_dict(torch.load(self.folder/c['classifier_weight'],map_location='cpu',weights_only=False)['state_dict']);self.classifiers[c['classifier_weight']]=cls.to(device).eval()
 def predict_component(self,image,c):
  r=self.models[c['detector_weight']].predict(image,imgsz=960,device=self.device,conf=.03,iou=.45,rect=False,end2end=False,max_det=180,verbose=False,save=False)[0];ps=[dict(class_id=int(i),confidence=float(q),bbox=list(map(float,b)),source='full_960') for i,q,b in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu(),r.boxes.xyxy.cpu())];ps=recognize_proposals(image,ps,self.classifiers[c['classifier_weight']],self.device);qs=predict_boxes(self.quality,image,[p['bbox'] for p in ps],self.device);ps=[dict(p,**q) for p,q in zip(ps,qs)];return apply_quality(ps,c['policy'],c['quality_min'],apply_policy,nms)[0]
 def predict(self,image):
  if self.config['kind']=='teacher_supported_recovery':
   teacher=self.config['components']['teacher'];student=self.config['components']['student'];r=self.models[teacher['detector_weight']].predict(image,imgsz=960,device=self.device,conf=.03,iou=.45,rect=False,end2end=False,max_det=180,verbose=False,save=False)[0];raw=[dict(class_id=int(i),confidence=float(q),bbox=list(map(float,b)),source='full_960') for i,q,b in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu(),r.boxes.xyxy.cpu())];qs=predict_boxes(self.quality,image,[p['bbox'] for p in raw],self.device);t=recognize_proposals(image,raw,self.classifiers[teacher['classifier_weight']],self.device);s=recognize_proposals(image,raw,self.classifiers[student['classifier_weight']],self.device);t=[dict(p,**q) for p,q in zip(t,qs)];s=[dict(p,**q) for p,q in zip(s,qs)];base=apply_quality(t,teacher['policy'],teacher['quality_min'],apply_policy,nms)[0];new=apply_quality(s,student['policy'],student['quality_min'],apply_policy,nms)[0];return recover(base,t,new,self.config['recovery_config'])
  ds={name:self.predict_component(image,c) for name,c in self.config['components'].items()}
  return fuse(ds['base'],ds['candidate'],self.config['fusion_config']) if self.config['kind']=='guarded_fusion' else ds['main']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model-dir',default=str(Path(__file__).resolve().parent));ap.add_argument('--source',required=True);ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda:0');a=ap.parse_args();torch.set_num_threads(4);model=Pipeline(a.model_dir,a.device);source=Path(a.source);images=[source] if source.is_file() else [p for p in sorted(source.iterdir()) if p.suffix.lower() in ['.jpg','.jpeg','.png']];out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 for p in images:
  im=cv2.imread(str(p));assert im is not None,str(p);start=time.time();ds=model.predict(im);result=dict(image=str(p),seconds=time.time()-start,detections=[dict(r,name=model.names[str(r['class_id'])]) for r in ds]);(out/(p.stem+'.json')).write_text(json.dumps(result,indent=2))
  for r in ds:
   x1,y1,x2,y2=map(round,r['bbox']);cv2.rectangle(im,(x1,y1),(x2,y2),(50,220,90),2);text=model.names[str(r['class_id'])]+' '+str(round(r['confidence'],2));cv2.putText(im,text,(x1,max(12,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,(50,220,90),1)
  cv2.imwrite(str(out/(p.stem+'_pred.jpg')),im);print('PREDICTED',p.name,len(ds),flush=True)
if __name__=='__main__':main()
