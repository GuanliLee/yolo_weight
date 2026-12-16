"""Offline full-image detector with optional four-class proposal specialists."""
import argparse,json,sys,time
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from sku_classifier import make_model
from box_refiner import BoxRefiner,predict_boxes
from recognition_common import recognize_proposals,apply_policy,nms
from precision_policy import apply_quality
from specialist_fusion import fuse,routed_fusion
class Pipeline:
 def __init__(self,folder,device='cuda:0'):
  self.folder=Path(folder);self.device=device;self.config=json.loads((self.folder/'inference_config.json').read_text());self.names=json.loads((self.folder/'classes104.json').read_text());c=self.config['main'];self.detector=YOLO(str(self.folder/c['detector_weight']));self.classifier=make_model(False);self.classifier.load_state_dict(torch.load(self.folder/c['classifier_weight'],map_location='cpu',weights_only=False)['state_dict']);self.classifier.to(device).eval();self.quality=BoxRefiner();self.quality.load_state_dict(torch.load(self.folder/c['quality_weight'],map_location='cpu',weights_only=False)['state_dict']);self.quality.to(device).eval();self.teacher=None
  self.confirmation_classifier=self.classifier
  if self.config.get('confirmation_classifier_weight'):
   self.confirmation_classifier=make_model(False);self.confirmation_classifier.load_state_dict(torch.load(self.folder/self.config['confirmation_classifier_weight'],map_location='cpu',weights_only=False)['state_dict']);self.confirmation_classifier.to(device).eval()
  self.extra_detector=None;self.extra_classifier=None
  if self.config.get('extra'):
   e=self.config['extra'];self.extra_detector=YOLO(str(self.folder/e['detector_weight']));self.extra_classifier=self.classifier
   if e['classifier_weight']!=c['classifier_weight']:
    self.extra_classifier=make_model(False);self.extra_classifier.load_state_dict(torch.load(self.folder/e['classifier_weight'],map_location='cpu',weights_only=False)['state_dict']);self.extra_classifier.to(device).eval()
  if self.config['kind'] in ['four_class_specialists','routed_specialists']:
   sys.path.insert(0,str(self.folder/'teacher'));from infer_head104_recent import Pipeline as Previous;self.teacher=Previous(self.folder/'teacher',device)
 def predict(self,im):
  c=self.config['main'];r=self.detector.predict(im,imgsz=960,device=self.device,conf=.03,iou=.45,rect=False,end2end=False,max_det=180,verbose=False,save=False)[0];raw=[dict(class_id=int(i),confidence=float(q),bbox=list(map(float,b)),source='full_960') for i,q,b in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu(),r.boxes.xyxy.cpu())];ps=recognize_proposals(im,raw,self.classifier,self.device);qs=predict_boxes(self.quality,im,[p['bbox'] for p in ps],self.device);ps=[dict(p,**q) for p,q in zip(ps,qs)];ds=apply_quality(ps,c['policy'],c['quality_min'],apply_policy,nms)[0]
  if self.teacher is None:return ds
  old=self.teacher.predict(im);reviewed=recognize_proposals(im,old,self.confirmation_classifier,self.device);reviewed=[dict(p,confirmation_id=p['classifier_id'],confirmation_probability=p['classifier_probability'],confirmation_margin=p['classifier_margin']) for p in reviewed]
  if self.extra_detector is not None:
   e=self.config['extra'];r=self.extra_detector.predict(im,imgsz=960,device=self.device,conf=.03,iou=.45,rect=False,end2end=False,max_det=180,verbose=False,save=False)[0];raw=[dict(class_id=int(i),confidence=float(q),bbox=list(map(float,b)),source='full_960') for i,q,b in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu(),r.boxes.xyxy.cpu())];ps=recognize_proposals(im,raw,self.extra_classifier,self.device);qs=predict_boxes(self.quality,im,[p['bbox'] for p in ps],self.device);ps=[dict(p,**q) for p,q in zip(ps,qs)];extra=apply_quality(ps,e['policy'],e['quality_min'],apply_policy,nms)[0];return routed_fusion(ds,extra,reviewed,self.config['specialist_config'])
  return fuse(ds,reviewed,self.config['specialist_config'])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model-dir',default=str(Path(__file__).resolve().parent));ap.add_argument('--source',required=True);ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda:0');a=ap.parse_args();torch.set_num_threads(4);model=Pipeline(a.model_dir,a.device);source=Path(a.source);files=[source] if source.is_file() else [p for p in sorted(source.iterdir()) if p.suffix.lower() in ['.jpg','.png','.jpeg']];out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 for path in files:
  im=cv2.imread(str(path));assert im is not None;start=time.time();ds=model.predict(im);(out/(path.stem+'.json')).write_text(json.dumps(dict(image=str(path),seconds=time.time()-start,detections=[dict(d,name=model.names[str(d['class_id'])]) for d in ds]),indent=2))
  for d in ds:
   x1,y1,x2,y2=map(round,d['bbox']);cv2.rectangle(im,(x1,y1),(x2,y2),(40,230,100),2);cv2.putText(im,model.names[str(d['class_id'])],(x1,max(12,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,(40,230,100),1)
  cv2.imwrite(str(out/(path.stem+'_pred.jpg')),im);print('PREDICTED',path.name,len(ds),flush=True)
if __name__=='__main__':main()
