"""Portable original-image head104 inference. No labels, API, or filename routing."""
import argparse,json,sys,time
from pathlib import Path
import cv2,torch
class Pipeline:
 def __init__(self,folder,device='cuda:0'):
  from ultralytics import YOLO
  self.folder=Path(folder);self.device=device;self.config=json.loads((self.folder/'inference_config.json').read_text());self.names=json.loads((self.folder/'classes104.json').read_text());sys.path.insert(0,str(self.folder/'base'))
  from infer_head104_precision import Pipeline as Previous
  from sku_classifier import make_model
  from box_refiner import BoxRefiner
  self.base=Previous(self.folder/'base',device) if self.config['kind']!='direct' else None
  if self.config['kind']=='previous_delivery':return
  c=self.config['candidate'];self.detector=YOLO(str(self.folder/c['detector_weight']));self.classifier=make_model(False);self.classifier.load_state_dict(torch.load(self.folder/c['classifier_weight'],map_location='cpu',weights_only=False)['state_dict']);self.classifier.to(device).eval();self.quality=BoxRefiner();self.quality.load_state_dict(torch.load(self.folder/'base'/c['quality_weight'],map_location='cpu',weights_only=False)['state_dict']);self.quality.to(device).eval();self.support=None
  if c.get('support_is_distinct'):
   self.support=make_model(False);self.support.load_state_dict(torch.load(self.folder/'base'/c['support_classifier_weight'],map_location='cpu',weights_only=False)['state_dict']);self.support.to(device).eval()
 def predict(self,image):
  if self.config['kind']=='previous_delivery':return self.base.predict(image)
  from recognition_common import recognize_proposals,apply_policy,nms
  from box_refiner import predict_boxes
  from precision_policy import apply_quality
  from recent_fusion import fuse
  c=self.config['candidate'];r=self.detector.predict(image,imgsz=960,device=self.device,conf=.03,iou=.45,rect=False,end2end=False,max_det=180,verbose=False,save=False)[0];raw=[dict(class_id=int(i),confidence=float(q),bbox=list(map(float,b)),source='full_960') for i,q,b in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu(),r.boxes.xyxy.cpu())];ps=recognize_proposals(image,raw,self.classifier,self.device);qs=predict_boxes(self.quality,image,[p['bbox'] for p in ps],self.device);ps=[dict(p,**q) for p,q in zip(ps,qs)]
  if self.support is not None:
   support=recognize_proposals(image,raw,self.support,self.device);ps=[dict(p,support_is_distinct=True,support_classifier_id=s['classifier_id'],support_probability=s['classifier_probability']) for p,s in zip(ps,support)]
  ds=apply_quality(ps,c['policy'],c['quality_min'],apply_policy,nms)[0]
  return ds if self.config['kind']=='direct' else fuse(self.base.predict(image),ds,self.config['fusion_config'])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model-dir',default=str(Path(__file__).resolve().parent));ap.add_argument('--source',required=True);ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda:0');a=ap.parse_args();torch.set_num_threads(4);model=Pipeline(a.model_dir,a.device);source=Path(a.source);images=[source] if source.is_file() else [p for p in sorted(source.iterdir()) if p.suffix.lower() in ['.jpg','.jpeg','.png']];out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 for p in images:
  im=cv2.imread(str(p));assert im is not None,str(p);start=time.time();ds=model.predict(im);(out/(p.stem+'.json')).write_text(json.dumps(dict(image=str(p),seconds=time.time()-start,detections=[dict(d,name=model.names[str(d['class_id'])]) for d in ds]),indent=2))
  for d in ds:
   x1,y1,x2,y2=map(round,d['bbox']);cv2.rectangle(im,(x1,y1),(x2,y2),(50,220,90),2);cv2.putText(im,model.names[str(d['class_id'])],(x1,max(12,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,(50,220,90),1)
  cv2.imwrite(str(out/(p.stem+'_pred.jpg')),im);print('PREDICTED',p.name,len(ds),flush=True)
if __name__=='__main__':main()
