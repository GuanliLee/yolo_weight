"""Image-only YOLO + fixed gripper-region selection + causal vote. One instance per wrist."""
import argparse,json,pathlib
from held_selector import select_held,CausalHeldVote
from box_filter import filter_boxes
class HeldObjectRecognizer:
 def __init__(self,weights,sku_mapping,filter_config,device='cpu'):
  from ultralytics import YOLO
  self.model=YOLO(str(weights));self.names={int(k):v for k,v in sku_mapping.items()};self.filter_config=filter_config;self.device=device;self.vote=CausalHeldVote()
 def infer(self,frame,timestamp,gripper_closed):
  if not gripper_closed:
   stable=self.vote.update(timestamp,None,False);return {'timestamp':timestamp,'instantaneous':None,'stable':stable}
  h,w=frame.shape[:2];result=self.model.predict(frame,imgsz=640,device=self.device,conf=.25,iou=.45,max_det=100,rect=False,end2end=False,classes=sorted(self.names),agnostic_nms=False,verbose=False)[0]
  predictions=[{'class_id':int(b.cls.item()),'confidence':float(b.conf.item()),'xyxy':b.xyxy[0].cpu().tolist()} for b in result.boxes];filtered,_=filter_boxes(predictions,{**self.filter_config,'image_size':[w,h]});chosen=select_held(filtered,w,h);stable=self.vote.update(timestamp,chosen,True)
  if chosen:chosen={**chosen,'name':self.names[chosen['class_id']]}
  if stable['class_id'] is not None:stable['name']=self.names[stable['class_id']]
  return {'timestamp':timestamp,'instantaneous':chosen,'stable':stable}
def main():
 import cv2
 ap=argparse.ArgumentParser();ap.add_argument('--video',required=True);ap.add_argument('--states',required=True,help='JSONL timestamp(seconds since video start), gripper_closed(boolean)');ap.add_argument('--weights',required=True);ap.add_argument('--output',required=True);ap.add_argument('--device',default='cpu');ap.add_argument('--stride',type=int,default=3);ap.add_argument('--max-state-age',type=float,default=1.);a=ap.parse_args();root=pathlib.Path(__file__).resolve().parent
 states=[json.loads(s) for s in pathlib.Path(a.states).read_text().splitlines() if s.strip()];assert states and all(isinstance(s['gripper_closed'],bool) for s in states);assert all(states[i]['timestamp']<states[i+1]['timestamp'] for i in range(len(states)-1));assert a.stride>=1
 model=HeldObjectRecognizer(a.weights,json.loads((root/'sku42.json').read_text()),json.loads((root/'box_filter_config.json').read_text()),a.device);cap=cv2.VideoCapture(a.video);assert cap.isOpened();fps=cap.get(cv2.CAP_PROP_FPS);assert fps>0;index=0;state_index=-1;out=pathlib.Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 try:
  with out.open('w',encoding='utf-8') as f:
   while True:
    ok,frame=cap.read()
    if not ok:break
    t=index/fps;index+=1
    if (index-1)%a.stride:continue
    while state_index+1<len(states) and states[state_index+1]['timestamp']<=t:state_index+=1
    fresh=state_index>=0 and t-states[state_index]['timestamp']<=a.max_state_age;closed=fresh and states[state_index]['gripper_closed'];result=model.infer(frame,t,closed);result.update({'frame_index':index-1,'state_fresh':fresh});f.write(json.dumps(result,ensure_ascii=False)+'\n')
 finally:cap.release()
 print(json.dumps({'output':str(out),'frames_read':index}))
if __name__=='__main__':main()
