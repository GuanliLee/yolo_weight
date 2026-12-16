"""Offline replay of application-facing confirmed SKU output using real state logs."""
import argparse,json,math,pathlib
from confirmed_runtime import ConfirmedHeldRecognizer

def read_states(path):
 states=[json.loads(s) for s in pathlib.Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
 if not states:raise ValueError('State log must not be empty')
 for s in states:
  t=s.get('timestamp')
  if isinstance(t,bool) or not isinstance(t,(int,float)) or not math.isfinite(t):raise ValueError('State timestamp must be finite seconds')
  if not isinstance(s.get('gripper_closed'),bool):raise ValueError('gripper_closed must be a boolean')
 if any(a['timestamp']>=b['timestamp'] for a,b in zip(states,states[1:])):raise ValueError('State timestamps must strictly increase')
 return states

def main():
 import cv2
 p=argparse.ArgumentParser();p.add_argument('--video',required=True);p.add_argument('--states',required=True);p.add_argument('--weights',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');p.add_argument('--stride',type=int,default=3);p.add_argument('--max-state-age',type=float,default=1.);a=p.parse_args()
 if a.stride<1:raise ValueError('stride must be at least 1')
 root=pathlib.Path(__file__).resolve().parent;states=read_states(a.states)
 model=ConfirmedHeldRecognizer(a.weights,json.loads((root/'sku42.json').read_text()),json.loads((root/'box_filter_config.json').read_text()),a.device,a.max_state_age)
 cap=cv2.VideoCapture(a.video)
 if not cap.isOpened():raise ValueError('Cannot open video')
 fps=cap.get(cv2.CAP_PROP_FPS)
 if not math.isfinite(fps) or fps<=0:cap.release();raise ValueError('Video FPS must be finite and positive')
 out=pathlib.Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);index=0;state_index=-1;written=0;recognized=0
 try:
  with out.open('x',encoding='utf-8') as f:
   while True:
    ok,frame=cap.read()
    if not ok:break
    t=index/fps;index+=1
    if (index-1)%a.stride:continue
    while state_index+1<len(states) and states[state_index+1]['timestamp']<=t:state_index+=1
    state=states[state_index] if state_index>=0 else None
    result=model.update(frame,t,state);result['frame_index']=index-1
    f.write(json.dumps(result,ensure_ascii=False)+'\n');written+=1;recognized+=int(result['recognized'])
 finally:cap.release()
 print(json.dumps(dict(output=str(out),frames_read=index,frames_written=written,recognized_frames=recognized)))
if __name__=='__main__':main()
