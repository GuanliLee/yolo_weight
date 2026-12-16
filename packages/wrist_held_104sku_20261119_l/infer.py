import argparse,json
from pathlib import Path
from ultralytics import YOLO
HERE=Path(__file__).resolve().parent
DEFAULT_WEIGHT=HERE.parent / "yolo26m_wrist_held_104sku_20261119_l_recommended.pt"
def main():
 p=argparse.ArgumentParser(description="Single-frame YOLO inference for the selected L checkpoint")
 p.add_argument('--source',required=True,help='Image, video, or image directory')
 p.add_argument('--weights',default=str(DEFAULT_WEIGHT))
 p.add_argument('--device',default='0',help='GPU index inside your allocated GPU environment, or cpu')
 p.add_argument('--conf',type=float,default=.25)
 p.add_argument('--output',default='runs/wrist104_l')
 args=p.parse_args()
 cfg=json.loads((HERE/'inference_config.json').read_text());cfg['conf']=args.conf
 model=YOLO(args.weights)
 expected={int(k):v for k,v in json.loads((HERE/'classes104.json').read_text()).items()}
 if model.names!=expected:raise ValueError('Model class mapping differs from classes104.json')
 for result in model.predict(source=args.source,device=args.device,**cfg,save=True,save_txt=True,save_conf=True,project=args.output,name='predict',exist_ok=False,stream=True):
  detections=[dict(class_id=int(c),class_name=model.names[int(c)],confidence=round(float(s),4)) for c,s in zip(result.boxes.cls.cpu(),result.boxes.conf.cpu())]
  print(json.dumps(dict(source=result.path,detections=detections),ensure_ascii=False))
if __name__=='__main__':main()
