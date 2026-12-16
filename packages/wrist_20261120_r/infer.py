import argparse,json
from pathlib import Path
from ultralytics import YOLO
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--device',default='0');p.add_argument('--output',default='./runs/wrist104_r');a=p.parse_args()
cfg=json.loads((HERE/'inference_config.json').read_text())
w=HERE.parent/'yolo26m_wrist_104sku_20261120_itoen_ginger_r_best.pt'
for r in YOLO(str(w)).predict(source=a.source,device=a.device,**cfg,save=True,save_txt=True,save_conf=True,project=a.output,name='predict',exist_ok=False,stream=True):
 print(json.dumps(dict(source=r.path,detections=[dict(class_id=int(c),name=r.names[int(c)],confidence=round(float(v),4)) for c,v in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu())]),ensure_ascii=False))
