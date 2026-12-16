import argparse,json
from pathlib import Path
from ultralytics import YOLO
P=Path(__file__).resolve().parent
NAME='yolo26m_head_104sku_20261122_focus_candidate.pt'
weight=P/NAME
if not weight.exists():weight=P.parent/NAME
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--device',default='0');p.add_argument('--output',default='head104_predictions');a=p.parse_args()
cfg=json.loads((P/'inference_config.json').read_text())
for r in YOLO(str(weight)).predict(source=a.source,device=a.device,**cfg,save=True,save_txt=True,save_conf=True,stream=True,project=a.output,name='predict',exist_ok=False):
 print(json.dumps(dict(path=r.path,detections=[dict(class_id=int(c),class_name=r.names[int(c)],confidence=float(v),bbox=list(map(float,b))) for c,v,b in zip(r.boxes.cls.cpu(),r.boxes.conf.cpu(),r.boxes.xyxy.cpu())]),ensure_ascii=False))
