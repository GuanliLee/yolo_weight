import argparse,json
from pathlib import Path
from ultralytics import YOLO
P=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--device',default='0');p.add_argument('--output',default='head104_predictions');a=p.parse_args()
cfg=json.loads((P/'inference_config.json').read_text())
for result in YOLO(str(P/'yolo26m_head_104sku_20261120_full_v1_best.pt')).predict(source=a.source,device=a.device,**cfg,save=True,save_txt=True,save_conf=True,stream=True,project=a.output,name='predict',exist_ok=False):
 print(json.dumps(dict(path=result.path,detections=[dict(class_id=int(c),class_name=result.names[int(c)],confidence=float(v),bbox_xyxy=list(map(float,b))) for c,v,b in zip(result.boxes.cls.cpu(),result.boxes.conf.cpu(),result.boxes.xyxy.cpu())]),ensure_ascii=False))
