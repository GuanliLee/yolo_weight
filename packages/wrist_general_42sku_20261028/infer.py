"""Run the delivered YOLO detector and validated duplicate filter, using images only.
Example: python source/predict_filtered.py --source /path/to/images --device 0
"""
import argparse,json,pathlib
from ultralytics import YOLO
from box_filter import filter_boxes
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--device',default='cpu');p.add_argument('--output',default='runs/filtered_predictions');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
R=pathlib.Path(__file__).resolve().parent;config=json.loads((R/'box_filter_config.json').read_text());weight=R.parent/'wrist_general_42sku_20261028_best.pt'
dest=pathlib.Path(a.output);dest.mkdir(parents=True,exist_ok=True);y=YOLO(str(weight));names={int(k):v for k,v in json.loads((R/'classes.json').read_text()).items()}
with (dest/'predictions.jsonl').open('w',encoding='utf-8') as out:
 for i,result in enumerate(y.predict(a.source,stream=True,imgsz=640,conf=config['input_confidence'],iou=config['input_nms_iou'],max_det=100,rect=False,end2end=False,classes=config['classes'],agnostic_nms=False,device=a.device,verbose=False)):
  raw=[{'class_id':int(b.cls.item()),'name':names[int(b.cls.item())],'confidence':float(b.conf.item()),'xyxy':b.xyxy[0].cpu().tolist()} for b in result.boxes]
  h,w=result.orig_shape;filtered,removed=filter_boxes(raw,{**config,'image_size':[w,h]});out.write(json.dumps({'source':result.path,'image_index':i,'raw':raw,'filtered':filtered,'removed':removed},ensure_ascii=False)+'\n');out.flush()
  # Keep tensor rows corresponding to the filtered results; no boxes are synthesized.
  indices=[j for q in filtered for j,b in enumerate(raw) if b==q];result.boxes=result.boxes[indices];result.names=names;result.save(filename=str(dest/(f'{i:06d}_'+pathlib.Path(result.path).stem+'.jpg')))
  print(json.dumps({'image':result.path,'raw_boxes':len(raw),'filtered_boxes':len(filtered)}),flush=True)
  if a.limit and i+1>=a.limit:break
