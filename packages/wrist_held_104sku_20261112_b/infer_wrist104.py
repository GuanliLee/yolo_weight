"""Single-frame wrist-held prediction, preserving 104 original IDs and 104 active SKUs."""
import argparse,json
from pathlib import Path
from ultralytics import YOLO
from held_selection import select_held

def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',required=True);p.add_argument('--source',required=True);p.add_argument('--device',default='0');p.add_argument('--output',default='predictions');p.add_argument('--save-images',action='store_true');a=p.parse_args()
 root=Path(__file__).resolve().parent;active=json.loads((root/'scope_active104.json').read_text())['active_ids'];policy=json.loads((root/'held_policy.json').read_text());out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 y=YOLO(a.weights);assert len(y.names)==104,'Use the accompanying original 104-ID class mapping'
 names={int(k):v for k,v in json.loads((root/'classes104.json').read_text()).items()}
 assert y.names==names,'Checkpoint class mapping differs from classes104.json'
 meta=getattr(y.model,'wrist_v3_triple_head',{})
 assert meta.get('active_ids')==active and not meta.get('deferred_ids'),'This script requires the fully active 104-SKU checkpoint'
 with (out/'held_predictions.jsonl').open('w',encoding='utf8') as log:
  for i,res in enumerate(y.predict(source=a.source,stream=True,batch=1,imgsz=640,conf=.25,iou=.45,max_det=100,rect=False,end2end=False,classes=active,device=a.device,verbose=False)):
   detections=[{'box':b[:4],'confidence':b[4],'class_id':int(b[5])} for b in res.boxes.data.cpu().tolist()] if res.boxes is not None else []
   detections.sort(key=lambda x:-x['confidence']);chosen=select_held(detections,res.orig_shape[1],res.orig_shape[0],policy)
   if chosen:chosen=dict(chosen,class_name=res.names[chosen['class_id']])
   row={'source':str(res.path),'frame_index':i,'held_object':chosen,'status':'detected' if chosen else 'no_reliable_detection','active_classes':104,'original_output_ids':104};text=json.dumps(row,ensure_ascii=False);log.write(text+'\n');log.flush();print(text)
   if a.save_images:
    import cv2
    im=res.orig_img.copy()
    if chosen:
     x1,y1,x2,y2=map(int,chosen['box']);cv2.rectangle(im,(x1,y1),(x2,y2),(60,220,70),2);cv2.putText(im,f"{chosen['class_name']} {chosen['confidence']:.2f}",(max(0,x1),max(20,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.6,(60,220,70),2)
    cv2.imwrite(str(out/f'{i:06d}.jpg'),im)
if __name__=='__main__':main()

