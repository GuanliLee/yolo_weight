"""Run a trained YOLO + SKU crop classifier on a calibrated camera image."""
from pathlib import Path
import argparse,json,cv2,torch
from camera_pipeline import ShelfPipeline
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--geometry',required=True);p.add_argument('--detector',required=True);p.add_argument('--classifier',required=True);p.add_argument('--output',default='prediction');p.add_argument('--device',type=int,default=0);p.add_argument('--probability',type=float,default=.75);a=p.parse_args();im=cv2.imread(a.source);assert im is not None;g=json.loads(Path(a.geometry).read_text());assert [im.shape[1],im.shape[0]]==g['image_size'],'Use the full native image for this calibration';torch.set_num_threads(4);model=ShelfPipeline(a.detector,a.classifier,a.device);r=model.predict(im,g['regions'],a.probability);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
for name in ['yolo_only','two_stage']:
 pic=im.copy()
 for box in r[name]:
  x1,y1,x2,y2=[round(x) for x in box['bbox']];cv2.rectangle(pic,(x1,y1),(x2,y2),(40,220,120),1);text=model.names[box['class_id']]+' '+str(round(box['confidence']*100))+'%';cv2.putText(pic,text,(x1,max(12,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,0),3,cv2.LINE_AA);cv2.putText(pic,text,(x1,max(12,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.35,(40,230,120),1,cv2.LINE_AA)
 cv2.imwrite(str(out/(name+'.jpg')),pic)
r.update(source=a.source,detector=a.detector,classifier=a.classifier,uses_ground_truth=False);(out/'prediction.json').write_text(json.dumps(r,indent=2));print(json.dumps(dict(output=str(out),yolo_objects=len(r['yolo_only']),two_stage_objects=len(r['two_stage']),seconds=r['seconds'])))
