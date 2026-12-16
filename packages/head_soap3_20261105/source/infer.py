"""Detect all visible Lux, Safeguard and Dettol soap boxes in head-camera images."""
import argparse,json
from pathlib import Path
from ultralytics import YOLO

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',help='Image, folder, video or camera index')
    p.add_argument('--weights',default=str(Path(__file__).resolve().parents[1]/'models/yolo26m_head_soap3_20261105_best.pt'))
    p.add_argument('--device',default='0');p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--imgsz',type=int,default=960);p.add_argument('--output',default='predictions_head_soap3')
    args=p.parse_args();model=YOLO(args.weights)
    assert list(model.names.values())==['Lux Soap','Safeguard Soap','Dettol Soap'],model.names
    dest=Path(args.output);dest.mkdir(parents=True,exist_ok=True)
    src=int(args.source) if args.source.isdigit() else args.source
    with (dest/'detections.jsonl').open('w',encoding='utf-8') as f:
        for i,result in enumerate(model.predict(source=src,device=args.device,imgsz=args.imgsz,conf=args.conf,iou=.6,
                                               rect=False,end2end=False,max_det=50,stream=True,verbose=False)):
            name=f'{Path(result.path).stem}_{i:06d}'
            result.save(filename=str(dest/(name+'.jpg')))
            data={'source':str(result.path),'frame':i,'detections':json.loads(result.to_json())}
            f.write(json.dumps(data,ensure_ascii=False)+'\n');print(json.dumps(data,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
