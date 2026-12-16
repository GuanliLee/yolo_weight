"""Inference helper for 8-class grasped-bottle segmentation."""
from pathlib import Path
import argparse
from ultralytics import YOLO
from postprocess import suppress_duplicates
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',help='Image, directory, video, or camera index')
    parser.add_argument('--weights',default=str(Path(__file__).resolve().parent.parent/'yolo26l_desk_drinks8_aug_v2_best.pt'))
    parser.add_argument('--conf',type=float,default=.25)
    parser.add_argument('--imgsz',type=int,default=960)
    parser.add_argument('--device',default='0')
    parser.add_argument('--output',default='predictions_drinks8_aug_v2')
    parser.add_argument('--duplicate-iou',type=float,default=.60)
    parser.add_argument('--raw',action='store_true',help='Disable same-class duplicate suppression')
    args=parser.parse_args();model=YOLO(args.weights)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    for index,r in enumerate(model.predict(source=args.source,imgsz=args.imgsz,conf=args.conf,iou=.6,
        device=args.device,rect=False,retina_masks=True,stream=True,save=False)):
        if not args.raw:r=suppress_duplicates(r,args.duplicate_iou)
        stem=f'{Path(r.path).stem}_{index:06d}'
        r.save(filename=str(output/(stem+'.jpg')))
        label=output/(stem+'.txt')
        if label.exists():label.unlink()
        r.save_txt(str(label),save_conf=True)
        (output/(stem+'.json')).write_text(r.to_json())
        print(r.to_json())
if __name__=='__main__':main()
