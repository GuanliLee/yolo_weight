"""Targeted shelf refinement, using predictions only. No SKU counts/layout rules."""
import argparse,json
from pathlib import Path
import cv2,torch
from real_sku_recognizer import Pipeline as BasePipeline,proposals,appearance,nms,apply


def iou(a,b):
    inter=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    return inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def refine(base_rows,extra_rows,policy):
    """Retain existing non-target detections, prune only duplicate target SKUs.

    Original detector score orders localization alternatives. Crop-classification
    confidence still controls acceptance. New detections never replace a base box.
    """
    out=[]
    thresholds={int(k):v for k,v in policy['dedup_by_class'].items()}
    for cid in sorted({r['class_id'] for r in base_rows}):
        group=[r for r in base_rows if r['class_id']==cid]
        if cid not in thresholds:
            out+=group;continue
        kept=[]
        for r in sorted(group,key=lambda p:p.get('YOLO_confidence',p['confidence']),reverse=True):
            if not any(iou(r['bbox'],p['bbox'])>thresholds[cid] and
                       r.get('YOLO_confidence',r['confidence'])<=policy.get('dedup_score_ratio',1.)*p.get('YOLO_confidence',p['confidence'])
                       for p in kept):kept.append(r)
        out+=kept
    # A shifted middle box can overlap two separate, vertically aligned, stronger
    # same-SKU boxes. Reject that bridge rather than merging their coordinates.
    remove=set()
    for cid in policy.get('bridge_classes',[]):
        group=[(i,p) for i,p in enumerate(out) if p['class_id']==cid]
        for index,p in group:
            b=p['bbox'];cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
            score=p.get('YOLO_confidence',p['confidence'])
            supports=[q for j,q in group if j!=index and q.get('YOLO_confidence',q['confidence'])>score
                      and q.get('YOLO_confidence',q['confidence'])>=policy.get('bridge_support_minimum',.5)
                      and iou(b,q['bbox'])>=policy.get('bridge_minimum_iou',.1)]
            for k,a in enumerate(supports):
                for q in supports[k+1:]:
                    aa=a['bbox'];qq=q['bbox'];ax=(aa[0]+aa[2])/2;qx=(qq[0]+qq[2])/2
                    if not min(ax,qx)<cx<max(ax,qx):continue
                    if iou(aa,qq)>policy.get('bridge_support_maximum_iou',.05):continue
                    tol=policy.get('bridge_y_tolerance',.08)*min(b[3]-b[1],aa[3]-aa[1],qq[3]-qq[1])
                    if max(abs(cy-(aa[1]+aa[3])/2),abs(cy-(qq[1]+qq[3])/2))<=tol:remove.add(index)
    out=[p for i,p in enumerate(out) if i not in remove]
    target=int(policy['recovery_class_id'])
    candidates=[]
    for row in extra_rows:
        specialist='recovery_head_id' in row
        cid=target if specialist and row['recovery_head_id']==0 else row['classifier_id']
        if specialist and row['recovery_head_id']!=0:continue
        prob=row['recovery_head_probability'] if specialist else row['classifier_probability']
        margin=row['recovery_head_margin'] if specialist else row['classifier_margin']
        if cid!=target:continue
        if prob<policy['recovery_probability']:continue
        if margin<policy['recovery_margin']:continue
        if row['confidence']<policy['recovery_detector_floor']:continue
        candidates.append(dict(row,class_id=target,confidence=prob,
                               YOLO_class_id=row['class_id'],YOLO_confidence=row['confidence'],
                               decision='supplementary_scale_SKU_recovery'))
    for row in sorted(candidates,key=lambda p:p.get('YOLO_confidence',p['confidence']),reverse=True):
        # Keep base goods and their coordinates/classes unchanged. This also
        # prevents adding a second copy of an already accepted target object.
        if any(iou(row['bbox'],p['bbox'])>policy['recovery_block_iou'] for p in out):continue
        out.append(row)
    return out


class Pipeline:
    def __init__(self,folder):
        folder=Path(folder)
        self.base=BasePipeline(folder)
        self.config=self.base.config
        self.policy=self.config['shelf_refinement']
        self.head=None
        if self.policy.get('recovery_head_weight'):
            from shelf_recovery_head import load_head
            self.head=load_head(folder/self.policy['recovery_head_weight'])

    def predict(self,image):
        if self.head is not None:
            from shelf_recovery_head import review_head
            raw=[]
            for i,model in enumerate(self.base.detectors):raw += [dict(r,detector_source=i) for r in proposals(model,image,self.config['imgsz'])]
            reviewed=appearance(self.base.classifier,image,nms(raw))
            base=apply(reviewed,**self.config['policy'])
            uncertain=[r for r in reviewed if r['classifier_id'] in [17,21]
                       and not any(iou(r['bbox'],p['bbox'])>self.policy['recovery_block_iou'] for p in base)]
            extra=review_head(self.base.classifier,self.head,image,uncertain) if uncertain else []
            return refine(base,extra,self.policy)
        base=self.base.predict(image);extra=[]
        for size in self.policy['extra_full_sizes']:
            rows=proposals(self.base.detectors[0],image,size)
            extra += [dict(r,view_size=size) for r in appearance(self.base.classifier,image,rows)]
        return refine(base,extra,self.policy)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model-dir',default=str(Path(__file__).resolve().parent));ap.add_argument('--source',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    torch.set_num_threads(4);pipeline=Pipeline(a.model_dir)
    names=json.loads((Path(a.model_dir)/'classes104.json').read_text(encoding='utf-8'))
    source=Path(a.source);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    files=[source] if source.is_file() else sorted(p for p in source.rglob('*') if p.suffix.lower() in ['.jpg','.jpeg','.png'])
    assert files,'No supported input images'
    for path in files:
        image=cv2.imread(str(path));assert image is not None,path
        ds=[dict(r,SKU=names[str(r['class_id'])]) for r in pipeline.predict(image)]
        relative=Path(path.name) if source.is_file() else path.relative_to(source)
        dest=(out/relative).with_suffix('.json');dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(dict(image=str(path),detections=ds),ensure_ascii=False,indent=2),encoding='utf-8')
        print('INFERRED',str(relative),len(ds),flush=True)


if __name__=='__main__':main()
