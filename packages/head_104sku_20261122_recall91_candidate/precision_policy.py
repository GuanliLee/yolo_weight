"""Prediction-only quality filtering and ranking; fixed reporting confidence is retained."""
import copy
def apply_quality(predictions,policy,quality_min,apply_policy,nms):
 loose=dict(policy,nms_iou=1.01,containment=None,fusion_iou=None);ds,rejected=apply_policy(predictions,loose);ranked=[]
 for d in ds:
  quality=d['box_quality']
  if quality<quality_min:rejected+=1;continue
  ranked.append(dict(d,reported_confidence=d['confidence'],confidence=d['confidence']*(.35+.65*quality)))
 kept=nms(ranked,policy.get('nms_iou',.7),policy.get('containment'))
 for r in kept:r['quality_rank_score']=r['confidence'];r['confidence']=r.pop('reported_confidence')
 return kept,rejected
