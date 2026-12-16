"""Keep established detections; admit new low-score recoveries only with independent support."""
from guarded_fusion import overlap
def recover(base,teacher_raw,student_detections,config):
 teacher={tuple(r['bbox']):r for r in teacher_raw};out=[]
 for r in base:
  if r.get('box_quality',1)<config.get('remove_unconfirmed_quality_below',0) and r.get('detector_confidence',1)<.85 and not any(overlap(r['bbox'],s['bbox'])>=.5 for s in student_detections):continue
  out.append(dict(r))
 for r in student_detections:
  t=teacher.get(tuple(r['bbox']))
  if t is None or r.get('detector_confidence',1)>=.25 or r['class_id']!=t['classifier_id'] or r['classifier_probability']<.95 or r.get('box_quality',0)<.65:continue
  support=t['class_id']==r['class_id'] or r['classifier_probability']-t['classifier_probability']>=config['minimum_confidence_gain']
  if not support or any(overlap(r['bbox'],p['bbox'])>=.3 for p in out):continue
  out.append(dict(r,fusion_action='supported_new_low_confidence_recovery'))
 return out
