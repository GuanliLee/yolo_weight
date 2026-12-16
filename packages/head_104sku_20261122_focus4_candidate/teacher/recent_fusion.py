"""Image-only agreement rules; all classes use the same confidence gates."""
def iou(a,b):
 z=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
 return z/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-z)
NON_BEVERAGE={24,30,35}|set(range(39,59))|set(range(99,104))
def finish(ds):
 corrected=[d for d in ds if d.get('fusion_action')=='two_classifier_agreement_corrects_uncertain_old_prediction']
 return [d for d in ds if not any(d is not c and iou(d['bbox'],c['bbox'])>=.7 and d.get('classifier_id')==c['class_id'] and d['class_id']!=c['class_id'] and d.get('classifier_probability',0)>=.5 for c in corrected)]

def fuse(base,candidate,config):
 out=[];matched=set()
 for d in base:
  best=max(enumerate(candidate),key=lambda x:iou(d['bbox'],x[1]['bbox']),default=None)
  other=best[1] if best and iou(d['bbox'],best[1]['bbox'])>=.5 else None
  eligible=[]
  if config.get('weak_correction') and d.get('detector_confidence',1)<.5 and d.get('classifier_probability',1)<.5:
   for j,c in enumerate(candidate):
    if c['class_id']==d['class_id'] or iou(d['bbox'],c['bbox'])<.3:continue
    if config.get('coarse_cross_only') and (c['class_id'] in NON_BEVERAGE)==(d['class_id'] in NON_BEVERAGE):continue
    if not c.get('support_is_distinct',False) or c.get('support_classifier_id')!=c['class_id']:continue
    if c.get('classifier_probability',0)<.8 or c.get('support_probability',0)<.8 or c.get('classifier_margin',0)<.5 or c.get('box_quality',0)<.75:continue
    eligible.append((j,c))
  if eligible:
   j,c=max(eligible,key=lambda x:iou(d['bbox'],x[1]['bbox'])*x[1]['classifier_probability']);matched.add(j);out.append(dict(c,fusion_action='two_classifier_agreement_corrects_uncertain_old_prediction'));continue
  if other:
   matched.add(best[0])
   two_agree=other.get('support_is_distinct',False) and other.get('support_classifier_id')==other['class_id'] and other.get('support_probability',0)>=.8 and other.get('classifier_margin',0)>=.5
   if config.get('refine_geometry') and other['class_id']==d['class_id'] and d.get('detector_confidence',1)<.5 and other.get('classifier_probability',0)>=.9 and other.get('classifier_probability',0)>d.get('classifier_probability',1)+.03 and other.get('box_quality',0)>=.65 and two_agree:
    out.append(dict(other,fusion_action='agreed_class_with_more_confident_new_box'));continue
   agreed=other.get('detector_class_id')==other['class_id'] or (other.get('support_is_distinct',False) and other.get('support_classifier_id')==other['class_id'] and other.get('support_probability',0)>=.98)
   if config['relabel'] and other['class_id']!=d['class_id'] and other.get('classifier_probability',0)>=config['identity_probability'] and other.get('classifier_probability',0)>d.get('classifier_probability',1)+config['identity_gain'] and agreed and other.get('box_quality',0)>=.65:
    out.append(dict(other,fusion_action='new_detector_classifier_identity_agreement'));continue
  elif d.get('box_quality',1)<config.get('remove_quality',0) and d.get('detector_confidence',1)<.85:
   continue
  out.append(dict(d))
 if not config.get('add',True):return finish(out)
 for j,d in sorted(enumerate(candidate),key=lambda x:-x[1]['confidence']):
  if j in matched or d.get('classifier_probability',0)<.95 or d.get('box_quality',0)<.65:continue
  if d.get('detector_confidence',0)<.03:continue
  if d.get('detector_confidence',0)<.10 and d.get('detector_class_id')!=d['class_id']:continue
  if any(iou(d['bbox'],b['bbox'])>=.3 for b in out):continue
  out.append(dict(d,fusion_action='new_nonoverlapping_agreed_detection'))
 return finish(out)
